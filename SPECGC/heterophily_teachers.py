import math
import os
import sys
from typing import Optional, Literal, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.nn import MessagePassing
import numpy as np


class _KHopPropagator(nn.Module):
    """
    Builds K-hop propagated representations using a normalized adjacency.

    Given input features X, computes [X, A X, A^2 X, ..., A^K X],
    where A is GCN-normalized adjacency with self-loops.
    """

    def __init__(self, num_hops: int) -> None:
        super().__init__()
        if num_hops < 0:
            raise ValueError("num_hops must be >= 0")
        self.num_hops = num_hops

    @torch.no_grad()
    def _build_adj_t(self, edge_index, edge_weight, num_nodes: int, dtype: torch.dtype) -> SparseTensor:
        # Accept both Tensor edge_index (+ optional edge_weight) or SparseTensor
        # If a SparseTensor is provided, assume caller already passed a (transposed) normalized adjacency.
        if isinstance(edge_index, SparseTensor):
            return edge_index
        else:
            norm_edge_index, norm_edge_weight = gcn_norm(edge_index, edge_weight=edge_weight, num_nodes=num_nodes, dtype=dtype)
            adj = SparseTensor(
                row=norm_edge_index[0],
                col=norm_edge_index[1],
                value=norm_edge_weight,
                sparse_sizes=(num_nodes, num_nodes),
            )
            return adj.t()

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        num_nodes = x.size(0)
        adj_t = self._build_adj_t(edge_index=edge_index, edge_weight=edge_weight, num_nodes=num_nodes, dtype=x.dtype)

        xs = [x]
        xk = x
        for _ in range(self.num_hops):
            xk = matmul(adj_t, xk)
            xs.append(xk)
        # Shape: [(N,F)] * (K+1)
        return torch.stack(xs, dim=0)  # (K+1, N, F)


class GPRGNNTeacher(nn.Module): # 이전에 만들었던 GPRGNN 
    """
    Minimal GPR-GNN-style teacher: learnable mixture over K-hop propagated features.

    Reference idea: learn polynomial filter coefficients (gamma) over hops.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        num_hops: int = 10,
        init: Literal['ppr', 'sgc', 'random'] = 'ppr', 
        alpha: float = 0.1,
        dropout: float = 0.5,
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        self.propagator = _KHopPropagator(num_hops=num_hops)
        self.num_hops = num_hops
        self.dropout = dropout

        self.gamma = nn.Parameter(torch.zeros(num_hops + 1))
        self._init_gamma(init=init, alpha=alpha)

        if hidden_dim is None:
            self.encoder = nn.Identity()
            enc_dim = in_dim
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            self.encoder = nn.Sequential(*layers)
            enc_dim = hidden_dim

        self.classifier = nn.Linear(enc_dim, out_dim)

    def _init_gamma(self, init: str, alpha: float) -> None:
        with torch.no_grad():
            if init.lower() == 'ppr':
                # PPR-like initialization: gamma_k = alpha * (1-alpha)^k
                vals = [alpha]
                for k in range(1, self.num_hops + 1):
                    vals.append(vals[-1] * (1.0 - alpha))
                self.gamma.copy_(torch.tensor(vals))
            elif init.lower() == 'sgc':
                # SGC-like: put all mass on K-hop (last)
                self.gamma.zero_()
                self.gamma[-1] = 1.0
            else:
                # random small values
                nn.init.normal_(self.gamma, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        z_stack = self.propagator(x, edge_index, edge_weight=edge_weight)  # (K+1, N, F)
        mixture = torch.tensordot(self.gamma, z_stack, dims=([0], [0]))  # (N, F)
        h = self.encoder(mixture)
        logits = self.classifier(h)
        return F.log_softmax(logits, dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        self.eval()
        return self.forward(x, edge_index, edge_weight=edge_weight)


class AdaptiveSGCTeacher(nn.Module): # 이전에 만들었던 ASGC
    """
    Adaptive-SGC-style teacher: learnable non-negative, sum-to-one coefficients over hops.

    Implemented as softmax-normalized coefficients over K-hop stack.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        num_hops: int = 10,
        dropout: float = 0.5,
        temperature: float = 1.0,
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        self.propagator = _KHopPropagator(num_hops=num_hops)
        self.num_hops = num_hops
        self.dropout = dropout
        self.temperature = temperature

        # Unconstrained parameters -> softmax for simplex constraint
        self.logits_gamma = nn.Parameter(torch.zeros(num_hops + 1))
        nn.init.zeros_(self.logits_gamma)

        if hidden_dim is None:
            self.encoder = nn.Identity()
            enc_dim = in_dim
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            self.encoder = nn.Sequential(*layers)
            enc_dim = hidden_dim

        self.classifier = nn.Linear(enc_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        z_stack = self.propagator(x, edge_index, edge_weight=edge_weight)  # (K+1, N, F)
        gamma = F.softmax(self.logits_gamma / max(self.temperature, 1e-6), dim=0)  # (K+1)
        mixture = torch.tensordot(gamma, z_stack, dims=([0], [0]))  # (N, F)
        h = self.encoder(mixture)
        logits = self.classifier(h)
        return F.log_softmax(logits, dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        self.eval()
        # forward() already returns log-probabilities
        return self.forward(x, edge_index, edge_weight=edge_weight)


class GPR_prop(MessagePassing):
    """
    Original-style GPR propagation: learn hop-wise coefficients and apply GCN-normalized propagation.
    """
    def __init__(self, K: int, alpha: float, Init: str = 'PPR', **kwargs) -> None:
        super().__init__(aggr='add', **kwargs)
        self.K = K
        self.alpha = alpha
        self.Init = Init.upper()
        assert self.Init in ['SGC', 'PPR', 'NPPR', 'RANDOM', 'WS']

        if self.Init == 'SGC':
            temp = 0.0 * np.ones(K + 1) 
            temp[int(alpha)] = 1.0  # for SGC, alpha is used as hop index
        elif self.Init == 'PPR':
            temp = alpha * (1 - alpha) ** np.arange(K + 1) 
            temp[-1] = (1 - alpha) ** K
        else:
            temp = 0.0 * np.ones(K + 1)
        self.temp = nn.Parameter(torch.tensor(temp, dtype=torch.float))

    def reset_parameters(self) -> None:
        torch.nn.init.zeros_(self.temp)
        if self.Init == 'SGC':
            self.temp.data[int(self.alpha)] = 1.0
        elif self.Init == 'PPR':
            for k in range(self.K + 1):
                self.temp.data[k] = self.alpha * (1 - self.alpha) ** k
            self.temp.data[-1] = (1 - self.alpha) ** self.K

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        # Handle both edge_index Tensor and SparseTensor adjacency
        if isinstance(edge_index, SparseTensor):
            row, col, val = edge_index.coo()
            edge_index_coo = torch.stack([row, col], dim=0)
            norm = val
        else:
            edge_index_coo, norm = gcn_norm(edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)

        hidden = x * (self.temp[0])
        for k in range(self.K):
            x = self.propagate(edge_index_coo, x=x, norm=norm)
            gamma = self.temp[k + 1]
            hidden = hidden + gamma * x
        return hidden

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.view(-1, 1) * x_j


class GPRGNNTeacherOriginal(nn.Module): # 새롭게 만든 논문 기반 GPRGNN
    """
    GPR-GNN original architecture: MLP encoder -> GPR propagation; returns log-probabilities.
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
        num_hops: int = 10,
        dropout: float = 0.5,
        dprate: float = 0.5,
        alpha: float = 0.1,
        init: str = 'PPR',
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.prop = GPR_prop(K=num_hops, alpha=alpha, Init=init)
        self.dropout = dropout
        self.dprate = dprate

    def reset_parameters(self) -> None:
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.prop.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        if self.dprate > 0.0:# dprate의 뜻은 dropout rate
            x = F.dropout(x, p=self.dprate, training=self.training)
        x = self.prop(x, edge_index, edge_weight)
        return F.log_softmax(x, dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        self.eval()
        return self.forward(x, edge_index, edge_weight)



# 1003 추가된 class -> ASGC의 성능을 높이기 위해 end-to-end로 학습 가능한 버전
class ASGCTeacher(nn.Module): # 새롭게 만든 ASGC
    """ End to end trainable ASGC-style teacher -> Learns feature wise filter coefficients via Gradient Descent"""
    def __init__(self, in_dim: int, out_dim: int, num_hops: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.propagator = _KHopPropagator(num_hops=num_hops)
        self.dropout = dropout 
        self.num_hops = num_hops 

        # ASGC의 핵심 :(feature 수 , hop 수+1) 형태의 learnable filter coefficients
        self.coeffs = nn.Parameter(torch.FloatTensor(in_dim, num_hops + 1))
        self.classifier = nn.Linear(in_dim, out_dim)
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.coeffs)
        self.classifier.reset_parameters()
    
    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)

        # z-stack : (K+1, N, F)
        z_stack = self.propagator(x, edge_index, edge_weight=edge_weight)

        # 각 feature channel(F)에 대해 서로 다른 가중치 (K+1)을 적용하여 가중 합
        # einsum을 사용하여 효율적으로 계산 : (K+1 , N , F)와 (F, K+1) 을 곱하여 (N, F) 얻음
        x_filtered = torch.einsum('knf,fk->nf', z_stack, self.coeffs)
        x_filtered = F.dropout(x_filtered, p=self.dropout, training=self.training)
        logits = self.classifier(x_filtered)
        return F.log_softmax(logits,dim=1)
    
    @torch.no_grad() # 평가 모드에서 예측
    def predict(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        self.eval()
        return self.forward(x, edge_index, edge_weight=edge_weight)



class HybridTeacher(nn.Module):
    """
    GPRGNN + ASGC 하이브리드 교사.

    - GPR 분기: GPRGNNTeacherOriginal(variant='original') 또는 GPRGNNTeacher(variant='mix')
    - ASGC 분기: ASGCTeacher
    - 최종 예측: 확률 혼합 p = w * p_gpr + (1-w) * p_asgc, w는 학습 가능한 스칼라
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_hops: int = 10,
        dropout: float = 0.5,
        variant: str = 'mix',
        hidden_dim: int = 64,
        dprate: float = 0.5,
        alpha: float = 0.1,
        init: str = 'PPR',
        use_bn: bool = False,
        classwise: bool = False,
        enable_entropy_reg: bool = False,
        entropy_lambda: float = 0.0,
        enable_dirichlet_reg: bool = False,
        dirichlet_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.variant = variant.lower()
        self.out_dim = out_dim
        self.classwise = classwise
        self.enable_entropy_reg = enable_entropy_reg
        self.entropy_lambda = float(entropy_lambda)
        self.enable_dirichlet_reg = enable_dirichlet_reg
        self.dirichlet_alpha = float(dirichlet_alpha)

        if self.variant in ['original', 'mlp']:
            self.gpr = GPRGNNTeacherOriginal(
                in_dim=in_dim,
                out_dim=out_dim,
                hidden_dim=hidden_dim,
                num_hops=num_hops,
                dropout=dropout,
                dprate=dprate,
                alpha=alpha,
                init=init,
            )
        else:
            self.gpr = GPRGNNTeacher(
                in_dim=in_dim,
                out_dim=out_dim,
                hidden_dim=None,
                num_hops=num_hops,
                init='ppr',
                alpha=alpha,
                dropout=dropout,
                use_bn=use_bn,
            )

        self.asgc = ASGCTeacher(
            in_dim=in_dim,
            out_dim=out_dim,
            num_hops=num_hops,
            dropout=dropout,
        )

        # 혼합 가중치 (스칼라 또는 클래스별 벡터) - 시그모이드로 (0,1) 제약
        if self.classwise:
            self.mix_logit = nn.Parameter(torch.zeros(out_dim))
        else:
            self.mix_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        logp_gpr = self.gpr(x, edge_index, edge_weight=edge_weight)   # (N, C) log-prob
        logp_asgc = self.asgc(x, edge_index, edge_weight=edge_weight) # (N, C) log-prob

        w = torch.sigmoid(self.mix_logit)
        p_gpr = torch.exp(logp_gpr)
        p_asgc = torch.exp(logp_asgc)
        if self.classwise:
            # w: (C,), broadcast to (N,C)
            p_mix = w.view(1, -1) * p_gpr + (1.0 - w.view(1, -1)) * p_asgc
        else:
            # w: scalar
            p_mix = w * p_gpr + (1.0 - w) * p_asgc
        return torch.log(p_mix.clamp_min(1e-12))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> torch.Tensor:
        self.eval()
        return self.forward(x, edge_index, edge_weight=edge_weight)

    @torch.no_grad()
    def forward_components(self, x: torch.Tensor, edge_index, edge_weight: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """분기별(logp_gpr, logp_asgc)와 혼합 결과를 모두 반환"""
        logp_gpr = self.gpr(x, edge_index, edge_weight=edge_weight)
        logp_asgc = self.asgc(x, edge_index, edge_weight=edge_weight)
        w = torch.sigmoid(self.mix_logit)
        p_gpr = torch.exp(logp_gpr)
        p_asgc = torch.exp(logp_asgc)
        if self.classwise:
            p_mix = w.view(1, -1) * p_gpr + (1.0 - w.view(1, -1)) * p_asgc
        else:
            p_mix = w * p_gpr + (1.0 - w) * p_asgc
        return {
            'logp_mix': torch.log(p_mix.clamp_min(1e-12)),
            'p_mix': p_mix,
            'logp_gpr': logp_gpr,
            'p_gpr': p_gpr,
            'logp_asgc': logp_asgc,
            'p_asgc': p_asgc,
            'w': w,
        }

    def get_regularization_loss(self, p_mix: torch.Tensor) -> torch.Tensor:
        """엔트로피/Dirichlet 정규화 손실을 계산하여 합산 반환"""
        reg = p_mix.new_tensor(0.0)
        if self.enable_entropy_reg and self.entropy_lambda != 0.0:
            # 평균 엔트로피: +H(p). 양의 람다면 더 높은 엔트로피를 장려
            entropy = -(p_mix.clamp_min(1e-12) * torch.log(p_mix.clamp_min(1e-12))).sum(dim=1).mean()
            reg = reg + self.entropy_lambda * entropy
        if self.enable_dirichlet_reg and self.dirichlet_alpha != 1.0:
            # 대칭 Dir(α) 사전의 로그우도(-)에 비례하는 항: -(α-1) * sum log p
            reg = reg - (self.dirichlet_alpha - 1.0) * torch.log(p_mix.clamp_min(1e-12)).sum(dim=1).mean()
        return reg


def build_teacher(name: str, in_dim: int, out_dim: int, **kwargs) -> nn.Module:
    """
    Factory to build a heterophily-robust teacher compatible with SimGC.

    Args:
        name: one of {'gprgnn', 'adaptive_sgc'} (case-insensitive)
        in_dim: input feature dimension
        out_dim: number of classes
        **kwargs: model-specific parameters
    """
    key = name.lower()
    if key == 'gprgnn' or key == 'gpr-gnn':
        variant = kwargs.pop('variant', 'mix')
        if variant in ['original', 'mlp']:
            # Extract only supported args for original variant
            num_hops = kwargs.pop('num_hops', 10)
            hidden_dim = kwargs.pop('hidden_dim', 64)
            dropout = kwargs.pop('dropout', 0.5)
            dprate = kwargs.pop('dprate', 0.5)
            alpha = kwargs.pop('alpha', 0.1)
            init = kwargs.pop('init', 'PPR')
            return GPRGNNTeacherOriginal(
                in_dim=in_dim, out_dim=out_dim,
                hidden_dim=hidden_dim, num_hops=num_hops,
                dropout=dropout, dprate=dprate, alpha=alpha, init=init,
            )
        else:
            # Minimal mix-over-hops variant
            num_hops = kwargs.pop('num_hops', 10)
            hidden_dim = kwargs.pop('hidden_dim', None)
            dropout = kwargs.pop('dropout', 0.5)
            use_bn = kwargs.pop('use_bn', False)
            return GPRGNNTeacher(
                in_dim=in_dim, out_dim=out_dim,
                num_hops=num_hops, hidden_dim=hidden_dim,
                dropout=dropout, use_bn=use_bn,
            )
        # 기존 adaptive_sgc -> 1003꺼 쓰기 싫으면 이거로 쓰셈
    # if key == 'adaptive_sgc' or key == 'adaptive-sgc' or key == 'asgcn':
    #     num_hops = kwargs.pop('num_hops', 10)
    #     hidden_dim = kwargs.pop('hidden_dim', None)
    #     dropout = kwargs.pop('dropout', 0.5)
    #     use_bn = kwargs.pop('use_bn', False)
    #     temperature = kwargs.pop('temperature', 1.0)
    #     return AdaptiveSGCTeacher(
    #         in_dim=in_dim, out_dim=out_dim,
    #         num_hops=num_hops, hidden_dim=hidden_dim,
    #         dropout=dropout, temperature=temperature, use_bn=use_bn,
    #     )
    if key == 'adaptive_sgc' or key == 'adaptive-sgc' or key == 'asgc':
        num_hops = kwargs.pop('num_hops', 10)
        dropout = kwargs.pop('dropout', 0.5)
        version = kwargs.pop('version', 'new').lower()
        if version == 'old':
            # Softmax-normalized hop coefficients (simplex) 버전
            hidden_dim = kwargs.pop('hidden_dim', None)
            use_bn = kwargs.pop('use_bn', False)
            temperature = kwargs.pop('temperature', 1.0)
            return AdaptiveSGCTeacher(
                in_dim=in_dim, out_dim=out_dim,
                num_hops=num_hops, hidden_dim=hidden_dim,
                dropout=dropout, temperature=temperature, use_bn=use_bn,
            )
        else:
            # End-to-end feature-wise coeffs 버전
            return ASGCTeacher(
                in_dim=in_dim, out_dim=out_dim,
                num_hops=num_hops, dropout=dropout,
            )
    if key == 'hybrid' or key == 'gpr_asgc' or key == 'gpr-asgc':
        # 공통 인자 셋업
        num_hops = kwargs.pop('num_hops', 10)
        dropout = kwargs.pop('dropout', 0.5)
        variant = kwargs.pop('variant', 'mix')
        hidden_dim = kwargs.pop('hidden_dim', 64)
        dprate = kwargs.pop('dprate', 0.5)
        alpha = kwargs.pop('alpha', 0.1)
        init = kwargs.pop('init', 'PPR')
        use_bn = kwargs.pop('use_bn', False)
        classwise = kwargs.pop('classwise', False)
        enable_entropy_reg = kwargs.pop('enable_entropy_reg', False)
        entropy_lambda = kwargs.pop('entropy_lambda', 0.0)
        enable_dirichlet_reg = kwargs.pop('enable_dirichlet_reg', False)
        dirichlet_alpha = kwargs.pop('dirichlet_alpha', 1.0)
        return HybridTeacher(
            in_dim=in_dim,
            out_dim=out_dim,
            num_hops=num_hops,
            dropout=dropout,
            variant=variant,
            hidden_dim=hidden_dim,
            dprate=dprate,
            alpha=alpha,
            init=init,
            use_bn=use_bn,
            classwise=classwise,
            enable_entropy_reg=enable_entropy_reg,
            entropy_lambda=entropy_lambda,
            enable_dirichlet_reg=enable_dirichlet_reg,
            dirichlet_alpha=dirichlet_alpha,
        )
    raise ValueError(f"Unknown teacher name: {name}")
