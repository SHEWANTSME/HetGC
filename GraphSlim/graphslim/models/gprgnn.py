"""GPR-GNN for GraphSlim eval — learnable hop-wise propagation.
Based on APPNP architecture with learnable gamma_k coefficients per hop
(Chien et al., "Adaptive Universal Generalized PageRank Graph Neural Network", ICLR 2021).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_sparse
from torch_sparse import SparseTensor

from graphslim.models.base import BaseGNN
from graphslim.models.layers import MyLinear


class GPRGNN(BaseGNN):
    """
    GPR-GNN: MLP encoder → learnable gamma-weighted K-hop propagation.

    SPECGC default settings: nlayers(K)=2, alpha=0.1, init=PPR, hidden=256.
    """

    def __init__(self, nfeat, nhid, nclass, args, mode='train'):
        super(GPRGNN, self).__init__(nfeat, nhid, nclass, args, mode)

        # ntrans = number of MLP encoder layers (>=2 for 2-layer MLP encoder)
        # SPECGC uses 2 linear layers (lin1, lin2). We replicate.
        self.layers.append(MyLinear(nfeat, nhid))
        if self.with_bn:
            self.bns = nn.ModuleList()
            self.bns.append(nn.BatchNorm1d(nhid))
        self.layers.append(MyLinear(nhid, nclass))

        # dprate: extra dropout before propagation (GPRGNN-specific)
        # SPECGC default dprate=0.0, use args.dprate if provided, else 0.0
        self.dprate = getattr(args, 'dprate', 0.0)

        # Propagation hops K (reuse nlayers; SPECGC default K=2 but paper default K=10).
        # We follow SPECGC: nlayers → K.
        self.K = self.nlayers

        # Init learnable gamma_k per hop (K+1 params).
        init = getattr(args, 'gpr_init', 'PPR').upper()
        alpha_val = self.alpha
        if init == 'PPR':
            temp = alpha_val * (1 - alpha_val) ** np.arange(self.K + 1)
            temp[-1] = (1 - alpha_val) ** self.K
        elif init == 'NPPR':
            temp = alpha_val ** np.arange(self.K + 1)
            temp = temp / np.sum(np.abs(temp))
        elif init == 'RANDOM':
            bound = np.sqrt(3 / (self.K + 1))
            temp = np.random.uniform(-bound, bound, self.K + 1)
            temp = temp / np.sum(np.abs(temp))
        elif init == 'WS':
            temp = alpha_val * np.ones(self.K + 1)
        else:  # SGC-like
            temp = np.zeros(self.K + 1)
            temp[int(alpha_val)] = 1.0
        self.gamma = nn.Parameter(torch.tensor(temp, dtype=torch.float))

        activation_functions = {
            'sigmoid': torch.sigmoid, 'tanh': torch.tanh, 'relu': F.relu,
            'linear': lambda x: x, 'softplus': F.softplus,
            'leakyrelu': F.leaky_relu, 'relu6': F.relu6, 'elu': F.elu,
        }
        self.activation = activation_functions.get(args.activation, F.relu)

    def initialize(self):
        super().initialize()
        # Re-init gamma per current PPR/init config
        init = getattr(self.args, 'gpr_init', 'PPR').upper()
        alpha_val = self.alpha
        with torch.no_grad():
            if init == 'PPR':
                for k in range(self.K + 1):
                    self.gamma.data[k] = alpha_val * (1 - alpha_val) ** k
                self.gamma.data[-1] = (1 - alpha_val) ** self.K

    def forward(self, x, adj, output_layer_features=False):
        # MLP encoder
        for ix, layer in enumerate(self.layers):
            x = layer(x)
            if ix != len(self.layers) - 1:
                x = self.bns[ix](x) if self.with_bn else x
                x = self.activation(x)
                x = F.dropout(x, self.dropout, training=self.training)

        # Pre-propagation dropout (GPRGNN-specific)
        if self.dprate > 0.0:
            x = F.dropout(x, p=self.dprate, training=self.training)

        # Gamma-weighted propagation
        hidden = x * self.gamma[0]
        for k in range(self.K):
            if isinstance(adj, SparseTensor):
                x = torch_sparse.matmul(adj, x)
            else:
                x = adj @ x
            hidden = hidden + self.gamma[k + 1] * x

        x = hidden.view(-1, hidden.shape[-1])
        return F.log_softmax(x, dim=1)

    def forward_sampler(self, x, adjs):
        # MLP encoder
        for ix, layer in enumerate(self.layers):
            x = layer(x)
            if ix != len(self.layers) - 1:
                x = self.bns[ix](x) if self.with_bn else x
                x = self.activation(x)
                x = F.dropout(x, self.dropout, training=self.training)

        if self.dprate > 0.0:
            x = F.dropout(x, p=self.dprate, training=self.training)

        hidden = x * self.gamma[0]
        for k, (adj, _, size) in enumerate(adjs):
            x = x[: size[1]] if k == 0 else x
            x = torch_sparse.matmul(adj, x)
            hidden = hidden[: size[1]] if k == 0 else hidden
            hidden = hidden + self.gamma[k + 1] * x

        if self.multi_label:
            return torch.sigmoid(hidden)
        return F.log_softmax(hidden, dim=1)
