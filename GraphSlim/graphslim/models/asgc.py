"""ASGC (Adaptive SGC) for GraphSlim eval — feature-wise learnable filter
coefficients over K-hop propagation, matched to SPECGC's `ASGCTeacher`.

Adapted from `heterophily_teachers.ASGCTeacher` to follow GraphSlim's
`(x, adj)` forward signature where `adj` is a SparseTensor or dense Tensor
(already GCN-normalized at the data-loading stage by GraphSlim).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_sparse
from torch_sparse import SparseTensor

from graphslim.models.base import BaseGNN


class ASGC(BaseGNN):
    """End-to-end trainable ASGC: learns feature-wise (F × K+1) filter weights.

    Forward:
      1. z_k = A^k · x      for k = 0, ..., K
      2. h   = sum_k z_k * coeffs[:, k]   (per-feature broadcast)
      3. out = log_softmax(W h)

    Args (read from `args`):
      nlayers : K (number of propagation hops; SPECGC default 2)
      hidden  : unused (ASGC has no MLP encoder)
      dropout : applied before propagation and after filtered features

    Notes:
      - GraphSlim's eval pipeline pre-normalizes adjacency, so we treat `adj`
        as already-normalized A_hat. No extra gcn_norm here.
      - Matches SPECGC's ASGCTeacher in `heterophily_teachers.py`.
    """

    def __init__(self, nfeat, nhid, nclass, args, mode='train'):
        super(ASGC, self).__init__(nfeat, nhid, nclass, args, mode)

        # K = number of propagation hops (SPECGC reuses --nlayers for K).
        self.K = self.nlayers

        # Feature-wise filter coefficients: (F, K+1)
        self.coeffs = nn.Parameter(torch.empty(nfeat, self.K + 1))
        # Final per-class linear classifier
        self.classifier = nn.Linear(nfeat, nclass)

        # GraphSlim BaseGNN expects self.layers to exist; populate with the
        # classifier so optimizer / weight_decay groups still apply correctly.
        self.layers.append(self.classifier)

        self.reset_parameters()

    def reset_parameters(self):
        # Avoid super().reset_parameters() since BaseGNN/MyLinear assumes a
        # specific layer layout; we initialize ours directly.
        nn.init.xavier_uniform_(self.coeffs)
        self.classifier.reset_parameters()

    def initialize(self):
        self.reset_parameters()

    def _propagate(self, x, adj):
        """Return stacked tensor of shape (K+1, N, F): [x, Ax, A^2 x, ...]."""
        zs = [x]
        z = x
        for _ in range(self.K):
            if isinstance(adj, SparseTensor):
                z = torch_sparse.matmul(adj, z)
            elif isinstance(adj, list):  # multi-relational adjacency list
                z = torch_sparse.matmul(adj[0], z)
            else:
                z = adj @ z
            zs.append(z)
        return torch.stack(zs, dim=0)  # (K+1, N, F)

    def forward(self, x, adj, output_layer_features=False):
        x = F.dropout(x, p=self.dropout, training=self.training)

        # (K+1, N, F)
        z_stack = self._propagate(x, adj)

        # Per-feature, per-hop filter -> (N, F)
        x_filtered = torch.einsum('knf,fk->nf', z_stack, self.coeffs)
        x_filtered = F.dropout(x_filtered, p=self.dropout, training=self.training)

        logits = self.classifier(x_filtered)
        if output_layer_features:
            return x_filtered, F.log_softmax(logits, dim=1)
        return F.log_softmax(logits, dim=1)
