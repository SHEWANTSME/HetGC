"""APPNP student model for HetGC evaluator robustness study (Ch5 §5.2).

Uses PyG's APPNP propagation layer with a 2-layer MLP for feature transformation.
Forward signature matches GPRGNN/ASGC: (x, edge_index, edge_weight=None).
"""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP as APPNPProp


class APPNPStudent(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, K=10, alpha=0.1, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.prop = APPNPProp(K=K, alpha=alpha)
        self.dropout = dropout

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        x = self.prop(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=-1)
