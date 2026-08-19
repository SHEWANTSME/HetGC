"""
배석주 교수님 지적 검증: spectral_importance 가 사실상 degree 순위인가?

normalized adjacency A_norm = D^{-1/2} A D^{-1/2} 의 dominant eigenvector v* 를
models/advanced_condensation_strategies.py 와 동일한 10-step power iteration 으로
근사한 뒤, |v*| 와 degree 의 (1) Spearman 상관, (2) Perron 이론값 sqrt(deg) 와의
상관, (3) top-k 노드 집합 중복률을 측정한다.

사용: cd /workspaces/SPEC_GC_KJH97/SPECGC && pyenv activate myenv && python thesis/my_paper_0528/revisions/verify_spectral_importance.py
"""
import sys, os
sys.path.insert(0, "/workspaces/SPEC_GC_KJH97/SPECGC")
import numpy as np
import torch
from scipy.stats import spearmanr
from utils import get_dataset
import deeprobust.graph.utils as dr_utils  # noqa (ensure env parity)

DATASETS = ["cora", "citeseer", "squirrel", "chameleon", "actor"]
K_FRAC = 0.05  # top-5% nodes


def dominant_eigvec_power_iter(adj_dense, steps=10):
    """models/advanced_condensation_strategies.py _select_nodes_spectral_lowfreq 재현."""
    n = adj_dense.shape[0]
    deg = adj_dense.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    adj_norm = deg_inv_sqrt.unsqueeze(1) * adj_dense * deg_inv_sqrt.unsqueeze(0)
    v = torch.ones(n) / n
    for _ in range(steps):
        v = torch.mm(adj_norm, v.unsqueeze(1)).squeeze(1)
        v = v / (v.norm() + 1e-8)
    return v, deg


def main():
    print(f"{'dataset':<10} {'n':>6} {'rho(|v*|,deg)':>14} {'rho(|v*|,sqrtdeg)':>18} "
          f"{'top-k overlap':>14}")
    print("-" * 70)
    for ds in DATASETS:
        try:
            data = get_dataset(ds, normalize_features=True)
            adj, feat = dr_utils.to_tensor(data.adj, data.features, device="cpu")
            adj_dense = adj.to_dense() if adj.is_sparse else adj
            adj_dense = adj_dense.float()
            v, deg = dominant_eigvec_power_iter(adj_dense, steps=10)
            vabs = v.abs().numpy()
            degnp = deg.numpy()
            n = len(degnp)
            rho_deg = spearmanr(vabs, degnp).correlation
            rho_sqrt = spearmanr(vabs, np.sqrt(degnp + 1e-12)).correlation
            k = max(1, int(K_FRAC * n))
            top_v = set(np.argsort(-vabs)[:k].tolist())
            top_d = set(np.argsort(-degnp)[:k].tolist())
            overlap = len(top_v & top_d) / k
            print(f"{ds:<10} {n:>6} {rho_deg:>14.4f} {rho_sqrt:>18.4f} {overlap:>13.1%}")
        except Exception as e:
            print(f"{ds:<10}  ERROR: {e}")


if __name__ == "__main__":
    main()
