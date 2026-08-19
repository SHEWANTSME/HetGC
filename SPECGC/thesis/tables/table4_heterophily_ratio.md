# Table 4 — Heterophily Ratio Preservation (r=0.05, seed=42)

정의: $h(\mathcal{G}) = \frac{\sum_{ij} |A_{ij}|\,\mathbf{1}[y_i \ne y_j]}{\sum_{ij}|A_{ij}|}$.
각 열은 condensation 후 그래프에서의 heterophily ratio를 보고한다.

| dataset | $h(\mathcal{G}_{orig})$ | HetGC spec_het | HetGC raw | GCond | Δ(spec-orig) | Δ(raw-orig) | Δ(GCond-orig) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cora | 0.190 | 0.213 | 0.210 | 1.000 | +0.023 | +0.020 | +0.810 |
| citeseer | 0.264 | 0.207 | 0.205 | 1.000 | -0.057 | -0.060 | +0.736 |
| squirrel | 0.776 | 0.667 | 0.669 | 0.803 | -0.109 | -0.107 | +0.027 |
| chameleon | 0.765 | 0.521 | 0.539 | 0.689 | -0.244 | -0.226 | -0.076 |
| actor | 0.781 | 0.783 | 0.780 | 0.803 | +0.002 | -0.001 | +0.022 |
| wisconsin | 0.804 | 0.936 | 0.941 | 0.990 | +0.132 | +0.137 | +0.186 |

해석 가이드:
- HetGC의 목적은 $h(\mathcal{G}_{syn})$를 $h(\mathcal{G}_{orig})$에 가깝게 유지하는 것.
- GCond가 homophily 쪽으로 쏠리는 경향(heterophily ratio 감소)이 나타나면, heterophily 성능 열위와 정합적인 메커니즘 증거로 해석 가능.