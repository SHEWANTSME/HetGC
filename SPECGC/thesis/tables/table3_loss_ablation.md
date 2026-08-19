### Loss Ablation — cora

| Node selection | random | random | random | spectral_importance | spectral_importance | spectral_importance | spectral_hetero | spectral_hetero | spectral_hetero |
| Loss combo | r=0.01 | r=0.05 | r=0.10 | r=0.01 | r=0.05 | r=0.10 | r=0.01 | r=0.05 | r=0.10 |
|---|---|---|---|---|---|---|---|---|---|
| dm_only | 89.00 | 89.62 | 89.52 | 89.94 | 88.84 | 89.06 | 86.32 | 88.64 | 88.34 |
| spec_only | 89.00 | 89.72 | 89.98 | 89.66 | 89.02 | 88.36 | 86.28 | 88.72 | 87.76 |
| het_only | 89.00 | **90.10** | 89.94 | 89.94 | 89.14 | 88.42 | 86.36 | 88.92 | 88.44 |
| spec_het | 89.00 | 90.06 | 90.08 | 89.66 | 89.14 | 88.90 | 86.40 | 89.18 | 88.28 |

### Loss Ablation — actor

| Node selection | random | random | random | spectral_importance | spectral_importance | spectral_importance | spectral_hetero | spectral_hetero | spectral_hetero |
| Loss combo | r=0.01 | r=0.05 | r=0.10 | r=0.01 | r=0.05 | r=0.10 | r=0.01 | r=0.05 | r=0.10 |
|---|---|---|---|---|---|---|---|---|---|
| dm_only | 39.20 | 30.22 | 34.00 | 33.24 | 34.64 | 34.64 | 40.09 | 29.65 | 34.09 |
| spec_only | 39.30 | 36.39 | 37.00 | 38.50 | 35.43 | 37.80 | 40.20 | 37.18 | 37.50 |
| het_only | 39.50 | 36.39 | 37.20 | 38.80 | 36.12 | 37.80 | 40.30 | 37.18 | 37.80 |
| spec_het | 40.50 | 38.39 | 39.00 | 39.50 | 38.12 | 39.84 | **40.80** | 39.18 | 39.50 |

