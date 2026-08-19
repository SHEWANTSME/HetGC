# Table: Figure 4 spectrum — multi-seed summary

**Setting**: $r=0.05$, `spectral_importance`, seeds $\{42,100,200,300,400\}$ ($n=5$). **W1**: 1D Wasserstein distance between condensed Laplacian eigenvalues and $L_{\mathrm{orig}}$ (lower = closer to full-graph spectrum). **$\mathbb{E}[\lambda]$**: mean eigenvalue of each Laplacian.

## cora

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.0810 ± 0.0000 | 0.0810 ± 0.0000 | 0.2106 ± 0.0093 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## citeseer

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.1407 ± 0.0000 | 0.1400 ± 0.0000 | 0.2282 ± 0.0093 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## squirrel

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.0770 ± 0.0000 | 0.0877 ± 0.0000 | 0.0856 ± 0.0068 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## chameleon

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.0875 ± 0.0000 | 0.0816 ± 0.0000 | 0.0652 ± 0.0095 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## actor

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.1104 ± 0.0000 | 0.0379 ± 0.0000 | 0.2880 ± 0.0022 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## wisconsin

| Metric | $L_{\mathrm{orig}}$ | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- | --- |
| **W1 to orig** ↓ | 0 | 0.1458 ± 0.0000 | 0.0747 ± 0.0000 | 0.1318 ± 0.0082 |
| **$\mathbb{E}[\lambda]$** | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

---

## Summary (all datasets)

### W1 to $L_{\mathrm{orig}}$ (mean ± std over seeds)

| Dataset | HetGC spec\_het | HetGC raw | GCond |
| --- | --- | --- | --- |
| cora | 0.0810 ± 0.0000 | 0.0810 ± 0.0000 | 0.2106 ± 0.0093 |
| citeseer | 0.1407 ± 0.0000 | 0.1400 ± 0.0000 | 0.2282 ± 0.0093 |
| squirrel | 0.0770 ± 0.0000 | 0.0877 ± 0.0000 | 0.0856 ± 0.0068 |
| chameleon | 0.0875 ± 0.0000 | 0.0816 ± 0.0000 | 0.0652 ± 0.0095 |
| actor | 0.1104 ± 0.0000 | 0.0379 ± 0.0000 | 0.2880 ± 0.0022 |
| wisconsin | 0.1458 ± 0.0000 | 0.0747 ± 0.0000 | 0.1318 ± 0.0082 |
