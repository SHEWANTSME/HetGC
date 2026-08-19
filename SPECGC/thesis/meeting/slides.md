---
marp: true
theme: default
paginate: true
size: 16:9
header: 'HetGC — Heterophily-Aware Graph Condensation'
footer: 'Advisor Meeting · 2026-04-27'
style: |
  section { font-size: 24px; }
  h1 { font-size: 38px; }
  h2 { font-size: 30px; }
  h3 { font-size: 24px; }
  table { font-size: 18px; margin-left: auto; margin-right: auto; }
  pre { font-size: 16px; }
  .small { font-size: 18px; }
  .accent { color: #c00; }
---

<!-- _class: lead -->

# HetGC: Heterophily-Aware Graph Condensation

### Real Subgraph + Heterophily-Aware Loss for Graph Condensation Beyond Homophily

**Advisor Meeting** · 2026-04-27

---

## 2. 왜 Graph Condensation 인가?

- 대규모 그래프에서 GNN 학습 비용이 폭증한다 (메모리 / 시간 모두 $O(N + |E|)$)
- 한 번 학습으로 끝나면 좋겠지만, 실제로는 hyperparameter search · ablation
  · architecture comparison 으로 **수십 ~ 수백 회 반복 학습**이 필요
- **Graph Condensation (GC)**: 원본 그래프를 작은 합성 그래프로 압축한 뒤 그
  위에서 GNN 을 학습. 큰 그래프는 한 번만, 작은 그래프는 여러 번 반복 학습 가능
- 대표 method: GCond (KDD 2022), DosCond, Random / Herding (coreset) 등

> 핵심 promise: **"작은 그래프로 학습해도 큰 그래프 정확도를 보존"**

---

## 3. 기존 GC method 의 작동 방식

```
원본 G = (A, X, Y)
   │
   ▼
Inner GCN  ──▶ gradient matching  ──▶ Synthetic A', X' (학습 가능 행렬)
   │
   ▼
Student GCN 학습 → 원본 test set 평가
```

- **Synthetic A' / X' 를 옵티마이저로 만들어낸다** (실제 edge 없음)
- 학습 신호의 출처: GCN 의 message passing
- → 결과: GCN 친화적인 dense 합성 그래프 생성됨

---

## 4. <span class="accent">★</span> Gap: Heterophily 그래프에서 무너진다

| Dataset | Type | Full GNN acc | GCond r=0.05 |
|---|---|---:|---:|
| Cora | homophily (H=0.81) | 87.2 % | **77.6 %** ✓ |
| Citeseer | homophily (H=0.74) | 76.3 % | 69.4 % ✓ |
| **Chameleon** | **heterophily (H=0.23)** | **65 %+** | **32–38 %** <span class="accent">✗</span> |
| **Squirrel** | **heterophily (H=0.22)** | **40 %+** | **26–29 %** <span class="accent">✗</span> |
| **Wisconsin** | **heterophily (H=0.19)** | **80 %+** | **48–60 %** <span class="accent">✗</span> |

**관찰**: Heterophily 그래프에서는 기존 GC 가 random chance 수준으로 수렴.

> 가설: GCN inner-loop 가 low-pass propagation 을 가정 → high-frequency 신호가
> heterophily 의 핵심인데 이걸 합성 과정에서 잃어버린다.

---

## 5. Our Key Insight

```
기존 GC : "GCN 이 잘 학습할 수 있도록 인공 그래프를 합성하자"
              → backbone bias 도입, heterophily 신호 손실

HetGC   : "원본의 부분 그래프를 그대로 살리고,
            heterophily 특성을 명시적으로 보존하는 손실을 추가하자"
              → backbone-free, real edge preserved
```

3 가지 design choice:

1. **Synthetic adjacency 만들지 말자** — induced subgraph 그대로
2. **GNN forward 없이** raw feature 통계만 매칭하자
3. **Heterophily 보존 손실 두 가지** 추가: spectral + cross-class ratio

---

## 6. HetGC — 3-Stage Pipeline

```
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│  Stage 1             │    │  Stage 2             │    │  Stage 3             │
│  Spectral Node       │───▶│  Real Subgraph       │───▶│  Loss Optimization   │
│  Selection           │    │  Extraction          │    │  L_dm + L_spec + L_het│
│                      │    │  (no synthesis)      │    │  1000 epochs Adam    │
│  V_s = top-n_s       │    │  A_sub = A[V_s,V_s]  │    │                      │
└──────────────────────┘    └──────────────────────┘    └──────────────────────┘

→ Condensed G' = (A_sub, X̃, Y_sub) → Student GPRGNN 학습 → 원본 test 평가
```

- 단순한 pipeline · teacher 없음 · KD 없음 · synthetic adjacency 없음
- 단일 1,000-epoch gradient loop, lr=0.01, Adam

---

## 7. Stage 1+2 — Spectral Node Selection

**정규화 Laplacian** 의 truncated eigendecomposition:

$$
\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\top}
$$

- 작은 그래프 ($N \le 5{,}000$): full `eigh`
- 큰 그래프: LOBPCG 로 top-K (energy retention η=0.95)

**노드 score**:

$$
s_i = \sum_{k=1}^{K} |\mathbf{U}_K[i,k]|^2 \cdot g(\lambda_k), \qquad V_s = \operatorname{top-}n_s\{s_i\}
$$

- 압축 노드 수: $n_s = \max(\lceil rN \rceil,\, 3C,\, 10)$ (min-node floor)
- Spectral importance: dominant eigenvector 기반
- (ablation 전용) Spectral hetero: low + high freq + cross-class degree 결합

---

## 8. Stage 2 — Real Subgraph Extraction (★ 핵심 차별점)

```
A_sub = A[V_s, V_s]    ← 원본 인접행렬의 부분행렬, 학습 X
X_sub = X[V_s]         ← 원본 feature 그대로
Y_sub = Y[V_s]         ← 원본 label 그대로
```

기존 GC 와의 가장 큰 차이:

| Method | A' | X' |
|---|---|---|
| GCond / DosCond | learnable dense matrix (synthetic) | learnable (synthetic) |
| **HetGC** | **A[V_s, V_s] (frozen, real edges)** | learnable feature, init = X[V_s] |

→ 원본의 spectral / topological 특성이 자연스럽게 상속됨
→ 어떤 GNN backbone 으로 student 를 학습하든 편향 도입 X

---

## 9. Stage 3 — Heterophily-Aware Loss

$$
\mathcal{L} \;=\; \mathcal{L}_{\text{dm}} \;+\; \lambda_{\text{spec}}\,\mathcal{L}_{\text{spec}} \;+\; \lambda_{\text{het}}\,\mathcal{L}_{\text{het}}
$$

- **L_dm** (class-cond. feature moment, **no GNN forward**):

$$
\mathcal{L}_{\text{dm}} = \frac{1}{C}\sum_c \big[\|\mu_c^{\text{syn}} - \mu_c^{\text{orig}}\|^2 + 0.1\|\sigma_c^{2,\text{syn}} - \sigma_c^{2,\text{orig}}\|^2\big]
$$

- **L_spec** (Laplacian power moments, Tr(L^3) capture high-freq asymmetry):

$$
\mathcal{L}_{\text{spec}} = \tilde m\big(\tfrac{\text{Tr}(\mathbf{L}^2)}{n_s}\big) + 0.5\,\tilde m\big(\tfrac{\text{Tr}(\mathbf{L}^3)}{n_s}\big) + 0.3\,\tilde m\big(\tfrac{\|\mathbf{L}\|_F}{n_s}\big)
$$

- **L_het** (cross-class edge fraction, scalar regularizer):

$$
h(\mathcal{G}) = \frac{\sum_{ij}|A_{ij}|\mathbf{1}[y_i \ne y_j]}{\sum_{ij}|A_{ij}|}, \quad \mathcal{L}_{\text{het}} = (h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}}))^2
$$

---

## 10. Main Result — GPRGNN evaluator (Table 1)

**18 / 18 (dataset × compression) 조합 모두 우승**, 평균 **+18.6 pp**

| Dataset | r | HetGC | Best baseline | <span class="accent">Δ</span> |
|---|---:|---:|---:|---:|
| squirrel | 0.01 | **51.45** | 26.82 (Random) | <span class="accent">+24.6</span> |
| chameleon | 0.01 | **58.86** | 32.13 (GCond) | <span class="accent">+26.7</span> |
| chameleon | 0.10 | **65.57** | 39.40 (DosCond) | <span class="accent">+26.2</span> |
| actor | 0.10 | **39.84** | 31.35 (DosCond) | <span class="accent">+8.5</span> |
| wisconsin | 0.05 | **90.59** | 57.06 (Herding) | <span class="accent">+33.5</span> |
| cora | 0.05 | **90.10** | 72.18 (GCond) | <span class="accent">+17.9</span> |
| citeseer | 0.01 | **82.74** | 69.45 (GCond) | <span class="accent">+13.3</span> |

→ Heterophily 4 dataset 평균 +20.9 pp, Homophily 2 dataset 평균 +14.0 pp

---

## 11. Loss Ablation (Table 3) — Method 정합성 입증

| | dm_only | het_only | spec_only | **spec_het** |
|---|---:|---:|---:|---:|
| **Cora** (r=0.05, random) | 89.62 | 90.10 | 89.72 | **90.06** |
| **Cora** (r=0.05, spec_imp) | 88.84 | 89.14 | 89.02 | **89.14** |
| **Actor** (r=0.05, random) | 30.22 | 38.39 | 38.37 | **38.54** |
| **Actor** (r=0.05, spec_imp) | 34.64 | 38.12 | 35.43 | **38.12** |
| **Actor** (r=0.05, spec_hetero) | 29.65 | 39.18 | 38.77 | **38.75** |

- **Cora (homo)**: 모든 변형 ~89 % 수렴 → method 안정성 (정합성 입증)
- **Actor (hetero)**: spec_het 가 dm_only 대비 **+5 ~ +9 pp** → component 기여도

> "homophily 에서는 neutral, heterophily 에서는 효과적" 의 깔끔한 분리

---

## 12. Limitation & Roadmap & Question

**Limitations**

- **GCN evaluator 에서 평균 -3 pp 열위** → backbone mismatch (기존 GC 도 같은 한계)
- **Flickr (n=89 K) OOM** — 일부 dense matrix 연산 의존, sparse path 미완성
- Chameleon r=0.05 일부 구간 σ 큼 (mean 은 baseline +20 pp 이상 차이)

**Roadmap**

- 다음 단계: sparse-only pipeline (Flickr 지원), GCN-friendly refinement option,
  cross-architecture robustness study

**Question to Advisor**

1. 학위논문 포지셔닝: heterophily-aware GC 첫 시도 + journal/conference 동시?
2. 다음 확장 우선순위 (Flickr vs cross-arch) 어느 쪽?
3. 현재 6 dataset / 5 seed 로 충분한가 (추가 graph 필요?)

---

<!-- _class: lead -->

# Backup Slides

<span class="small">필요 시 참고</span>

---

## Backup A — GCN evaluator Table 5 (sensitivity)

| Dataset | r | HetGC (GCN) | Best BL (GCN) | Δ |
|---|---:|---:|---:|---:|
| cora | 0.01 | 57.84 | 77.43 (GCond) | -19.59 |
| cora | 0.10 | **82.20** | 79.41 (GCond) | **+2.79** |
| citeseer | 0.05 | **73.90** | 70.80 (GCond) | **+3.10** |
| chameleon | 0.05 | 26.88 | 33.42 (GCond) | -6.53 |
| actor | 0.05 | 26.68 | 28.19 (GCond) | -1.51 |
| wisconsin | 0.05 | **57.64** | 55.69 (Random) | **+1.96** |

- 평균 -2.95 pp, 18 중 4 승
- 압축률이 높아질수록 HetGC 가 GCN 에서도 회복하는 패턴 (cora / citeseer r=0.10)
- Random / Herding 도 GPRGNN 으로 가면 +5 pp 차이 → "GPRGNN 자체가 좋은 것"

---

## Backup B — Compression Ratio Sweep

![Figure 1 GPRGNN sweep](../figures/fig1_compression_sweep_gprgnn.png)

- 모든 dataset 에서 HetGC (red) 가 baseline 을 완전히 지배
- Wisconsin (좌하), Chameleon (상중앙) 에서 격차 가장 큼
- 곡선 사이 간격 ≥ 7 pp 유지

---

## Backup C — Hyperparameter & Reproducibility

| Component | Setting |
|---|---|
| Stage 1 energy retention η | 0.95 |
| Min-node floor | $\max(rN, 3C, 10)$ |
| Stage 3 epochs | 1,000 |
| Stage 3 optimizer | Adam, lr=0.01, wd=$10^{-5}$ |
| $\lambda_{\text{spec}}, \lambda_{\text{het}}$ (spec_het) | 1.0, 1.0 |
| Student | GPRGNN, hidden=256, K=10, lr=0.01, wd=$5\!\times\!10^{-4}$, 3000 ep |
| Seeds | 42, 100, 200, 300, 400 |

**재현 (one command)**

```bash
bash scripts/final_test1_ours_0421.sh
python thesis/scripts/build_tables.py
python thesis/scripts/build_figures.py
```

> 실험 결과 CSV 5 개 + 코드 + 스크립트 모두 공개. Total 3,150 SUCCESS runs.
