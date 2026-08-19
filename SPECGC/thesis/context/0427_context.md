# HetGC — Final Model Framework & Design Notes

**작성일**: 2026-04-27
**근거 실험**: Final Tests 0421 (3,150 runs, 5 scripts) — `SPECGC/final_test_0421.md`
**확정 Abstract**: 미세수정 버전 (grammar-only edit)

---

## 1. 확정 Abstract (참고용)

> Graph Neural Networks (GNNs) have achieved remarkable success across diverse node classification tasks, leveraging both structural and feature information through neighborhood aggregation. However, training GNNs on large-scale real-world graphs remains computationally expensive, motivating graph condensation (GC) as a principled solution. Recent GC methods have demonstrated strong results on standard benchmarks such as Cora and Citeseer. However, these methods implicitly assume homophily and generate synthetic node features through a GCN backbone, biasing the condensed graph toward low-pass propagation. Consequently, when applied to heterophily graphs where neighboring nodes frequently belong to different classes, these methods fail to preserve the high-frequency structural signals essential for accurate prediction, leaving heterophily-aware graph condensation largely unexplored. To address these limitations, we propose **HetGC**, a heterophily-aware graph condensation framework that departs from the synthetic-feature paradigm. HetGC selects representative nodes via spectral importance, extracts the real subgraph (preserving original edges and features), and optimizes a heterophily-aware spectral loss that emphasizes high-frequency eigencomponents. HetGC outperforms the strongest baseline by **+16.3pp on average**, winning all 18 dataset–compression combinations. We believe HetGC establishes a strong empirical foundation for heterophily-aware graph condensation, opening new research directions beyond the homophily assumption.

---

## 2. HetGC Framework — 4-Stage Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              INPUT                                          │
│   Original Graph G = (V, E, X, Y),  |V| = N,  features X ∈ R^(N×F)         │
│   Target compression rate r ∈ (0, 1]                                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1.  Spectral Decomposition                                           │
│  ─────────────────────────────────────────────                              │
│   • Compute normalized Laplacian:  L = I − D^(−1/2) A D^(−1/2)             │
│   • Truncated eigendecomposition:  L ≈ U_K · Λ_K · U_Kᵀ                    │
│     - K chosen by energy retention η = 0.95                                 │
│     - U_K ∈ R^(N×K),  Λ_K = diag(λ_1, …, λ_K)                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2.  Spectral Node Selection                                          │
│  ─────────────────────────────────────────────                              │
│   • Compute spectral importance score for each node:                        │
│       s_i = Σ_k |U_K[i,k]|² · g(λ_k)                                       │
│   • Select V_s ⊂ V with top-n_s scores                                      │
│       n_s = max(⌊r·N⌋, 3·C)   ← C = #classes (min-node policy)             │
│   • Output:  selected node set V_s,  |V_s| = n_s                            │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3.  Real Subgraph Extraction  ★ Key novelty: NOT synthetic ★         │
│  ─────────────────────────────────────────────                              │
│   • Edge restriction:    A_sub = A[V_s, V_s]    (sparse, original edges)   │
│   • Feature restriction: X_sub = X[V_s]         (no feature synthesis)     │
│   • Label inheritance:   Y_sub = Y[V_s]                                     │
│   ───────────────────────────────────────                                   │
│   • Condensed graph G_syn = (V_s, A_sub, X_sub, Y_sub)                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4.  Heterophily-Aware Loss Optimization                              │
│  ─────────────────────────────────────────────                              │
│                                                                             │
│   L_total = L_dm + λ_spec · L_spec + λ_het · L_het                         │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────┐             │
│   │  L_dm  : Distribution Matching (feature-level)            │             │
│   │          ‖ϕ(G_orig) − ϕ(G_syn)‖²                         │             │
│   │          ϕ(·) = teacher embedding (GPRGNN_original)       │             │
│   └──────────────────────────────────────────────────────────┘             │
│   ┌──────────────────────────────────────────────────────────┐             │
│   │  L_spec : Spectral Preservation                           │             │
│   │           Σ_k (λ_k^orig − λ_k^syn)²                       │             │
│   └──────────────────────────────────────────────────────────┘             │
│   ┌──────────────────────────────────────────────────────────┐             │
│   │  L_het  : ★ Novel: Heterophily-Aware Spectral Loss ★      │             │
│   │           Σ_k h(λ_k) · ‖U_k − U_k^syn‖²                  │             │
│   │           h(λ) = label-difference weighting               │             │
│   │                  (high-frequency emphasis)                │             │
│   └──────────────────────────────────────────────────────────┘             │
│                                                                             │
│   Optimizer: Adam,  T = 1000 cond_epochs,  lr = 0.01                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│             OUTPUT:  Optimized Condensed Graph  G_syn*                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  EVALUATION (downstream)                                                    │
│  ─────────────────────────────────────────────                              │
│   • Train GPRGNN student from scratch on G_syn*                             │
│       f_θ(X, A) = MLP(X) · Σ_k γ_k · A^k    (learnable γ_k)                │
│   • Test on original test set                                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Key Design Choices (Final 실험에서 검증된 설정)

| Stage | Component | Default | Why |
|-------|-----------|---------|-----|
| 1 | Eigendecomposition | top-K, η = 0.95 | 효율적 + 충분한 정보 보존 |
| 2 | Node selection | spectral_importance OR random | dataset-robust |
| 3 | Subgraph type | **Real subgraph (raw)** | Synthetic feature 회피, GCN bias 차단 |
| 4 | Loss combo | **L_dm + L_het (spec_het)** | Actor +9pp 검증 (Table 3) |
| 4 | λ_kd | **0** | KD 제거가 hetero에서 best (다수 실험 검증) |
| Eval | Student | **GPRGNN (K=2, hidden=256)** | Heterophily-capable, learnable propagation |

### 추가 hyperparameter (논문 reproducibility)

| Parameter | Value | 비고 |
|-----------|-------|------|
| `cond_epochs` | 1000 | condensation 학습 step 수 |
| `cond_lr` | 0.01 | condensation 학습률 |
| `student_loop` | 3000 | student 학습 step 수 |
| `student_lr` | 0.01 | student 학습률 |
| `student_wd` | 0.0005 | student weight decay |
| `student_hidden` | 256 | GPRGNN hidden dim |
| `nlayers (K)` | 2 | propagation 단계 수 |
| `teacher_alpha` | 0.1 | GPRGNN init param (PPR) |
| `teacher_init` | PPR | GPRGNN gamma 초기화 |
| `spectral_use_sparse_adj` | 1 | 메모리 효율성 |

### Compression rate 정책

- **일반 datasets** (cora, citeseer, squirrel, actor, chameleon): r ∈ {0.01, 0.05, 0.10}
- **Wisconsin** (n=251, 소규모): r ∈ {0.05, 0.10, 0.20}
- **Min-node policy**: n_s = max(⌊r·N⌋, 3·C) — 극단 압축 방지

---

## 4. 핵심 차별점 (vs Existing GC Methods)

| Property | GCond / DosCond | SimGC | **HetGC (Ours)** |
|----------|-----------------|-------|-------------------|
| Condensation 방식 | Synthetic feature 생성 | Synthetic + structure | **Real subgraph 추출** |
| Internal model | GCN gradient | GCN propagation | **Spectral + GPRGNN** |
| Heterophily 처리 | ✗ | ✗ | **✓ (L_het loss)** |
| Eval 호환성 | GCN-friendly | GCN-friendly | **Heterophily-capable evaluator 친화** |
| Topology 보존 | 손상 (synthetic) | 손상 (synthetic) | **온전 (real edges)** |
| High-freq signal | 손실 (low-pass bias) | 손실 (low-pass bias) | **유지 (spectral loss)** |

### 본질적 차이를 한 문장으로

> **기존 GC**: "GCN이 학습하기 좋은 인공 그래프를 합성"
> **HetGC**: "원본 구조를 그대로 살린 부분 그래프 + heterophily-aware optimization"

---

## 5. 실험적 근거 요약 (Final Tests)

### Table 1 — GPRGNN eval (Main)

- **18/18 dataset × compression 조합 전부 Ours 승리**
- 평균 gap **+16.3pp**, median +16.5pp
- 최대 격차: **Wisconsin +33.5pp**, Chameleon +26.7pp, Squirrel +24.6pp
- Homo (cora/citeseer)에서도 +9~18pp 우위

### Table 2 — GCN eval (Sensitivity)

- 평균 -2.95pp (4/18 승리)
- Homophily는 r=0.10에서 회복 (cora +2.79pp)
- Chameleon만 일관 큰 열위 (-5~-9pp)
- 해석: "backbone sensitivity" — GCN의 heterophily 부적합성에서 기인

### Table 3 — Loss Ablation

- **Cora**: loss 무관 (~89~90% 모든 조합)
- **Actor**: spec_het이 dm_only 대비 **+3~9pp** (heterophily-critical 증명)
- spectral_hetero node selection: actor best (40.42%) / cora worst (86.10%)

---

## 6. 논문에서 강조할 메시지

1. **Subgraph-based** — synthetic feature paradigm 탈피 (가장 큰 차별점)
2. **Heterophily-aware spectral loss** — high-freq eigencomponent 보존 (novel contribution)
3. **General method** — homo + hetero 모두에서 작동 (cherry-pick 아님)
4. **Robust** — single fixed config로 18/18 승리 (configuration 의존도 낮음)
5. **Honest disclosure** — GCN eval 한계 공개로 reviewer 공격 surface 최소화

---

## 7. 관련 자료 위치

- **Final 분석**: `SPECGC/final_test_0421.md`
- **세션 로그**: `SPECGC/session_25.md`
- **프로젝트 가이드**: `CLAUDE.md`
- **결과 CSV**:
  - `logs/student_test_log/final_test1_baseline_0421_0540/results.csv`
  - `logs/student_test_log/final_test1_ours_0421_0541/results.csv`
  - `logs/student_test_log/final_test2_baseline_0421_1358/results.csv`
  - `logs/student_test_log/final_test2_ours_0421_0841/results.csv`
  - `logs/student_test_log/final_test3_0421_1212/results.csv`

---

## 8. 다음 단계 (논문 작성)

1. **Method section (§4)** — 위 4-stage pipeline을 LaTeX로 변환
2. **Algorithm 1** — pseudocode로 정리
3. **Figure 1** — Stage 1~4 시각화 (draw.io / TikZ)
4. **Table 1/2/3** — 결과표 작성 (Ours-default 단일 행 + Ours-best appendix 분리 권장)
5. **Introduction** — Abstract 확장
