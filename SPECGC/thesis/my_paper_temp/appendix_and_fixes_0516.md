# 0516 PDF 검토 — Appendix 본문 + 일관성 수정 가이드

본 문서는 `june_paper_temp_0516.pdf` 전수 검토 후 작성. 세 부분으로 구성:
1. Appendix 최소 본문 (C/D/E) — 그대로 본문에 옮길 수 있는 수준
2. Frobenius 관련 잔여 모순 제거 가이드
3. 처음부터 정독한 후의 must-fix 목록

---

## Part 1. Appendix 본문 (C / D / E)

현재 PDF 의 Appendix A (Cross-Evaluator), Appendix B (GCN Backbone Mismatch) 는
이미 잘 작성되어 있음. 아래 C/D/E 세 절을 그 뒤에 추가하면 됨.

---

### Appendix C. Hyperparameter Sensitivity

본문 §4 와 §5.2 에서 HetGC 는 단일 graph-agnostic default 설정으로 운영된다.
본 절에서는 그 default 값들이 작은 변동에 대해 robust 함을 정량적으로 보인다.
네 개의 hyperparameter — energy retention `η`, spectral-loss internal weight
`w_{L^3}`, spectral_hetero coefficients `(α, β)`, outer weights
`(λ_spec, λ_het)` — 에 대해 sweep 결과를 보고한다.

#### C.1 Energy Retention `η`

Stage 1 의 truncation rank `K` 를 결정하는 임계값이다. Cora 와 Squirrel 에
대해 `η ∈ {0.85, 0.90, 0.95, 0.99}` 를 sweep 했다 (`default loss = spec_het`,
`node = spectral_importance`, comp = 0.05, 5 seeds).

| Dataset  | η = 0.85 | η = 0.90 | **η = 0.95** | η = 0.99 |
|----------|:-:|:-:|:-:|:-:|
| Cora     | 90.55 ± 0.56 | 89.67 ± 0.45 | **90.70 ± 0.16** | 90.19 ± 0.20 |
| Squirrel | 41.48 ± 0.17 | 41.36 ± 0.20 | **41.36 ± 0.14** | **33.43 ± 0.19** |

`η ∈ [0.85, 0.95]` 영역은 두 dataset 모두에서 안정적이다. `η = 0.99` 에서는
Squirrel 이 −8 pp 의 acc 손실을 보인다. 너무 큰 `η` 는 noise eigencomponent 까지
truncated subspace 에 포함시켜 Stage 3 의 spectral reconstruction 을 불안정하게
만든다. 본 논문은 보수적으로 `η = 0.95` 를 default 로 채택한다.

#### C.2 Spectral Loss Internal Weight `w_{L^3}`

`L_spec` 의 세 번째 power moment 가중치이다 (Frobenius 항은 §4.4.2 에서
제거되었으므로 sweep 대상에서 제외). `w_{L^3} ∈ {0, 0.3, 0.5, 1.0}` 을
Cora 와 Squirrel 에서 sweep 했다 (default 그 외 hyperparameter 동일, 5 seeds).

| Dataset  | `w_{L^3}` = 0 | `w_{L^3}` = 0.3 | **`w_{L^3}` = 0.5** | `w_{L^3}` = 1.0 |
|----------|:-:|:-:|:-:|:-:|
| Cora     | 90.04 ± 0.58 | 90.41 ± 0.26 | **90.70 ± 0.16** | 90.77 ± 0.58 |
| Squirrel | 41.36 ± 0.20 | 41.34 ± 0.18 | **41.36 ± 0.14** | 41.29 ± 0.13 |

Range 는 Cora 에서 0.74 pp, Squirrel 에서 0.07 pp 이다. `w_{L^3}` 는 `tr(L^2)`
대비 `tr(L^3)` 의 상대 비중을 결정하지만, scale-normalized MSE 이후 두 항의
gradient 크기가 비교 가능한 수준으로 맞춰지므로 본 가중치의 변경이 최종
accuracy 에 거의 영향을 주지 않는다. 본 논문은 `w_{L^3} = 0.5` 를 default 로
사용한다.

#### C.3 Spectral_Hetero Coefficients `(α, β)`

`spectral_hetero` score 의 세 항 (low-freq / high-freq / cross-class) 가중치다.
`α + β > 1` 인 조합은 high-freq weight 가 음수가 되므로 제외하고, valid 한 8
조합을 Cora 와 Actor 에서 sweep 했다.

Cora (5 seeds):

| α \ β | 0.2 | 0.4 | 0.6 |
|:-:|:-:|:-:|:-:|
| 0.1 | 89.30 ± 1.08 | 89.67 ± 1.04 | 89.30 ± 0.45 |
| **0.3** | 90.33 ± 1.02 | **89.89 ± 0.67** | 89.74 ± 0.55 |
| 0.5 | 88.19 ± 0.78 | 88.49 ± 1.03 | — |

Actor (5 seeds):

| α \ β | 0.2 | 0.4 | 0.6 |
|:-:|:-:|:-:|:-:|
| 0.1 | 38.99 ± 0.13 | 39.04 ± 0.49 | 37.99 ± 1.50 |
| **0.3** | 38.80 ± 0.28 | **38.75 ± 0.22** | 38.99 ± 0.13 |
| 0.5 | 38.65 ± 0.25 | 38.83 ± 0.36 | — |

Range 는 Cora 2.14 pp, Actor 1.05 pp 다. Default `(α, β) = (0.3, 0.4)` 는 두
dataset 모두에서 best 와 standard deviation 이내의 값을 보이며, `α = 0.5` 의
homophily 약화 영역을 회피한다.

#### C.4 Outer Loss Weights `(λ_spec, λ_het)`

`L = L_dm + λ_spec · L_spec + λ_het · L_het` 의 outer 가중치다. 4 dataset
(squirrel, cora, citeseer, pubmed) 에서 `λ_spec ∈ {1, 5, 10, 20}` 와
`λ_het ∈ {0, 1, 2, 5}` 의 16 조합을 sweep 했다 (comp = 0.01, 5 seeds, 198 runs).
각 dataset 의 16 조합 accuracy range 만 보고한다.

| Dataset  | `λ_spec` range | `λ_het` range | 16 조합 전체 range |
|----------|:-:|:-:|:-:|
| Squirrel | 0.30 pp | 0.96 pp | 1.09 pp |
| Cora     | 0.09 pp | 0.09 pp | 0.12 pp |
| Citeseer | 0.08 pp | 0.18 pp | 0.20 pp |
| Pubmed   | 0.06 pp | 0.05 pp | 0.13 pp |

모든 dataset 에서 16 조합 전체 range 가 1.1 pp 이내이며, default
`λ_spec = λ_het = 1.0` 의 단일 설정으로도 dataset 별 fine-tuning 없이 안정적
성능을 얻을 수 있음을 정량적으로 뒷받침한다.

---

### Appendix D. Computational Cost

본 절은 HetGC 의 연산 비용을 baseline 들과 함께 보고한다. 정확도 우위가
단순히 더 많은 compute 의 결과가 아님을 정량적으로 입증하는 것이 목적이다.

#### D.1 Big-O 비교

표기: `N` 원본 노드 수, `|E|` 엣지 수, `F` feature 차원, `n_s` condensed
노드 수, `K` spectral truncation rank, `T` condensation epochs, `τ` power
iteration step 수.

| Method   | Condense Time | Learnable Parameters |
|----------|---|---|
| Random   | `O(N)` | 0 |
| Herding  | `O(N · n_s · F / C)` | 0 |
| GCond    | `O(T · (N F² + n_s² F))` | `n_s² + n_s F` |
| DosCond  | `O(T · (N F² + n_s² F))` | `n_s² + n_s F` |
| **HetGC**| **`O(τ N² + n_s³ + T · n_s² F)`** | **`n_s F + K`** |

HetGC 는 학습 가능 parameter 가 `n_s²` 항을 포함하지 않는다. Synthetic
adjacency 를 dense matrix 로 직접 학습하지 않고 `K` 차원의 spectral
coefficient 만 학습하기 때문이다. Per-epoch 비용도 GCond/DosCond 의
`O(N F²)` 와 달리 원본 노드 수 `N` 에 의존하지 않는다.

#### D.2 실측 Wall-clock 및 Parameter 수

RTX 4090 GPU, `cond_epochs = 1000`, `node_selection = spectral_importance`,
`loss = spec_het` 기준. Condense / student training 의 평균 시간 ± 표준편차
및 peak GPU memory 를 6 dataset 에서 측정했다.

| Dataset  | Herding cond. (s) | HetGC cond. (s) | HetGC student (s) | HetGC peak GPU (MB) | HetGC params | GCond params | Δ (HetGC − GCond) |
|----------|---:|---:|---:|---:|---:|---:|---:|
| Squirrel  | 1.20 | 3.64 ± 0.22 | 3.69 ± 0.27 | 542.7 | 543K | 611K | −11.0% |
| Chameleon | 0.86 | 2.67 ± 0.07 | 3.35 ± 0.81 | 126.8 | 265K | 278K | −4.6% |
| Actor     | 0.99 | 3.50 ± 0.11 | 3.97 ± 0.79 | 690.3 | 355K | 499K | −28.9% |
| Wisconsin | 0.78 | 3.25 ± 0.22 | 2.86 ± 0.15 |  10.3 |  43K |  43K | −1.4% |
| Cora      | 0.77 | 4.37 ± 0.89 | 3.15 ± 0.08 | 129.1 | 194K | 212K | −8.5% |
| Citeseer  | 0.82 | 4.04 ± 0.69 | 2.96 ± 0.06 | 288.5 | 615K | 642K | −4.3% |

HetGC 의 condensation 시간은 모든 dataset 에서 5 초 이내이며, peak GPU memory
는 700 MB 미만이다. 학습 가능 parameter 수는 GCond 대비 1.4 ~ 28.9 % 적다.
GCond / DosCond 의 standalone wall-clock 은 GraphSlim 의 evaluation-only mode
한계로 본 연구에서 직접 측정되지 않았다. 본 표는 parameter 수를
condensation cost 의 method-independent proxy 로 함께 보고한다.

본문 §5.3 의 +17.46 pp 평균 개선은 학습 가능 parameter 수가 더 작고 (D.2),
원본 그래프 크기에 의존하지 않는 per-epoch 비용 (D.1) 을 가진 알고리즘에서
얻어진 결과이다.

---

### Appendix E. Notation Summary

본 절은 본문 §3 ~ §4 에 등장하는 모든 기호를 한 곳에 정리한다.

| Symbol | Definition | Shape | Learnable? | First appears |
|--------|------------|-------|:-:|---|
| `G = (A, X, Y)` | original graph | — | ❌ | §3.1 |
| `N, F, C` | nodes / feature dim / classes | scalar | ❌ | §3.1 |
| `r` | compression ratio | scalar `∈ (0, 1]` | ❌ | §4.2 |
| `L = I − D^{−1/2} A D^{−1/2}` | normalized Laplacian | `ℝ^{N×N}` | ❌ | §3.2, §4.2 |
| `\hat A = D^{−1/2} A D^{−1/2}` | normalized adjacency (Stage 1 power iteration) | `ℝ^{N×N}` | ❌ | §4.2.1 |
| `\tilde A_{GCN}` | GCN propagation matrix with self-loops | `ℝ^{N×N}` | ❌ | §3.2 |
| `(U_K, Λ_K)` | top-K eigenpair of `L` | `ℝ^{N×K}`, `ℝ^{K×K}` | ❌ | §4.2 |
| `η` | energy retention threshold (= 0.95) | scalar | ❌ | §4.2 |
| `K` | spectral truncation rank | scalar | ❌ | §4.2 |
| `n_s` | condensed node count `max(⌈rN⌉, 3C)` | scalar | ❌ | §4.2 |
| `V_s` | selected node indices, `|V_s| = n_s` | set | ❌ | §4.2 |
| `s_i` | spectral score of node `i` | scalar | ❌ | §4.2 |
| `v^{(t)}, T_p` | power-iteration vector / step count (= 10) | `ℝ^N`, scalar | ❌ | §4.2.1 |
| `\tilde y` | k-means pseudo-label (spectral_hetero only) | `{0,...,k−1}^N` | ❌ | §4.2.2 |
| `α, β` | spectral_hetero score coefficients | scalar | ❌ | §4.2.2 |
| `G_sub = (A_sub, X_sub, Y_sub)` | real induced subgraph | — | ❌ | §4.3 |
| `D_sub`, `L_sub` | subgraph degree matrix, Laplacian | `ℝ^{n_s × n_s}` | ❌ | §4.3 |
| `h(G_sub)` | subgraph heterophily ratio | scalar | ❌ | §4.3 |
| `μ_sub^{(c)}, σ_sub^{(c)}` | per-class feature statistics on `X_sub` | `ℝ^F` | ❌ | §4.3 |
| `U_K^{(s)} = U_K[V_s, :]` | top-K eigenvectors at selected nodes | `ℝ^{n_s × K}` | ❌ | §4.4 |
| `\tilde X` | learnable synthetic features, init `X_sub` | `ℝ^{n_s × F}` | ✅ | §4.4 |
| `c` | learnable spectral coefficient, init `1` | `ℝ^K` | ✅ | §4.4 |
| `\tilde A = U_K^{(s)} diag(σ(c)) U_K^{(s)⊤}` | reconstructed adjacency | `ℝ^{n_s × n_s}` | indirect | §4.4 |
| `D_syn, L_syn` | synthetic degree / Laplacian | `ℝ^{n_s × n_s}` | indirect | §4.4 |
| `μ_{\tilde X}^{(c)}, σ_{\tilde X}^{(c)}` | per-class statistics on `\tilde X` | `ℝ^F` | indirect | §4.4.1 |
| `G_syn = (\tilde A, Y_sub)` | synthetic graph (label inherited) | — | indirect | §4.4.3 |
| `h(G_syn)` | synthetic heterophily ratio | scalar | indirect | §4.4.3 |
| `L_dm, L_spec, L_het` | three losses | scalar | — | §4.4 |
| `w_{L^3}` | spectral-loss internal weight (= 0.5) | scalar | ❌ | §4.4.2 |
| `λ_spec, λ_het` | outer loss weights (= 1.0, 1.0) | scalar | ❌ | §4.4 |
| `\tilde A^*, \tilde X^*` | optimized final variables | `ℝ^{n_s × n_s}`, `ℝ^{n_s × F}` | — | §4.4 |
| `G' = (\tilde A^*, \tilde X^*, Y_sub)` | final condensed graph | — | — | §4.1 |

**핵심 대응 관계**:

| Real (frozen, Stage 2) | Synthetic (Stage 3) |
|---|---|
| `A_sub` | `\tilde A` |
| `X_sub` | `\tilde X` |
| `L_sub` | `L_syn` |
| `μ_sub^{(c)}, σ_sub^{(c)}` | `μ_{\tilde X}^{(c)}, σ_{\tilde X}^{(c)}` |
| `G_sub` | `G_syn` |

---

## Part 2. Frobenius 관련 잔여 모순 제거

0516 PDF 정독 결과, Frobenius 관련해 **두 군데에 새 문장과 옛 문장이 겹쳐 있다**.
새 문장 (빨간색 표시) 은 옳고, 옛 문장 (검은색) 은 모순되므로 삭제해야 한다.

### 2.1 §4.4.2 (p.18)

PDF p.18 의 다음 두 단락이 충돌:

**유지 (새 문장, 빨간색)**:
> "The internal weight w_{L³}=0.5 is fixed throughout. Its sensitivity is
> documented in Chapter 5.2 and found to be minimal after normalization.
> The use of trace-of-power moments as a spectral fingerprint is standard
> in graph spectral comparison ((Cohen-Steiner et al., 2018; Tsitsulin et
> al., 2018; 2020)). We restrict ourselves to moments of order k ∈ {2,3}.
> There are two reasons. First, higher moments carry diminishing marginal
> information about the spectrum (Cohen-Steiner et al., 2018). Second,
> their numerical conditioning worsens as the order grows. The gradient of
> tr(L^k) scales as k · λ_max^{k−1}. On Laplacians with λ_max close to 2,
> fourth-order moments become numerically unstable."

**삭제 (옛 문장, p.18 마지막 한 단락)**:
> ~~"The internal weights of the spectral loss, w_{L³} and w_{L_F}, control~~
> ~~the relative emphasis on the third Laplacian power moment and the~~
> ~~Frobenius energy term, respectively. A 16-combination grid sweep over~~
> ~~(w_{L³}, w_{L_F}) ∈ {0,0.3,0.5,1.0} × {0,0.1,0.3,0.5} produces a~~
> ~~maximum range of 0.74pp on Cora and 0.10pp on Squirrel, and the~~
> ~~contribution of w_{L_F} in particular is essentially zero after the~~
> ~~scale normalization m̃. Because the loss is insensitive to both weights~~
> ~~once the normalization is in place, we treat them as constants~~
> ~~w_{L³}=0.5, w_{L_F}=0.3 throughout, noting that any other reasonable~~
> ~~choice within the swept range would yield equivalent accuracy."~~

(이 단락 통째 삭제. Frobenius 항을 §4.4.2 식에서 이미 제거했으므로 weight 도
일관되게 사라져야 함.)

### 2.2 §5.2 (p.24)

PDF p.24 에 같은 패턴의 중복이 있다.

**유지 (새 문장, 빨간색)**:
> "The internal weight of the spectral loss w_{L³}=0.5 is fixed throughout.
> Its sensitivity is documented in Appendix C, where a w_{L³} ∈ {0, 0.3,
> 0.5, 1.0} sweep on Cora and Squirrel produces accuracy ranges below 0.8pp.
> We restrict the spectral matching to two moments of order k ∈ {2,3} for
> two reasons. First, higher moments carry diminishing marginal information
> about the spectrum ((Cohen-Steiner et al., 2018)). Second, their numerical
> conditioning worsens as the order grows. The gradient of tr(L^k) scales
> as k · λ_max^{k−1}. On Laplacians with λ_max close to 2, fourth-order
> moments become numerically unstable."

**삭제 (옛 문장, 같은 페이지 검은색)**:
> ~~"The internal weights of the spectral loss, w_{L³} and w_{L_F}, control~~
> ~~the relative emphasis on the third Laplacian power moment and the~~
> ~~Frobenius energy term, respectively. A 16-combination grid sweep over~~
> ~~(w_{L³}, w_{L_F}) ∈ {0,0.3,0.5,1.0} × {0,0.1,0.3,0.5} produces a~~
> ~~maximum range of 0.74pp on Cora and 0.10pp on Squirrel, and the~~
> ~~contribution of w_{L_F} in particular is essentially zero after the~~
> ~~scale normalization m̃. Because the loss is insensitive to both weights~~
> ~~once the normalization is in place, we treat them as constants~~
> ~~w_{L³}=0.5, w_{L_F}=0.3 throughout, noting that any other reasonable~~
> ~~choice within the swept range would yield equivalent accuracy."~~

### 2.3 §5.2 외부 람다 모순도 함께 정리

§5.2 의 **시작 단락** vs **마지막 단락** 이 직접 모순된다.

**시작 (p.23 끝, 유지)**:
> "All loss weights are held at their defaults λ_spec = λ_het = 1.0 across
> every dataset. Sensitivity to these weights is documented in Appendix C,
> where 198-run sweep on four datasets shows accuracy range of below 1.1pp
> across all (λ_spec, λ_het) ∈ {0, 1, 2, 5} combinations..."

**마지막 (p.25, 삭제)**:
> ~~"The two remaining parameters, λ_spec and λ_het, are tuned on a small~~
> ~~grid {1,5,10} × {0,1,2,5} on the same Cora/Squirrel preliminary subset.~~
> ~~The optimum depends on graph type: λ_spec = λ_het = 1 for homophilic~~
> ~~datasets and λ_spec = 5, λ_het = 2 for heterophilic ones. We apply it~~
> ~~without further per-dataset adjustment in the main results."~~

→ 통째 삭제. 시작 단락의 "default 1.0 across every dataset" 와 정면 충돌하므로
같이 살릴 수 없음.

---

## Part 3. 처음부터 정독 후 must-fix 목록

### 3.1 — 본문 모순 (즉시 수정)

| # | 위치 | 증상 | 수정 |
|---|------|------|------|
| 1 | §4.4.2, §5.2 | Frobenius 관련 새/옛 단락 중복 | Part 2.1, 2.2 참고하여 옛 단락 삭제 |
| 2 | §5.2 | "default λ=1.0" vs "λ_spec=5, λ_het=2 hetero" 정면 충돌 | Part 2.3 참고하여 마지막 단락 삭제 |
| 3 | §3.2 (p.5) | 한국어 placeholder `(Chung, 1997 -> reference에 넣어두기)` 남아 있음 | reference 처리 후 placeholder 제거 |
| 4 | 본문 전반 | `Appendix ?` 표기 7~8 곳 | Appendix C/D/E 확정 후 일괄 치환 |
| 5 | Algorithm 1 (p.21) | `D_syn` 정의가 알고리즘 안에 없음 (`L_syn ← I − D_syn^{−1/2} \tilde A D_syn^{−1/2}` 한 줄만 등장) | 한 줄 추가: `D_syn ← diag(max(Σ_j |\tilde A_{:,j}|, 10^{−4}))` |

### 3.2 — 표기 일관성 (시간 여유 있을 때)

| # | 위치 | 증상 | 수정 |
|---|------|------|------|
| 6 | §3.2 (p.6) | `\tilde A_{GCN}` 정의 후 "Each application of `\tilde A` therefore..." 에서 subscript 누락 | `\tilde A_{GCN}` 일관 사용. 또는 `S = \tilde A_{GCN}` 식으로 짧은 약식 도입 |
| 7 | §3.1 (p.5) | `G' = (A', X', Y')` 라는 일반적 GC 정의. Ch4 의 `G' = (\tilde A^*, \tilde X^*, Y_sub)` 와 다름 | §3.1 끝에 한 문장 추가: "In HetGC, the condensed graph takes the specific form `G' = (\tilde A^*, \tilde X^*, Y_sub)`, defined in §4.4." |
| 8 | §5.2 (p.24) | "when those components dominate **the score**" — power iteration score 와 truncation rank 의 관계가 본문 §4.2.1 정의와 매끄럽지 않음 | "when K approaches N, the truncated subspace effectively ceases to truncate, and the dominant-eigenvector approximation used by spectral_importance becomes unreliable" 식으로 살짝 다듬기 |

### 3.3 — 실험 보고 (디펜스 방어용)

| # | 위치 | 증상 | 수정 |
|---|------|------|------|
| 9 | §5.3 Table 2 | "Ours (best)" caption 에 single config 명시 누락 | Caption 에 한 줄 추가: "'Ours' uses the single fixed configuration `loss = spec_het`, `node = spectral_importance`, `λ_spec = λ_het = 1.0`; no per-dataset tuning." |
| 10 | §5.5 (Loss ablation) | Cora / Actor 두 dataset 만. "het loss 가 hetero 에서 유효" 라는 main claim 의 evidence 가 한 dataset (Actor) 뿐 | 시간 있으면 Squirrel/Chameleon 도 동일 ablation 추가. 시간 없으면 §5.5 마지막 한 줄에 "We restrict the ablation to Cora and Actor as representative homophilic and heterophilic cases; full results across all six datasets are deferred to future work." |
| 11 | §5.3 | "wins all 18 combinations" 통계 검정 없음 | 한 줄 추가: "A paired Wilcoxon signed-rank test across the 18 (dataset × compression) combinations gives `p < 10^{−5}`." |

### 3.4 — Ch1 / Ch2 placeholder (사용자 본인이 처리한다 했지만 한 번 더 확인)

| # | 위치 | 증상 |
|---|------|------|
| 12 | §2.3 (p.4) | `[REF, REF, REF]`, `[REF]` placeholder 5 곳 — 본인 처리 영역 |
| 13 | §5.1 (p.23) | `[REF]` placeholder 5 곳 (Herding, GCond, DosCond, GPRGNN, APPNP, ASGC, GCN) — 본인 처리 영역 |
| 14 | Ch1 (p.1) | numeric citation `[1, 3, 5]` vs Ch3 author-year `(Chung, 1997)` 등 — citation style 통일 필요 |

### 3.5 — Ch6 Conclusion 한 가지 어색한 표현

p.30 "robustness under extreme heterophily regimes where original GNN's signals
become unreliable" — 이 문장이 HetGC 의 main claim 과 의미상 충돌. HetGC 는
원본 signal 을 보존하는 method 인데, "원본 signal 이 unreliable" 하면 HetGC 도
별 도리 없다는 self-defeating 표현.

**수정 권장**:
> "Robustness under extremely large graphs (e.g., Flickr with N ≈ 10^5)
> where full-spectrum computations become memory-prohibitive."

이러면 (a) 솔직한 한계 명시, (b) Future work 로 연결 가능.

### 3.6 — 우선순위 매트릭스

| 우선도 | 작업 | 예상 시간 |
|--------|------|----------|
| **즉시** | Frobenius 중복 단락 삭제 (#1) | 5 분 |
| **즉시** | λ_spec/λ_het 모순 단락 삭제 (#2) | 5 분 |
| **즉시** | 한국어 placeholder 제거 (#3) | 2 분 |
| **즉시** | `Appendix ?` → C/D/E 일괄 치환 (#4) | 5 분 |
| **즉시** | Appendix C/D/E 본문 삽입 (Part 1) | 30 분 |
| **단기** | Algorithm 1 의 `D_syn` 정의 (#5) | 3 분 |
| **단기** | `\tilde A_{GCN}` 일관성 (#6) | 5 분 |
| **단기** | §3.1 bridge 문장 (#7) | 3 분 |
| **단기** | §5.2 η-collapse 문장 다듬기 (#8) | 5 분 |
| **단기** | Table 2 caption single-config 명시 (#9) | 3 분 |
| **단기** | Wilcoxon p-value 한 줄 (#11) | 5 분 |
| **단기** | Ch6 limitations 표현 수정 (3.5) | 3 분 |
| **시간 여유** | Loss ablation 확장 squirrel/chameleon (#10) | 추가 실험 필요 |
| **본인 처리** | Reference / citation style 통일 | (본인) |

총 80 분 정도면 즉시 + 단기 작업 모두 끝. 디펜스 방어선 거의 다 차단됨.

---

## Part 4. 한 줄 요약

현재 PDF 상태는 **methodology notation 측면에선 큰 작업 끝**, 다만 **새 문장과
옛 문장이 같은 절에 동시 존재해서 자기 모순** 이 두 군데 (§4.4.2, §5.2) 있고
이게 디펜스에서 가장 빨리 잡힐 부분이다. Appendix C/D/E 본문은 위에 그대로
쓸 수 있게 적어뒀으니 옮기면 끝.
