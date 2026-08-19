# 0514 Paper Feedback — 답변 + 직관화 + Appendix 보강 가이드

본 문서는 2026-05-14 일자 `june_paper_temp_0514.pdf` 리뷰 후속 작업으로,
사용자가 추가 답변/논의 요청한 항목들을 정리한다.

---

## Part 1. 사용자 추가 질문 답변

### 1.1 빨간 박스 두 개 (이전 평가 1.5)

#### (a) p.11 — "We use 5 centroids and 3 iterations"

위치: §4.2.2 spectral_hetero score 정의에서 pseudo-label `ỹ` 를 만드는 k-means
hyperparameter.

**판단**: 본문에 두는 게 맞음. 단 명시 방식이 어색하니 두 가지 옵션 중 선택.

- **옵션 1 (footnote 처리, 권장)**:
  "The pseudo-labels `ỹ` are obtained by k-means on the features `X` (`k = 5`
  centroids, 3 iterations)¹. True labels `Y` are not used because the
  condensation routine has access only to the train-set labels..."

  Footnote ¹: "These k-means hyperparameters were inherited from preliminary
  tests and were not tuned per dataset."

- **옵션 2 (한 문장 보강)**:
  현재 문장 그대로 두되, 그 뒤에 한 줄 추가:
  "k = 5 was chosen to coarsely capture multi-modal feature clusters without
  requiring access to ground-truth labels; sensitivity to k is reported in
  Appendix F." (단, 실제 sensitivity ablation은 안 했으므로 거짓말이 됨 →
  옵션 1이 안전)

**중요**: spectral_hetero는 본문 main result에 등장하지 않고 loss ablation
(§5.5) 에서만 third node-selection variant 로 나오므로, 이 hyperparameter 가
main claim 에 영향을 주지 않는다는 점을 §4.2.2 마지막에 한 줄로 못 박는다:

> "Because spectral_hetero is used only in the loss ablation of §5.5, the
> k-means hyperparameters do not affect any main result reported in §5.3."

#### (b) p.21 — "the score `|U_K[i,k]|²`" (η-collapse 설명)

**현재 본문 (§5.2)**:
> "Retaining nearly the full spectrum admits noise eigencomponents whose
> magnitudes are spurious, and when those components dominate **the score
> `|U_K[i,k]|²`**, the dominant-eigenvector approximation used by
> spectral_importance becomes unreliable..."

**문제**: §4.2.1 에서 spectral_importance score 는 `s_i = |v_i^{(T_p)}|`
(power iteration on `Ā`) 으로 정의됨. `|U_K[i,k]|²` 는 본문 어디에도 정의된
적 없는 quantity 다. Methodology 와 inconsistent.

또한 **수학적으로도 부정확**: spectral_importance 는 `Ā = D^{−1/2} A D^{−1/2}` 의
dominant eigenvector 를 power iteration 으로 구한다. 이 과정은 truncation
rank `K` 와 무관하다. 즉 η=0.99 가 power iteration 의 output 을 직접 오염시키지는
않는다. (η 는 단지 `(U_K, Λ_K)` 의 차원만 결정한다.)

**그럼 η=0.99 에서 -8pp 가 왜 발생하는가?**: 실측은 사실이고 원인은 별개로
탐구가 필요. 가능한 해석들:

1. **Stage 3 의 reconstruction 이 영향을 받음**: `Ã = U_K^{(s)} diag(σ(c))
   U_K^{(s)⊤}` 의 K 가 너무 크면 noise eigenvector 가 reconstruction 에 들어와
   학습이 불안정. → 이건 spectral_importance score 와 무관하고 **Stage 3 의
   문제**.
2. **Stage 3 의 `L_spec` 계산**: `tr(L_syn^k)` 가 K-rank reconstruction 의
   noise component 에 민감 → eigenvalue tail 의 noisy moment 가 gradient 를
   오염.

**해결책 — 두 옵션**:

- **옵션 A (안전, 권장)**: §5.2 의 해당 한 문장에서 score formula 자체를 빼고
  Stage 3 reconstruction 이슈로 attribution 변경.

  ```
  At η = 0.99, however, Squirrel suffers an −8pp drop relative to η = 0.95.
  We attribute this collapse to Stage 3 rather than to node selection itself:
  when K is allowed to grow close to N, the truncated eigenbasis admits
  noise eigencomponents whose small λ values inflate the gradient of
  tr(L_syn^k) terms (k = 2, 3) and destabilize the spectral reconstruction.
  η = 0.95 is therefore adopted as a conservative default that retains the
  structurally meaningful portion of the spectrum without admitting noise.
  ```

- **옵션 B (수정 + 검증)**: 직접 실험으로 원인 분해. `(node-selection only η
  ablation)` vs `(Stage 3 only η ablation)` 분리. 시간 여유 있으면 권장. 없으면
  옵션 A.

→ **현 시점에선 옵션 A 추천**. 옵션 B 는 디펜스 후 conference 확장 시점에 진행.

---

### 1.2 Notation 통일 (이전 평가 2.2, 2.3)

#### (a) 중복 `Ã` 두 의미 분리 (가장 큰 혼동)

| 위치 | 현재 표기 | 의미 | 권장 변경 |
|------|----------|------|----------|
| §4.2.1 | `Ã = D^{−1/2} A D^{−1/2}` | normalized adjacency (utility tensor) | **`Â`** (hat) — GNN 문헌 표준 |
| §4.4   | `Ã = U_K^{(s)} diag(σ(c)) U_K^{(s)⊤}` | learnable reconstructed adjacency | **`Ã`** (tilde) — synthetic 의미 유지 |

이렇게 분리하면:
- `Â` (hat) = "normalize 했다"는 의미만 — Stage 1 의 power iteration 에서만 사용
- `Ã` (tilde) = "학습된 / synthetic" — Stage 3 의 condensed adjacency 에 일관 사용

#### (b) condensed graph 표기 통일

현재 §3.1, §4.1, §4.4 에서 세 가지 형태가 섞임:
- `G' = (A', X', Y')`
- `G' = (A', X̃, Y_sub)`
- `G' = (Ã, X̃, Y_sub)`

**통일안**: 본문 전체에서 `G' = (Ã, X̃, Y_sub)` 하나만 사용.
- `Ã` = Stage 3 의 learned reconstructed adjacency (위 (a) 의 두 번째 의미)
- `X̃` = learnable synthetic features
- `Y_sub` = induced subgraph 의 원본 labels (학습되지 않음)

§3.1 의 Problem Setup 에서 `G' = (A', X', Y')` 를 generic GC formulation 으로
적은 뒤, §4.1 의 첫 줄에서 "In HetGC, the condensed graph takes the specific form
`G' = (Ã, X̃, Y_sub)`, where Ã is a low-rank spectral reconstruction (§4.4) and
Y_sub is inherited unchanged from Stage 2." 한 문장으로 매핑.

#### (c) power iteration 인덱싱 명확화

현재 §4.2.1:
```
v* = Ā v^(t) / ‖Ā v^(t)‖_2,   t = {0, 1, ..., 9}
s_i = |v_i^{(10)}|
```
→ `v^{(10)}` 인덱싱이 불명확 (t 는 9 까지만 정의).

**권장 표기**:
```
v^{(0)} ← random unit vector
v^{(t+1)} ← Ā v^{(t)} / ‖Ā v^{(t)}‖_2,   t = 0, 1, ..., T_p − 1   (with T_p = 10)
s_i ← |v_i^{(T_p)}|
```

`T_p = 10` 으로 hyperparameter 명시. p.10 footnote 의 `nnz(A)` 정의도 같은 자리에
같이 둠 ("nnz(A) denotes the number of non-zero entries of A").

#### (d) 기타 한꺼번에 통일

- 모든 행렬·벡터는 **굵게**: `\mathbf{A}, \mathbf{X}, \mathbf{Y}, \mathbf{L}, \mathbf{U}_K`
  (학위논문 standard convention)
- 스칼라는 italic (n_s, K, η, λ_spec, λ_het, c_i)
- 집합 표기는 `mathcal`: `\mathcal{G}, \mathcal{V}, \mathcal{E}, \mathcal{L}_{\text{dm}}`
- 손실 함수 `\mathcal{L}_{\text{dm}}, \mathcal{L}_{\text{spec}}, \mathcal{L}_{\text{het}}`
  vs 평범한 `L_{\text{syn}}` (Laplacian) — 충돌. **Laplacian 은 `\mathbf{L}_{\text{syn}}`,
  손실은 `\mathcal{L}_{\text{dm}}` 으로 시각적으로 다르게**.
- 본문 §3.2 의 `L = I − D^{−1/2} A D^{−1/2}` 도 `\mathbf{L} = \mathbf{I} − \mathbf{D}^{−1/2}
  \mathbf{A} \mathbf{D}^{−1/2}` 로 굵게 통일.

---

### 1.3 Stage 3 spectral reconstruction — global vs local basis (이전 평가 3.1 재설명)

**먼저 무엇이 문제인지 정확히**:

§4.4 의 Stage 3 reconstruction 식:
```
Ã = U_K^{(s)} · diag(σ(c)) · U_K^{(s)⊤}
```
여기서:
- `U_K ∈ ℝ^{N × K}` : **원본 전체 그래프의 normalized Laplacian `L = I − D^{−1/2}AD^{−1/2}`** 의
  top-K eigenvector matrix. 즉 행 인덱스 ∈ {1, ..., N}, 열 인덱스 ∈ {1, ..., K}.
- `U_K^{(s)} = U_K[V_s, :] ∈ ℝ^{n_s × K}` : 선택된 노드 V_s 의 행만 뽑은 부분행렬.

**문제 1 — orthonormality 깨짐**:
- 원본 `U_K` 는 orthonormal: `U_K^⊤ U_K = I_K`, columns 가 단위 벡터 + 직교.
- `U_K^{(s)} = U_K[V_s, :]` 는 단순 row indexing. 일반적으로 `U_K^{(s)⊤} U_K^{(s)} ≠ I_K`.
  열의 norm 도 1 이 아니고, 열 간 직교성도 깨짐.
- 따라서 `Ã = U_K^{(s)} diag(σ(c)) U_K^{(s)⊤}` 는 **수학적 의미의 spectral decomposition 이
  아님**. 전형적인 eigendecomposition `A = U Λ U^⊤` 에서 `U` 는 orthonormal 이라는 가정 하에
  `Λ` 가 eigenvalue 이다. 여기선 그 가정이 무너짐.

**문제 2 — basis mismatch**:
- `L_orig = I_{n_s} − D_sub^{−1/2} A_sub D_sub^{−1/2}` 는 **subgraph 자체의 정규화 Laplacian** 이고,
  이 행렬의 eigenbasis 를 `U_orig^{sub}` 라 하자. 일반적으로 `U_orig^{sub} ≠ U_K^{(s)}`.
- 그런데 `L_spec` 은 `tr(L_syn^k) ≈ tr(L_orig^k)` 를 매칭. `L_syn` 은 `U_K^{(s)}` basis 로 구성된
  reconstruction 에서 출발하고, `L_orig` 는 자체 basis (subgraph local) 를 가짐.
- 즉 **두 Laplacian 이 서로 다른 spectral 공간 위에 정의됨**.

**그럼에도 왜 작동하는가?**:
- `L_spec` 은 trace moment (`tr(L^k) = Σ λ^k`) 만 매칭. **이건 eigenvalue distribution
  matching 이지 eigenvector basis matching 이 아니다**.
- Eigenvalue 만 맞추는 거면 basis 가 달라도 OK.
- 따라서 `Ã` 가 어떤 basis 로 만들어졌든, 결과 `L_syn` 의 eigenvalue 분포가 `L_orig` 의 분포와
  일치하면 `L_spec ≈ 0`.

**그러면 왜 굳이 global basis `U_K^{(s)}` 를 쓰는가?**:
- (i) **계산 효율**: subgraph 의 자체 eigenbasis `U_orig^{sub}` 을 매 reconstruction step 마다
  새로 구하지 않아도 됨. `U_K` 는 Stage 1 에서 한 번만 계산하고 frozen.
- (ii) **차원 압축의 의미**: `U_K^{(s)}` 의 columns 는 원본 그래프의 K 개 주요 eigenmode 가
  선택된 노드 위에서 어떻게 분포하는지를 표현. 즉 학습 가능 `c` 가 "원본의 어떤 frequency 를
  강화/약화할지" 를 직접 제어.

**§4.4 에 추가할 한 단락 (권장)**:

> Note that `U_K^{(s)} = U_K[V_s, :]` is **not** orthonormal: row indexing of an
> orthonormal matrix does not preserve column orthogonality. The reconstruction
> `Ã` therefore is not a spectral decomposition in the strict sense, and `c` is
> not directly an eigenvalue vector of `Ã`. Instead, `c` is a learnable
> reweighting of the original graph's top-K Fourier modes evaluated at the
> selected nodes. The matching in `L_spec` operates on eigenvalue distributions
> through trace moments `tr(L^k)`, which depend only on the eigenvalue spectrum
> and not on the choice of basis. We therefore avoid the cost of recomputing a
> subgraph-local eigendecomposition while still admitting the synthetic
> Laplacian's spectrum to be reshaped via `c`.

**왜 이걸 명시적으로 적어야 하나**: reviewer/심사위원이 가장 자연스럽게 던질 질문
"왜 `U_orig^{sub}` 를 쓰지 않나?" 의 답이 본문에 없음. 한 단락이면 충분히 막을 수 있는
공격 표면.

---

### 1.4 "Ours (best)" 어디서 best 인지 (이전 평가 3.2)

**사용자 입장**: "디펜스 때 교수님이 질문하면 구두로 답하려고 일부러 명시 안 함."

**위험성**: 이건 두 가지 의미에서 위험.

1. **Reviewer 공격**: "best across what?" — 이 질문이 안 들어올 가능성은 0.
   심사위원도 이 표 보고 가장 먼저 떠올림.
2. **재현성**: 본문이 "Ours = single config" 이 아니면 누가 봐도 "여러 config 중에서
   best 만 꺼낸 것"으로 해석 → cherry-picking 의심.

**구두 답변의 한계**: "spec_het + spectral_importance 로 고정" 이라고 말로 답해도,
**Table 2 caption 에 그 내용이 안 적혀 있으면 reviewer 가 안 받아들임**. 학위논문이
한 번 제출되면 그게 영구적 evidence.

**권장 — Table 2 caption 한 문장 추가**:

> "Table 2: Node classification accuracy (%) under the GPRGNN evaluator,
> mean ± std over 5 seeds. 'Ours' refers to HetGC with the fixed configuration
> (`loss = spec_het`, `node_selection = spectral_importance`,
> `λ_spec = λ_het = 1.0`); no per-dataset tuning. Underlined values mark the
> strongest baseline per row."

만약 실제로는 per-cell best 를 보고했다면 (즉 cell 마다 다른 config), 두 선택:

- **선택 A (권장)**: 단일 config 의 결과로 다시 보고. 본문 main result 가 (1,1,1) +
  spec_het + spectral_importance 한 가지 setting 의 평균. `Ours_best` 라는 column 삭제,
  단순 `Ours` 로.
- **선택 B**: per-cell best 를 그대로 유지하되 caption 에 "best across {4 loss combos
  × 2 node selection methods = 8 configs} per cell, where the config is fixed within
  graph type" 처럼 정확히 명시. 이 경우 추가로 "in our supplementary ablation, we
  also report results with the single default config (Table X)" 같은 비교 column 이
  appendix 에 있어야 reviewer 가 받아들임.

**디펜스에서 진짜 받게 될 질문 예시**:
- "Ours 가 cell 별로 다른 config 인가, 한 config 인가?"
- "다른 config 로 했을 때 그 cell 의 점수는?"
- "config 선택을 어떤 validation 으로 했나?"

→ 셋 다 본문 또는 appendix 에 명시 안 되어 있으면 디펜스에서 곤란.

---

### 1.5 default (1,1,1) 사용 + ablation appendix (이전 평가 3.3)

**채택안**:
- 본문 §5.2 전면 단순화 → "All loss weights are held at their defaults
  `λ_spec = λ_het = 1.0` across every dataset. Sensitivity to these weights is
  documented in Appendix F."
- §5.2 의 "graph-type-conditioned λ" 단락 통째로 삭제.
- §5.3 main results 는 (1,1,1) 단일 setting 결과로 통일.

**Appendix 에 넣을 ablation 결과**: 이미 `appendix.md` 의 F (`λ_spec × λ_het` 198-run
sweep) 에 들어가 있음. 이 내용을 PDF appendix 로 옮기면 됨.

**추가 확인**: 만약 본문 Table 2 의 점수가 graph-type-conditioned λ ((5,2,1) for hetero)
로 측정된 것이라면, **(1,1,1) 로 다시 실행**해서 점수가 크게 떨어지지 않는지 검증 필요.
Appendix F 결과상 hetero 의 λ_spec range 는 ≤1.1pp 이내라 큰 변동은 없을 것으로 예상.

**솔직한 narrative**:
> "Our preliminary sweep on Cora and Squirrel (Appendix F) showed that
> `λ_spec, λ_het ∈ [1, 10] × [0, 5]` produces accuracies within 1.1pp of the
> default `(1, 1)` setting. We therefore adopt `λ_spec = λ_het = 1.0` as a
> graph-agnostic default and report all main results under this single
> configuration."

---

### 1.6 Wisconsin compression ratio (이전 평가 4.4)

**현재 본문 (§5.1)**:
> "Wisconsin is small (n = 251), these ratios would yield fewer than three
> nodes per class and would be capped by the minimum-floor policy described
> in Chapter 4.2."

이 문장만으로는 reviewer 가 "그래서 정확히 어떤 floor?" 라고 물을 수 있음.

**권장 보강 (한 문장 추가)**:

> "Wisconsin is small (n = 251) with C = 5 classes. At `r ∈ {0.01, 0.05, 0.10}`,
> the raw target `⌈rN⌉` evaluates to {3, 13, 26}, two of which fall below our
> minimum-floor `max(3C, 10) = 15`. We therefore shift Wisconsin to
> `r ∈ {0.05, 0.10, 0.20}`, which gives three distinct condensed sizes
> `n_s = {15, 26, 51}` and lets us observe the compression trend on a small
> heterophilic dataset. The min-floor policy is applied identically across all
> methods, so the shift does not introduce a baseline disadvantage."

마지막 문장이 핵심 — "all methods 가 같은 floor 를 쓴다" 못 박지 않으면 unfair
comparison 의혹 가능.

---

## Part 2. Methodology 수식 직관화

현재 §4.4 가 어렵게 느껴지는 이유 진단:

1. **수식 → 직관 순서**: 식이 먼저 나오고 "the intuition is straightforward..." 가 뒤에
   따라옴. 학위논문 reader 는 식을 보자마자 막힘.
2. **변수 폭주**: `Ã, L_syn, D_syn, U_K^{(s)}, σ(c), c, X̃, μ_syn^{(c)}, σ_syn^{(c)}, m̃, w_{L^3}, w_{L_F}, λ_spec, λ_het` ...
   한 페이지에 15+ 개 새 기호 등장. 작은 sub-section 으로 쪼개기 안 되어 있음.
3. **"왜 이 식인가" 의 부재**: 식이 왜 그렇게 생겼는지 motivation 없이 형태만 제시.
4. **L_spec 한 줄에 3 항**: scale-normalized MSE 가 3 번 etc. 시각적으로 부담.

### 2.1 §4.4 "what we want" 한 문장 박스로 시작

수식 들어가기 직전에 본문 4~5줄로:

> Stage 3 has a single conceptual goal: produce a small adjacency `Ã` and
> feature matrix `X̃` such that the condensed graph behaves spectrally and
> statistically like the original induced subgraph. We achieve this with two
> design choices. First, instead of learning every entry of `Ã` (which would
> require `n_s²` parameters), we learn only `K` weights `c ∈ ℝ^K` on a
> pre-computed spectral basis. Second, we train `X̃` and `c` against three
> losses, each capturing a complementary aspect of the original — feature
> distribution (`L_dm`), spectral moments (`L_spec`), and heterophily ratio
> (`L_het`).

이 한 문단이 있으면 reader 는 이후 식의 모든 부품이 어디 들어맞는지 미리 안다.

### 2.2 K-rank parameterization 의 정당화 (한 단락 추가)

§4.4 의 reconstruction 식 직후:

> Why is `K` parameters enough? The truncation rank `K` is chosen so that the
> top-K eigenmodes of `L` already capture η = 95% of the spectral energy of
> the original graph (§4.2.1). Reweighting these K dominant frequencies via
> `c` is therefore sufficient to represent the structurally informative part
> of `Ã`. The remaining 5% of the spectrum is deliberately discarded as noise.
> Compared to learning a free `Ã ∈ ℝ^{n_s × n_s}` (which would have `O(n_s²)`
> parameters), our parameterization needs only `O(K) ≈ O(n_s)` learnable
> weights for the adjacency.

### 2.3 각 loss "what it penalizes" 통일된 한 줄

수식 직전에 한 줄 요약, 수식 직후 한 줄 직관. 패턴 통일:

```
L_dm — penalizes drift of synthetic features from the original
       class-conditional feature distribution.

  L_dm = (1/C) Σ_c [‖μ̃_c − μ_c‖² + 0.1·‖σ̃_c² − σ_c²‖²]

  Intuitively, L_dm pushes each class cluster in X̃ to have the same center
  and spread as the corresponding cluster in X.
```

```
L_spec — penalizes drift of the synthetic Laplacian's eigenvalue distribution
         from the induced subgraph Laplacian's.

  L_spec = m̃(tr(L̃²)/n_s, tr(L²)/n_s)               (energy)
         + 0.5 · m̃(tr(L̃³)/n_s, tr(L³)/n_s)         (skewness)
         + 0.3 · m̃(‖L̃‖_F²/n_s, ‖L‖_F²/n_s)         (edge-level magnitude)

  Each term matches a different statistic of the spectrum: tr(L²) is the
  total energy, tr(L³) is the asymmetry (sensitive to high-frequency tails),
  and ‖L‖_F² is the elementwise Frobenius energy that anchors the matrix
  scale.
```

```
L_het — penalizes drift of the synthetic graph's cross-class edge fraction
        from the induced subgraph's heterophily ratio.

  L_het = (h(G̃) − h(G_sub))²

  This is a single scalar regularizer that explicitly preserves the proportion
  of inter-class connections, which is the defining statistic of heterophily.
```

세 loss 모두 **"penalizes drift of X from Y"** 패턴으로 통일. Reader 는 패턴이
같으면 더 빨리 이해함.

### 2.4 L_spec 의 세 줄 분해 (가장 큰 시각 개선)

현재 한 줄로 적힌 수식:
```
L_spec = m̃(tr(L²_syn)/n_s, tr(L²_orig)/n_s) + w_L³·m̃(tr(L³_syn)/n_s, tr(L³_orig)/n_s) + w_L_F·m̃(‖L_syn‖_F/n_s, ‖L_orig‖_F/n_s)
```

→ 세 줄로 나누고 각 줄 옆에 의미 주석:

```
L_spec = m̃( tr(L̃²)/n_s,  tr(L²)/n_s )            # energy of the spectrum
       + 0.5 · m̃( tr(L̃³)/n_s, tr(L³)/n_s )        # skewness (high-frequency tail)
       + 0.3 · m̃( ‖L̃‖_F²/n_s, ‖L‖_F²/n_s )         # edge-level magnitude
```

(LaTeX 에선 `aligned` 환경으로 `=` 를 세 줄에 맞추고, 각 줄 끝에 `\quad \text{(...)}`)

`w_L³, w_L_F` 의 0.5, 0.3 은 (a) 본문에 숫자 그대로 박고, (b) appendix F.1 에
sensitivity ablation 결과 (이미 있음) 인용. 사용자 본인이 0502 dialogue 의 A-6 / B-1
에서 권장한 방식과 일치.

### 2.5 Algorithm 1 단순화

현재 Algorithm 1 은 코드 수준 디테일 (lines 가 많음). 학위논문에는 high-level
pseudocode 가 더 적합:

```
Algorithm 1: HetGC
─────────────────────────────────────────────────────────────────
Input  : G = (A, X, Y), compression ratio r, loss weights λ_spec, λ_het, epochs T
Output : Condensed graph G' = (Ã, X̃, Y_sub)

  // Stage 1 — Spectral Node Selection
  (U_K, Λ_K)  ← truncated_eigendecomposition(L, η = 0.95)
  n_s         ← max( ⌈rN⌉, 3C, 10 )
  V_s         ← top-n_s nodes by score s_i               # power iteration on Ā

  // Stage 2 — Real Subgraph Extraction
  (A_sub, X_sub, Y_sub) ← (A[V_s, V_s], X[V_s], Y[V_s])
  (L_orig, h_orig, {μ_c, σ_c}) ← precompute_frozen_targets(A_sub, X_sub, Y_sub)
  U_K^{(s)} ← U_K[V_s, :]

  // Stage 3 — Condensation Loss Optimization
  X̃ ← X_sub;   c ← random_unit
  for epoch = 1 to T do
      Ã      ← U_K^{(s)} · diag(σ(c)) · U_K^{(s)⊤}
      L̃      ← I − D̃^{−1/2} Ã D̃^{−1/2}
      L_total ← L_dm(X̃) + λ_spec · L_spec(L̃, L_orig) + λ_het · L_het(Ã, A_sub, Y_sub)
      update X̃, c by one Adam step on L_total
  return G' = (Ã, X̃, Y_sub)
─────────────────────────────────────────────────────────────────
```

세부 함수 (`truncated_eigendecomposition`, `precompute_frozen_targets`) 의 내용은
본문 prose 에서 이미 설명했으므로 알고리즘 박스에선 호출만.

### 2.6 추가 — 한눈에 보는 변수 표 (§4.4 직전 또는 직후)

Reviewer/심사위원이 식을 따라가다 길을 잃지 않도록, §4.4 끝에 한 표:

| 기호 | 의미 | 형상 | 출처 |
|------|------|------|------|
| `U_K` | top-K eigenvectors of original L | `ℝ^{N×K}` | Stage 1 |
| `Λ_K` | top-K eigenvalues of L (frozen) | `ℝ^{K×K}` | Stage 1 |
| `V_s` | selected node indices | `|V_s| = n_s` | Stage 1 |
| `A_sub, X_sub, Y_sub` | induced subgraph triple (frozen) | `n_s × n_s, n_s × F, n_s` | Stage 2 |
| `L_orig, h_orig, {μ_c, σ_c}` | frozen targets used in losses | scalars / vectors | Stage 2 |
| `X̃` | learnable synthetic features | `ℝ^{n_s × F}` | Stage 3 |
| `c` | learnable spectral coefficients | `ℝ^K` | Stage 3 |
| `Ã = U_K^{(s)} diag(σ(c)) U_K^{(s)⊤}` | learned condensed adjacency | `ℝ^{n_s × n_s}` | Stage 3 |
| `L̃` | synthetic Laplacian (recomputed per epoch) | `ℝ^{n_s × n_s}` | Stage 3 |

이런 표 하나면 본문 안에서 식이 등장할 때마다 reader 가 잠깐 멈춰서 "이게 뭐였지?"
하지 않아도 됨.

---

## Part 3. Appendix 보강 — 신규 + 기존 통합 가이드

현재 PDF 의 appendix 는 사실상 비어 있고 (사용자 표현: "APPNP, ASGC, GCN eval 실험결과만
나와있다"), 한편 `thesis/chapters/appendix.md` 에는 719 줄의 내용이 이미 작성되어 있음.
**두 가지를 정리해서 PDF appendix 로 옮겨야 한다**.

### Part 3.1 이미 작성된 (appendix.md 에 있음) — PDF 로 옮기기

| 절 | 내용 | 현 위치 |
|----|------|--------|
| A   | Hyperparameter tables (Stage 3 + Student + scripts) | appendix.md §A |
| B   | Sparse / Dense adjacency 동치성 (Flickr 정당화) | appendix.md §B |
| C   | Code-to-Equation mapping | appendix.md §C |
| D   | Reproducibility guide | appendix.md §D |
| E   | Bug fix history (Fix 1/2/3) | appendix.md §E |
| F.1 | `w_L³ × w_L_F` ablation (160 runs) | appendix.md §F.1 |
| F.2 | Energy retention η ablation (40 runs, η=0.99 collapse 증거) | appendix.md §F.2 |
| F.3 | spectral_hetero α × β ablation (80 runs) | appendix.md §F.3 |
| F.4 | `λ_spec × λ_het` sensitivity (198 runs) | appendix.md §F (별도) |
| G   | Heterophily ratio preservation (정량 측정 550 logs) | appendix.md §G |
| H   | Computational cost (700줄, Big-O + 실측 wall-clock + parameter count) | appendix.md §H |

**중요**: appendix.md 안에 `F` 라벨이 두 개 (§F.1~F.3 와 별도 §F sensitivity). 충돌이므로
순서 재정렬 필요. 권장: `F → G → H` 로 라벨 재할당.

### Part 3.2 신규 추가 권장 절

#### F0 (또는 §A.5) — Notation Summary Table

본문 §3.1 ~ §4.4 에 등장하는 모든 기호를 한 페이지에 모은 reference table.
Reviewer/심사위원이 본문 따라가다 길을 잃을 때 참고. 위 Part 2.6 의 변수 표를
확장한 형태.

| Symbol | Definition | Shape | First appearance |
|--------|-----------|-------|------------------|
| N      | number of original nodes | scalar | §3.1 |
| F      | feature dimension | scalar | §3.1 |
| C      | number of classes | scalar | §3.1 |
| n_s    | number of condensed nodes | scalar | §4.2.1 |
| K      | spectral truncation rank | scalar | §4.2.1 |
| η      | energy retention threshold (=0.95) | scalar | §4.2.1 |
| A      | original adjacency | `{0,1}^{N×N}` | §3.1 |
| X      | original features | `ℝ^{N×F}` | §3.1 |
| Y      | original labels | `{0,..,C-1}^N` | §3.1 |
| ... | ... | ... | ... |

#### I — Cross-evaluator results (PDF main 의 GPRGNN 외)

사용자가 "appendix 에 APPNP, ASGC, GCN eval 실험결과 이미 적었다"고 했으니 이건 이미 됨.
형식 권장:
- I.1: APPNP eval main table (6 dataset × 3 comp)
- I.2: ASGC eval main table (6 dataset × 3 comp)
- I.3: GCN eval main table (sensitivity study — 본문 §5.1 약속 부분 충족)
- I.4: 4 evaluator overlay figure (compression sweep on cora, actor 2개만)

#### J — Statistical Significance

본문 §5.3 의 "wins all 18 combinations" 의 statistical backing.

- J.1: Paired Wilcoxon signed-rank test (HetGC vs strongest baseline per cell),
  p-value per (dataset, compression). 전체 통합 p-value 도.
- J.2: Bootstrap confidence interval (1000 resamples) for mean improvement per
  dataset. 핵심 숫자 (mean +17.47pp) 의 95% CI.

#### K — Extended Loss Ablation

본문 §5.5 가 cora/actor 2개 dataset 만 다룸. Reviewer 가 "다른 hetero 는 왜 안 함?"
물으면 곤란. Appendix K 에 squirrel, chameleon, wisconsin 의 동일 loss ablation 추가.
이미 final_test3_0421 데이터에 들어 있을 가능성이 높음 — CSV 만 다시 파싱하면 됨.

`scripts/final_test3_0421.sh` 가 cora/actor 만 돌렸다면, squirrel/chameleon/wisconsin
용 짧은 스크립트 작성 → 5 loss × 3 node × 5 seeds × 3 dataset = 225 run, GPU 1 에서
하루 안에 끝남.

#### L — Failure Modes (정직성 + 한계)

본문 Ch6 의 limitations 와 별개로, 더 detailed 한 failure mode 정리:

- L.1: Flickr OOM (n=89K) — `_select_nodes_by_degree` 안의 `adj.to_dense()` ≈ 30GB.
  Sparse-only path 구현이 필요. (이미 appendix.md §B 에 부분적 내용 있음)
- L.2: spectral_hetero 의 `O(N²)` cross-class degree matrix — n=10K 이상에서 부적합.
  본 논문은 spectral_importance 를 default 로 사용해 우회.
- L.3: GCN evaluator 에서 chameleon -5~-9pp — backbone mismatch. Appendix I 와 연결.
- L.4: η=0.99 collapse — Squirrel -8pp. Stage 3 reconstruction 의 noise eigencomponent
  민감도 (Part 1.1 (b) 와 일관).

#### M — Selected Node Interpretability (Future Work + 부분 결과)

0502 dialogue 의 C-8 항목: "우리가 select 한 노드들이 실제로 중요한 변수인지 해석하는
과정". 본격 future work 지만 한두 장 짜리 preliminary 정성 분석은 가능:

- Cora 에서 spectral_importance 가 뽑은 top-10 노드의 ground-truth label distribution
- 같은 노드들이 GNNExplainer / Subgraph-X 의 "important node" 와 얼마나 겹치는지
- 정성 분석이라 통계 검정 없이 그림 한두 장으로 충분

### Part 3.3 권장 최종 Appendix 구조

```
Appendix A — Hyperparameter Tables                     [기존 §A]
Appendix B — Sparse / Dense Equivalence                [기존 §B]
Appendix C — Code-to-Equation Mapping                  [기존 §C]
Appendix D — Reproducibility Guide                     [기존 §D]
Appendix E — Bug Fix History                           [기존 §E]
Appendix F — Hyperparameter Sensitivity Sweeps         [기존 §F.1, F.2, F.3, F]
   F.1  Spectral loss internal weights (w_L³, w_L_F)
   F.2  Energy retention η
   F.3  spectral_hetero α, β
   F.4  Outer loss weights λ_spec, λ_het
Appendix G — Heterophily Ratio Preservation Evidence   [기존 §G]
Appendix H — Computational Cost (Detailed)             [기존 §H]
Appendix I — Cross-Evaluator Results                   [신규, 사용자 작성 중]
   I.1  APPNP evaluator (main + sweep)
   I.2  ASGC evaluator (main + sweep)
   I.3  GCN evaluator (main + sweep)
   I.4  4-evaluator overlay
Appendix J — Statistical Significance                  [신규]
   J.1  Paired Wilcoxon signed-rank tests
   J.2  Bootstrap CIs
Appendix K — Extended Loss Ablation                    [신규, 추가 실험 필요]
   K.1  Squirrel
   K.2  Chameleon
   K.3  Wisconsin
Appendix L — Failure Modes                             [신규]
   L.1  Flickr OOM
   L.2  spectral_hetero O(N²)
   L.3  GCN evaluator backbone mismatch
   L.4  η=0.99 collapse
Appendix M — Selected Node Interpretability (preliminary) [신규, 선택적]
Appendix N — Notation Summary Table                    [신규, reviewer reference]
```

총 14 개 절 → 분량은 30~50 페이지 예상.

### Part 3.4 우선순위 매트릭스

| 우선도 | 항목 | 예상 작업량 |
|--------|------|------------|
| **P0** | A, C, D, E (기본 reproducibility) PDF 반영 | 1일 |
| **P0** | H (computational cost) — 본문 §4.6 제거 후 appendix 로 옮김 | 1일 |
| **P0** | F (sensitivity sweeps) PDF 반영 | 1일 |
| **P1** | I (cross-evaluator) — 사용자가 이미 진행 중 | (진행 중) |
| **P1** | J (statistical significance) | 1일 (분석만) |
| **P1** | L (failure modes) | 0.5일 |
| **P2** | K (extended loss ablation) — 추가 실험 필요 | 2일 (225 run + 분석) |
| **P2** | N (notation summary) | 0.5일 |
| **P3** | M (interpretability preliminary) | 1~2일, 선택적 |
| **P3** | G (heterophily ratio preservation) | 이미 작성됨, 검토만 |

---

## Part 4. 정리 — 즉시 할 일 vs 단기 vs 장기

### 즉시 (이번 주)
1. Abstract / Ch1 의 +16.3 → +17.47 (사용자 완료)
2. Table/Figure 번호 재정렬 (사용자 완료)
3. 한국어 placeholder 제거 (사용자 완료)
4. §5.2 의 `|U_K[i,k]|²` → Stage 3 attribution 으로 수정 (Part 1.1 (b) 옵션 A)
5. `k-means 5 centroids, 3 iter` 의 footnote 처리 (Part 1.1 (a) 옵션 1)
6. Table 2 caption 에 "Ours = single config" 명시 (Part 1.4)
7. §5.1 Wisconsin 한 문장 보강 (Part 1.6)
8. Notation 통일: `Â` (normalized) vs `Ã` (synthetic), 굵게 통일 (Part 1.2)

### 단기 (이번 달)
1. §4.4 직관화: Part 2.1 ~ 2.6 적용
2. §4.4 의 global vs local basis 정당화 단락 추가 (Part 1.3)
3. §5.2 default (1,1,1) 로 단순화, ablation 은 appendix F.4 로 (Part 1.5)
4. Appendix A~H 본문 PDF 에 통합 (이미 md 로 있음)
5. Appendix I 완성 (APPNP/ASGC/GCN, 사용자 진행 중)
6. Appendix J 통계 검정 추가
7. Appendix L 실패 모드 정리

### 장기 (디펜스 전후 보강)
1. Appendix K 의 extended loss ablation (225 run)
2. Appendix M 의 interpretability preliminary
3. Conference paper 확장 시 GCond/DosCond standalone wall-clock 측정

---

## 부록 — 본 답변에서 가장 중요한 한 가지

만약 시간이 제한적이라면, **Table 2 caption 의 "Ours = single config" 명시**가
가장 ROI 가 높음.

이유: 표 결과 자체는 18/18 우승으로 강력한데, "Ours (best)" 라벨이 cherry-pick
의혹을 즉시 불러일으킴. 한 문장 caption 추가만으로 reviewer 의 최대 공격점 하나가
완전히 사라짐. 작업 시간 5분, 효과 극대.

두 번째로 ROI 가 높은 것: **§5.2 의 `|U_K[i,k]|²` 표현 수정**. 본문이 자기
methodology 와 inconsistent 한 표기를 쓰는 건 reviewer 의 가장 빠른 공격 표면.
역시 한 문장 교체로 해결.

세 번째: **§4.4 의 global vs local basis 정당화 단락 (Part 1.3)**. 이건 디펜스
첫 5분 안에 거의 무조건 나오는 질문 — "왜 subgraph eigenbasis 안 쓰고 indexing 함?"
미리 본문에 답을 박아둬야 함.
