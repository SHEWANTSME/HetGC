# Chapter 4. Proposed Method (Rewrite — Notation Unified, 0515)

본 문서는 `june_paper_temp_0514.pdf` 의 Chapter 4 를 다음 두 가지 기준으로
재작성한 결과다.

1. **Notation 통일** (사용자가 정리한 `Notation_Clarification_and_Suggestions_0514.md`
   에서 합의된 새 표기):
   - `L_orig`, `G_orig_sub`, `μ_orig`, `σ_orig` → `L_sub`, `G_sub`, `μ_sub`, `σ_sub`
   - `μ_syn`, `σ_syn` → `μ_{\tilde X}`, `σ_{\tilde X}`
   - `A'`, `X'` → 최종 출력 `\tilde A^*`, `\tilde X^*` (Stage 3 학습 중 변수는 `\tilde A`, `\tilde X`)
   - normalized adjacency `\bar A = D^{-1/2} A D^{-1/2}` → `\hat A` (hat) — `\tilde A`
     와 의미 충돌 회피
   - `\tilde y` = pseudo-label (Stage 1 spectral_hetero 내부에서만 사용)
2. **본문 톤·설명 방식** 은 `june_paper_temp_0514.pdf` 와 동일 (학위논문 prose,
   문장 짧게, `;` / `—` 회피, 수식 후 직관 설명, Input/Output 을 산문으로 명시).

§4.6 Computational Complexity 는 사용자 요청에 따라 본문에서 제거되었다
(Appendix H 에서 다룬다). 따라서 본 챕터는 §4.5 에서 종료된다.

---

## 4.1 Overview

HetGC produces a condensed graph
`G' = (\tilde A^*, \tilde X^*, Y_{sub})` from a large input graph
`G = (A, X, Y)` through three sequential stages. Stage 1 selects representative
nodes via a spectral score. Stage 2 extracts the real induced subgraph at those
nodes. Stage 3 refines a small number of learnable parameters against three
matching objectives.

The framework departs from the synthetic-adjacency paradigm in two structural
ways. First, the condensed adjacency is a refinement of a real induced subgraph
rather than a learned dense matrix. No GCN-based inner loop is needed to generate
synthetic structure. Second, only two low-dimensional parameters are learned. A
class-conditional feature loss refines the feature side. A Laplacian power-moment
loss and a heterophily ratio loss reshape the structural side. Both structural
losses explicitly target the high-frequency components that GCN-based methods
discard.

A key conceptual point is that Stage 3 does **not** generate a synthetic graph
from scratch. It refines the extracted real subgraph inside the spectral space
inherited from the original graph. The learnable structural parameter is a
low-dimensional spectral coefficient vector, not a dense adjacency entry. We
return to this point in §4.4.

The next three sections describe each stage in turn. §4.2 covers spectral node
selection. §4.3 covers real subgraph extraction. §4.4 covers the
spectral-constrained refinement and its three losses. §4.5 assembles the full
training procedure into a single algorithm.

---

## 4.2 Stage 1: Spectral Node Selection

Stage 1 takes as input the original graph `G = (A, X, Y)`, where
`A ∈ {0,1}^{N×N}`, `X ∈ ℝ^{N×F}`, and `Y ∈ {0, ..., C-1}^N`, together with the
target compression ratio `r ∈ (0, 1]`. It produces three outputs: the truncated
eigenpair `(U_K, Λ_K) ∈ ℝ^{N×K} × ℝ^{K×K}`, the condensed node count `n_s ∈ ℕ`,
and the selected node index set `V_s ⊂ {1, ..., N}` of size `n_s`.

The stage proceeds in three steps. First, it computes a truncated eigendecomposition
of the normalized Laplacian. Second, it determines the condensed node count.
Third, it ranks all nodes by a spectral score and retains the top `n_s`.

The truncated eigendecomposition begins with the normalized Laplacian
`L = I − D^{−1/2} A D^{−1/2}`. Only the `K` leading eigenpairs `{(u_k, λ_k)}_{k=1}^{K}`
are retained. The truncation rank `K` is chosen as the smallest index for which the
cumulative spectral energy meets a fixed threshold:

```
K = min { k ∈ {1, ..., N} : (Σ_{i=1}^{k} λ_i²) / (Σ_{i=1}^{N} λ_i²) ≥ η }, with η = 0.95.
```

The choice `η = 0.95` captures the structurally meaningful portion of the spectrum.
Noise eigencomponents are excluded. The empirical sensitivity of this threshold is
documented in Appendix F. We there report a −8pp accuracy collapse on Squirrel at
`η = 0.99`. This collapse justifies the conservative default. The output of this
step is `U_K ∈ ℝ^{N×K}` together with `Λ_K = diag(λ_1, ..., λ_K)`.

The condensed node count is then set to

```
n_s = max( ⌈ rN ⌉, 3C ).
```

The first term is the compression target. The `3C` floor guarantees at least three
nodes per class. Without it, extreme compression can leave one or more classes
effectively unsupervised.

The selected node set is obtained by ranking nodes by a score and retaining the
top `n_s`:

```
V_s = top-n_s { s_i }_{i=1}^{N}.
```

Here `{ s_i }_{i=1}^{N}` is the multiset of scores assigned to every original node.
The operator `top-n_s` collects the indices of the `n_s` largest values. Two variants
of the score are used. The default variant is described in §4.2.1. The optional
heterophily-focused variant is described in §4.2.2.

### 4.2.1 Spectral Importance

The default score uses the dominant eigenvector of the normalized adjacency. Define
`\hat A = D^{−1/2} A D^{−1/2}`. Its dominant eigenvector `v^*` corresponds to the
smallest eigenvalue `λ ≈ 0` of the Laplacian. Nodes with large coordinates in `v^*`
participate strongly in the smoothest signal on the graph. They are hub-like in the
low-frequency sense.

We approximate `v^*` by power iteration with `T_p = 10` steps from a random unit
vector `v^{(0)}`:

```
v^{(t+1)} = \hat A v^{(t)} / ‖ \hat A v^{(t)} ‖_2,   t = 0, 1, ..., T_p − 1.
```

The score for node `i` is `s_i = | v_i^{(T_p)} |`. The computation is sparse-friendly.
Its complexity is `O( T_p · nnz(A) )`, where `nnz(A)` denotes the number of non-zero
entries of `A`. Power iteration suffices in practice because only the relative ranking
of nodes is needed, not the exact eigenvector values. This variant is used as the
default across all datasets in our main experiments. It is also surprisingly robust on
heterophilic graphs, despite its low-frequency bias.

### 4.2.2 Spectral Hetero

The optional variant combines three structural cues:

```
s_i = α · \widehat{imp\_low}(i) + (1 − α − β) · \widehat{imp\_high}(i) + β · \widehat{cross}(i).
```

Each term targets a different structural property. We describe the three in turn.

The low-frequency importance accumulates the absolute coordinates of node `i` across
low-frequency basis vectors:

```
imp_low(i) = Σ_{k : λ_k < 1} | u_k(i) |.
```

The high-frequency importance is the analogous sum over basis vectors with `λ_k ≥ 1`:

```
imp_high(i) = Σ_{k : λ_k ≥ 1} | u_k(i) |.
```

The split at `λ = 1` partitions the eigenvalues of the normalized Laplacian, which lie
in `[0, 2]`, into a low-pass and a high-pass half. This is a standard convention in
graph signal processing.

The cross-class degree counts the weighted degree of edges to nodes with a different
pseudo-label:

```
cross(i) = Σ_{ j : \tilde y_i ≠ \tilde y_j } | A_{ij} |.
```

The pseudo-labels `\tilde y` are obtained from `k`-means on the features `X`. True
labels `Y` are not used here. The reason is that the condensation routine has access
only to the train-set labels. Node selection, however, ranges over the entire graph.
An unsupervised proxy that is defined on every node is therefore required. The
`k`-means surrogate satisfies this constraint¹.

Each of the three terms is independently min-max normalized to `[0, 1]` before the
convex combination. The hat `\widehat{·}` denotes this normalization. Without it, the
term with the largest absolute scale would dominate, regardless of its informativeness.
The coefficients `α = 0.3` and `β = 0.4` are held fixed across all datasets. Their
sensitivity is documented in Appendix F.

This variant explicitly favors nodes that participate in cross-class edges. It is
therefore targeted at strongly heterophilic graphs, where preserving the inter-class
connection pattern is essential for downstream classification. In our main experiments,
however, we use this variant only in the loss ablation in §5.5. The reason is
computational. The `cross(i)` term requires a dense `N × N` pseudo-label difference
matrix. Its memory cost is `O(N²)`. The variant therefore does not fit our computing
infrastructure for the largest graphs.

¹ The `k`-means routine uses `k = 5` centroids and 3 iterations. These hyperparameters
were not tuned per dataset. Because spectral_hetero is used only in the §5.5 loss
ablation, the choice does not affect any main result reported in §5.3.

---

## 4.3 Stage 2: Real Subgraph Extraction

Stage 2 takes as input the selected node index set `V_s` from Stage 1, together with
the original graph `G = (A, X, Y)`. It produces the real induced subgraph triple

```
G_sub = (A_sub, X_sub, Y_sub),
```

where `A_sub ∈ {0,1}^{n_s × n_s}`, `X_sub ∈ ℝ^{n_s × F}`, and
`Y_sub ∈ {0, ..., C−1}^{n_s}`. It additionally produces three derived frozen targets
used in Stage 3. These are the subgraph Laplacian `L_sub ∈ ℝ^{n_s × n_s}`, the
subgraph heterophily ratio `h(G_sub) ∈ ℝ`, and the per-class feature statistics
`(μ_sub^{(c)}, σ_sub^{(c)})`.

The induced subgraph is extracted by fancy indexing:

```
A_sub = A[V_s, V_s],   X_sub = X[V_s],   Y_sub = Y[V_s].
```

The notation `A[V_s, V_s]` denotes a principal submatrix. For `V_s = (i_1, ..., i_{n_s})`,
the entry `(A[V_s, V_s])_{a, b} = A_{i_a, i_b}` for `a, b ∈ {1, ..., n_s}`. An equivalent
formulation uses a boolean mask. Let `m ∈ {0, 1}^N` be the indicator vector with
`m_i = 1[i ∈ V_s]`. The principal submatrix collects the non-zero rows and columns of
`(m m^⊤) ⊙ A`, where `⊙` is the Hadamard product. The same indexing applied to `X`
and `Y` yields `X_sub` and `Y_sub`.

Two consequences of this extraction deserve emphasis. First, `A_sub` is a real subgraph.
Its edges, features, and labels are unaltered original values. The condensed graph
therefore inherits the original graph's homophily ratio at the selected nodes by
construction. Second, the degree matrix used in subsequent Laplacian computations is
the subgraph degree, not the original degree. We define

```
(D_sub)_{ii} = Σ_j | (A_sub)_{ij} |.
```

Three points clarify this definition. First, `D_sub` collects the row sums of `A_sub`
on its diagonal. It is not the diagonal of `A_sub` itself, which would be zero on any
graph without self-loops. Second, the absolute value `| · |` is redundant on the
binary `A_sub`, but is retained for consistency with the Stage 3 computation on a
possibly-signed learned adjacency. Third, `D_sub` in general differs from `D[V_s, V_s]`.
Edges leaving `V_s` are dropped by the principal-submatrix extraction. Therefore the
subgraph degree of any node `i ∈ V_s` is at most its original degree,

```
d_i^{sub} = Σ_{j ∈ V_s} A_{ij} ≤ Σ_{j ∈ V} A_{ij} = d_i^{orig}.
```

Equality holds only when every neighbor of `i` in the original graph also lies in
`V_s`. The real subgraph Laplacian is then

```
L_sub = I_{n_s} − D_sub^{−1/2} A_sub D_sub^{−1/2}.
```

This matrix serves as the frozen target spectrum in Stage 3. The heterophily ratio of
the real subgraph is

```
h(G_sub) = ( Σ_{i,j} | (A_sub)_{ij} | · 1[y_i ≠ y_j] ) / ( Σ_{i,j} | (A_sub)_{ij} | ),
```

evaluated with the labels `Y_sub`. The per-class feature statistics are the empirical
mean and variance over the original training nodes, grouped by class:

```
μ_sub^{(c)} = E_{ i : y_i = c }[ x_i ],   ( σ_sub^{(c)} )² = Var_{ i : y_i = c }( x_i ).
```

All of these quantities are computed once at the start of training. They are detached
from the computation graph and remain constant throughout Stage 3.

---

## 4.4 Stage 3: Spectral-Constrained Refinement

Stage 3 takes as input the frozen targets from Stage 2, namely `A_sub`, `X_sub`,
`Y_sub`, `L_sub`, `h(G_sub)`, and `(μ_sub^{(c)}, σ_sub^{(c)})`. It additionally takes
the truncated eigenvector matrix `U_K^{(s)} = U_K[V_s, :] ∈ ℝ^{n_s × K}`, obtained by
indexing the Stage 1 output at the selected nodes. It produces the refined condensed
graph `G' = (\tilde A^*, \tilde X^*, Y_{sub})`, where `\tilde A^* ∈ ℝ^{n_s × n_s}` is
the optimized condensed adjacency, `\tilde X^* ∈ ℝ^{n_s × F}` is the optimized
condensed feature matrix, and `Y_sub` is passed through unchanged from Stage 2.

The conceptual goal of Stage 3 is the following. We want the condensed graph
`G' = (\tilde A^*, \tilde X^*, Y_{sub})` to behave spectrally and statistically like the
real subgraph `G_sub`. To do this with far fewer parameters than the `n_s²` entries of
a free adjacency, we parameterize the structural side through a low-dimensional
spectral coefficient vector. We then train the two learnable parameters against three
matching objectives.

**Learnable parameters.** Two learnable parameters are introduced.

The synthetic feature matrix `\tilde X ∈ ℝ^{n_s × F}` is initialized from the real
subgraph features:

```
\tilde X^{(0)} = X_sub.
```

Its role is to refine the features so that the class-conditional distribution matches
the original more closely than a uniform sample would.

The spectral coefficient vector `c ∈ ℝ^K` is initialized as the all-ones vector:

```
c^{(0)} = 1.
```

Its role is to learn a per-eigencomponent weighting for reconstructing the condensed
adjacency. We explain `c` further in the next paragraph.

**Why a spectral coefficient.** Directly learning every entry of `\tilde A` would
require `O(n_s²)` parameters and is known to be unstable on heterophilic graphs. We
instead constrain the optimization inside the spectral basis inherited from the
original graph. Each eigenvector `u_k` carries a specific frequency mode. The learnable
weight `c_k` controls how strongly that mode contributes to the condensed adjacency.
This parameterization keeps the structural parameter count at `K`, which is typically
on the order of `n_s` rather than `n_s²`. It also prevents `\tilde A` from drifting
outside the spectral manifold of the original graph, which is the key inductive bias
HetGC relies on for heterophily preservation.

**Synthetic adjacency reconstruction.** The condensed adjacency at training time is
reconstructed from the truncated eigenpairs as

```
\tilde A = U_K^{(s)} · diag( σ(c) ) · U_K^{(s)⊤}.
```

Here `σ(·)` is the elementwise sigmoid. The eigenvector basis `U_K^{(s)}` is frozen
throughout Stage 3. Only the spectral weights `σ(c)` are learnable. The sigmoid keeps
the spectral weights in `(0, 1)`, which stabilizes the downstream Laplacian computation
and prevents adjacency entries from exploding. Equivalently, the reconstruction is the
positively-weighted spectral sum

```
\tilde A = Σ_{k=1}^{K} σ(c_k) · u_k^{(s)} ( u_k^{(s)} )^⊤,
```

where `u_k^{(s)} = U_K^{(s)}[:, k]`. We note that `U_K^{(s)}` is the row indexing of
the original graph's eigenvector matrix and is therefore not orthonormal in general.
The reconstruction `\tilde A` is not a spectral decomposition in the strict sense.
Rather, `c` is a learnable reweighting of the original graph's top-K Fourier modes
evaluated at the selected nodes. The matching in `L_spec` (defined below) operates on
eigenvalue distributions through trace moments. These moments depend only on the
eigenvalue spectrum and not on the choice of basis. The parameterization above is
therefore valid even without basis orthonormality.

The synthetic Laplacian is

```
L_syn = I_{n_s} − D_syn^{−1/2} \tilde A D_syn^{−1/2},   (D_syn)_{ii} = max( Σ_j | \tilde A_{ij} |, 10^{−4} ).
```

The floor of `10^{−4}` on each degree prevents division by zero when a row of
`\tilde A` has small magnitude. Three losses act on the learnable parameters. We
describe each in turn.

### 4.4.1 Class-conditional feature moment matching

The feature loss penalizes drift of the synthetic feature distribution from the real
subgraph feature distribution. Let

```
μ_{\tilde X}^{(c)} = ( 1 / |V_c| ) Σ_{ i ∈ V_c } \tilde X[i],
```

```
( σ_{\tilde X}^{(c)} )² = Var_{ i ∈ V_c }( \tilde X[i] ),
```

where `V_c = { i : Y_sub[i] = c }`. The loss is

```
L_dm  =  ( 1 / C ) Σ_{c=1}^{C} [ ‖ μ_{\tilde X}^{(c)} − μ_sub^{(c)} ‖_2²  +  0.1 · ‖ ( σ_{\tilde X}^{(c)} )² − ( σ_sub^{(c)} )² ‖_2² ].
```

The intuition is straightforward. Individual feature values may differ widely across
datasets. Grouping them by class and matching the mean and variance forces the
condensed graph's per-class cluster shape to track the original. The mean term aligns
cluster centers. The variance term captures cluster spread. The variance term is
downweighted by `0.1` to balance its typically larger numerical magnitude against the
mean differences. The two per-class statistics on the synthetic side,
`μ_{\tilde X}^{(c)}` and `( σ_{\tilde X}^{(c)} )²`, are computed over the rows of
`\tilde X` grouped by `Y_sub`. The loss therefore reaches only `\tilde X` through
backpropagation. The synthetic adjacency `\tilde A` is not used in this computation.

### 4.4.2 Laplacian power-moment matching

The spectral loss penalizes drift of the synthetic Laplacian's eigenvalue distribution
from the real subgraph Laplacian's. The loss is

```
L_spec  =  \tilde m( tr(L_syn²)/n_s,  tr(L_sub²)/n_s )                  ← spectral energy
        +  0.5 · \tilde m( tr(L_syn³)/n_s,  tr(L_sub³)/n_s )            ← spectral skewness
        +  0.3 · \tilde m( ‖L_syn‖_F²/n_s,  ‖L_sub‖_F²/n_s ).           ← edge-level magnitude
```

Three components contribute. The first matches `tr(L²) = Σ_k λ_k²`. This captures the
total spectral energy of the graph. The second matches `tr(L³) = Σ_k λ_k³`. This
captures the spectral skewness and is sensitive to the high-frequency tail of the
eigenvalue distribution. The third matches the Frobenius energy `‖L‖_F² = Σ_{i,j} L_{ij}²`.
This provides an edge-level scale anchor.

The function `\tilde m` is a scale-normalized MSE:

```
\tilde m(a, b) = MSE( a/s, b/s ),   s = max( |a|, |b|, 1 ).
```

Without this normalization, the trace term with the largest absolute scale would
dominate the gradient. Datasets vary widely in scale. `tr(L²)/n_s` is approximately
`O(1)` on Cora but approximately `O(10)` on Squirrel. The floor of `1` in the
denominator prevents division by a near-zero value when both arguments are themselves
small.

The internal weights `w_{L³} = 0.5` and `w_{L_F} = 0.3` are fixed throughout. Their
sensitivity is documented in Appendix F. After scale normalization the loss is found
to be insensitive to both weights.

The use of trace-of-power moments as a spectral fingerprint is standard in graph
spectral comparison (Cohen-Steiner et al., 2018; Tsitsulin et al., 2018; 2020). We
restrict ourselves to moments of order `k ∈ {2, 3}`. There are two reasons. First,
higher moments carry diminishing marginal information about the spectrum
(Cohen-Steiner et al., 2018). Second, their numerical conditioning worsens as the
order grows. The gradient of `tr(L^k)` scales as `k · λ_max^{k-1}`. On Laplacians with
`λ_max` close to `2`, fourth-order moments become numerically unstable.

The gradient of `L_spec` flows through `L_syn`, then through `\tilde A`, and then to
`c`. The synthetic feature matrix `\tilde X` is not used in this computation.

### 4.4.3 Heterophily ratio matching

The heterophily loss penalizes drift of the synthetic graph's cross-class edge fraction
from the real subgraph's. Define the heterophily ratio of a graph
`\mathcal{G} = (A, Y)` as

```
h(\mathcal{G}) = ( Σ_{i,j} | A_{ij} | · 1[y_i ≠ y_j] ) / ( Σ_{i,j} | A_{ij} | ).
```

The loss is

```
L_het  =  ( h(G_syn) − h(G_sub) )²,
```

where the two graphs are defined as

```
G_syn = ( \tilde A, Y_sub ),    G_sub = ( A_sub, Y_sub ).
```

The two graphs share the node set `V_s` and the labels `Y_sub`. They differ only in
adjacency. `G_sub` uses `A_sub`. `G_syn` uses `\tilde A`. Because the labels are
frozen, the indicator `1[y_i ≠ y_j]` acts as a constant mask. The numerator and
denominator of `h(G_syn)` are both linear or rational in `\tilde A`. The loss is
therefore differentiable end-to-end with respect to `c`. The use of the absolute value
`| \tilde A_{ij} |` keeps cancellations between positive and negative entries from
corrupting the ratio.

The heterophily ratio is a more interpretable target than the full spectrum. It
provides a direct scalar constraint on the cross-class edge structure. A graph with
all edges within classes has `h = 0`. A graph with all edges across classes has
`h = 1`. We note that `L_het` is itself a scalar, but its gradient with respect to
`\tilde A` is dense. Each edge entry receives a partial derivative
`∂ L_het / ∂ \tilde A_{ij}`, which then propagates back to `c`. The loss therefore
acts as a global regularizer on the cross-class edge fraction.

### Total objective and gradient flow

The full optimization objective of Stage 3 is

```
L = L_dm + λ_spec · L_spec + λ_het · L_het.
```

The outer weights `λ_spec`, `λ_het` are held at their defaults `λ_spec = λ_het = 1.0`
across all main experiments. Sensitivity to these weights is documented in Appendix F.

The gradient flow separates cleanly between the two learnable parameters:

| Parameter | Receives gradient from |
|----------|------------------------|
| `\tilde X` (synthetic features)        | `L_dm` only                  |
| `c` (spectral coefficient vector)      | `L_spec` and `L_het` only    |

Table 1 summarizes this separation. The feature path is decoupled from the structural
path. `L_dm` reaches only `\tilde X`. `L_spec` and `L_het` reach only `c` through the
spectral reconstruction `\tilde A = U_K^{(s)} · diag(σ(c)) · U_K^{(s)⊤}`. This
decoupling reflects the two-axis decomposition of the condensation problem. Feature
refinement is handled in the data space. Structural refinement is handled in the
spectral coefficient space inherited from the original graph.

At the end of optimization, the optimized parameters `\tilde X^*` and `c^*` yield the
final condensed adjacency

```
\tilde A^* = U_K^{(s)} · diag( σ(c^*) ) · U_K^{(s)⊤}.
```

The final condensed graph is

```
G' = ( \tilde A^*, \tilde X^*, Y_sub ).
```

Unlike prior graph condensation methods that learn an unconstrained dense adjacency
matrix, HetGC constrains the optimization within the spectral space inherited from
the original graph.

---

## 4.5 Full Training Procedure

We assemble the three stages into Algorithm 1.

```
Algorithm 1   HetGC
─────────────────────────────────────────────────────────────────────────────
Input  : Original graph G = (A, X, Y); compression ratio r ∈ (0, 1];
         loss weights λ_spec, λ_het; epochs T.
Output : Condensed graph G' = (\tilde A^*, \tilde X^*, Y_sub).

  Stage 1 — Spectral Node Selection
      Compute L = I − D^{−1/2} A D^{−1/2}.
      (U_K, Λ_K) ← truncated eigendecomposition of L with η = 0.95.
      n_s ← max( ⌈ rN ⌉, 3C ).
      Compute spectral-importance score s_i for every node i (§4.2.1).
      V_s ← top-n_s indices of { s_i }.

  Stage 2 — Real Subgraph Extraction (frozen targets)
      A_sub ← A[V_s, V_s].
      X_sub ← X[V_s].
      Y_sub ← Y[V_s].
      L_sub ← I − D_sub^{−1/2} A_sub D_sub^{−1/2}.
      h(G_sub) ← heterophily ratio of (A_sub, Y_sub).
      ( μ_sub^{(c)}, σ_sub^{(c)} ) ← per-class statistics of X_sub grouped by Y_sub.
      U_K^{(s)} ← U_K[V_s, :].

  Stage 3 — Spectral-Constrained Refinement
      \tilde X ← X_sub.clone().     // \tilde X^{(0)} = X_sub
      c ← 1.                         // c^{(0)} = ones
      for epoch = 1 to T do
          \tilde A ← U_K^{(s)} · diag( σ(c) ) · U_K^{(s)⊤}.
          L_syn ← I − D_syn^{−1/2} \tilde A D_syn^{−1/2}.
          L_dm   ← class-conditional feature moment-matching loss on \tilde X (§4.4.1).
          L_spec ← scale-normalized MSE on tr(L²), tr(L³), and ‖L‖_F² (§4.4.2).
          L_het  ← ( h(G_syn) − h(G_sub) )²                              (§4.4.3).
          L_total ← L_dm + λ_spec · L_spec + λ_het · L_het.
          Update \tilde X and c by one Adam step on L_total.
      end for
      \tilde A^* ← U_K^{(s)} · diag( σ(c) ) · U_K^{(s)⊤}.
      \tilde X^* ← \tilde X.
      return G' = ( \tilde A^*, \tilde X^*, Y_sub ).
─────────────────────────────────────────────────────────────────────────────
```

The condensed graph `G'` is then handed off to a downstream student GNN for
evaluation. No further fine-tuning of HetGC's parameters takes place at evaluation
time. The computational complexity of each stage is summarized in Appendix H,
together with empirical wall-clock measurements.

---

# 부록 — 본 재작성에서 사용한 notation 일관성 표

본 챕터에서 사용된 notation 을 한 페이지로 정리한다. Reviewer/심사위원 reference 용도로
Appendix N 으로 옮길 수 있다.

| 기호 | 의미 | 형상 | 학습 가능? | 첫 등장 |
|------|------|------|-----------|--------|
| `G = (A, X, Y)` | 원본 그래프 | — | ❌ | §3.1 |
| `N, F, C` | 노드 수 / feature 차원 / 클래스 수 | scalar | ❌ | §3.1 |
| `r` | 압축 비율 | scalar `∈ (0,1]` | ❌ | §4.2 |
| `\hat A` | 정규화 인접행렬 `D^{−1/2}AD^{−1/2}` (power iteration 용) | `ℝ^{N×N}` | ❌ | §4.2.1 |
| `L` | 원본 정규화 Laplacian `I − \hat A` | `ℝ^{N×N}` | ❌ | §4.2 |
| `U_K, Λ_K` | `L` 의 top-K eigenpair | `ℝ^{N×K}`, `ℝ^{K×K}` | ❌ | §4.2 |
| `η` | 에너지 보존 임계값 `0.95` | scalar | ❌ | §4.2 |
| `K` | spectral truncation rank | scalar | ❌ | §4.2 |
| `n_s` | condensed 노드 수 `max(⌈rN⌉, 3C)` | scalar | ❌ | §4.2 |
| `V_s` | 선택된 노드 인덱스 집합 | `|V_s| = n_s` | ❌ | §4.2 |
| `s_i` | 노드 `i` 의 spectral score | scalar | ❌ | §4.2 |
| `v^{(t)}` | power iteration `t` 단계의 추정 eigenvector | `ℝ^N` | ❌ | §4.2.1 |
| `T_p` | power iteration 반복 횟수 `= 10` | scalar | ❌ | §4.2.1 |
| `α, β` | spectral_hetero score 의 frequency / cross-class 가중치 | scalar | ❌ | §4.2.2 |
| `\tilde y` | spectral_hetero 의 k-means pseudo-label | `{0,...,k-1}^N` | ❌ | §4.2.2 |
| `G_sub = (A_sub, X_sub, Y_sub)` | 실제 induced subgraph triple | — | ❌ | §4.3 |
| `A_sub, X_sub, Y_sub` | 실제 부분 인접행렬 / feature / label | `{0,1}^{n_s×n_s}`, `ℝ^{n_s×F}`, `n_s` | ❌ | §4.3 |
| `D_sub` | `A_sub` 의 row-sum 차수 행렬 | `ℝ^{n_s×n_s}` | ❌ | §4.3 |
| `L_sub` | 실제 subgraph 의 정규화 Laplacian | `ℝ^{n_s×n_s}` | ❌ | §4.3 |
| `h(G_sub)` | 실제 subgraph 의 heterophily ratio | scalar | ❌ | §4.3 |
| `μ_sub^{(c)}, σ_sub^{(c)}` | 실제 subgraph 의 클래스별 feature 통계 | `ℝ^F` | ❌ | §4.3 |
| `U_K^{(s)} = U_K[V_s, :]` | 선택된 노드에서 indexing 된 eigenvector | `ℝ^{n_s×K}` | ❌ | §4.4 |
| `\tilde X` | 학습 중 synthetic feature | `ℝ^{n_s×F}` | ✅ | §4.4 |
| `c` | 학습 중 spectral coefficient | `ℝ^K` | ✅ | §4.4 |
| `\tilde A` | 학습 중 reconstructed adjacency `U_K^{(s)} diag(σ(c)) U_K^{(s)⊤}` | `ℝ^{n_s×n_s}` | indirect | §4.4 |
| `L_syn` | synthetic Laplacian `I − D_syn^{−1/2} \tilde A D_syn^{−1/2}` | `ℝ^{n_s×n_s}` | indirect | §4.4 |
| `μ_{\tilde X}^{(c)}, σ_{\tilde X}^{(c)}` | synthetic feature 의 클래스별 통계 | `ℝ^F` | indirect | §4.4.1 |
| `G_syn = (\tilde A, Y_sub)` | 학습 중 synthetic graph (label 은 frozen) | — | indirect | §4.4.3 |
| `h(G_syn)` | synthetic graph 의 heterophily ratio | scalar | indirect | §4.4.3 |
| `L_dm, L_spec, L_het` | 세 손실 함수 | scalar | — | §4.4 |
| `λ_spec, λ_het` | outer loss 가중치 (default `1.0`) | scalar | ❌ | §4.4 |
| `\tilde X^*, c^*` | 학습 종료 후 최적화된 parameter | `ℝ^{n_s×F}`, `ℝ^K` | — | §4.4 |
| `\tilde A^*` | 최종 reconstructed adjacency | `ℝ^{n_s×n_s}` | — | §4.4 |
| `G' = (\tilde A^*, \tilde X^*, Y_sub)` | 최종 condensed graph | — | — | §4.1 |

**핵심 pairing**:

| Real (frozen, from Stage 2) | Synthetic (learnable / derived in Stage 3) |
|------------------------------|---------------------------------------------|
| `A_sub` | `\tilde A` |
| `X_sub` | `\tilde X` |
| `L_sub` | `L_syn` |
| `μ_sub^{(c)}, σ_sub^{(c)}` | `μ_{\tilde X}^{(c)}, σ_{\tilde X}^{(c)}` |
| `G_sub` | `G_syn` |

이 짝이 본 챕터의 모든 수식에서 일관되게 등장한다.
