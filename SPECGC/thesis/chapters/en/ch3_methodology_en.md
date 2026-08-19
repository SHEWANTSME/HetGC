# Chapter 3. Methodology

This chapter defines the proposed method, **HetGC** (Heterophily-Aware Graph
Condensation), as a concrete instantiation of the **subgraph-based GC
sub-paradigm** introduced in Chapter 1. HetGC consists of two parts: (i) a
node-selection stage that produces a *condensed subgraph by preserving real
edges*, and (ii) a loss-optimization stage that learns synthetic features and
optionally refines spectral edge weights so as to preserve three quantities of
the original subgraph—class-conditional feature distribution, Laplacian power
moments, and the cross-class edge fraction (heterophily ratio). The
preservation of the original *real* edges, rather than the synthesis of a new
adjacency matrix, is the structural distinction of subgraph-based GC and the
core enabler of stable condensation on heterophily graphs.

---

## 3.1 Problem Formulation

We are given an input graph $\mathcal{G} = (\mathbf{A}, \mathbf{X}, \mathbf{Y})$.

- $\mathbf{A} \in \{0, 1\}^{N \times N}$: adjacency matrix (unweighted,
  undirected)
- $\mathbf{X} \in \mathbb{R}^{N \times F}$: node feature matrix (each row
  $\mathbf{X}[i] \in \mathbb{R}^F$ is the feature vector of node $i$)
- $\mathbf{Y} \in \{0, \dots, C-1\}^N$: node labels (semi-supervised setting)
- $N = |V|$: number of nodes, $F$: feature dimension, $C$: number of classes

Given a target compression ratio $r \in (0, 1]$, the goal is to produce a
condensed graph $\mathcal{G}' = (\mathbf{A}', \mathbf{X}', \mathbf{Y}')$
satisfying:

1. $|V'| = n_s \approx r \cdot N$
2. A student $f_{\boldsymbol{\theta}}$ trained on $\mathcal{G}'$ approximately
   preserves the test accuracy obtained on the full graph $\mathcal{G}$.
3. Items 1 and 2 hold **without a homophily assumption**—i.e., on heterophily
   graphs as well.

Existing GC methods of the GCond/DosCond family jointly learn synthetic
features $\mathbf{X}'$ and a fully parameterized dense $\mathbf{A}'$ via a
GCN-based inner loop. This optimization commits to a GCN-friendly representation
space, leading to severe accuracy collapse on heterophily datasets (see
Chapter 4 Table 1). This thesis pivots in the opposite direction: we *preserve
a real induced subgraph as the condensed adjacency*, and only optimize features
and spectral coefficients on top of it.

### 3.1.1 Notation

We collect in one place the symbols used throughout this chapter.

| Symbol | Definition |
|---|---|
| $\mathcal{G} = (\mathbf{A}, \mathbf{X}, \mathbf{Y})$ | original graph (adjacency, features, labels) |
| $N = \|V\|$, $F$, $C$ | number of nodes, feature dimension, number of classes |
| $r \in (0, 1]$ | target compression ratio |
| $V_s \subset V,\; n_s = \|V_s\|$ | selected node set and its size |
| $\mathcal{G}' = (\mathbf{A}', \tilde{\mathbf{X}}', \mathbf{Y}_{\mathrm{sub}})$ | condensed graph |
| $\mathbf{A}_{\mathrm{sub}} = \mathbf{A}[V_s, V_s]$ | induced subgraph adjacency (real edges) |
| $\mathbf{X}_{\mathrm{sub}} = \mathbf{X}[V_s]$ | original features restricted to $V_s$ |
| $\tilde{\mathbf{X}}' \in \mathbb{R}^{n_s \times F}$ | learnable condensed features (initialized to $\mathbf{X}_{\mathrm{sub}}$) |
| $\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ | normalized Laplacian |
| $\mathbf{U}_K \in \mathbb{R}^{N \times K},\; \boldsymbol{\Lambda}_K = \mathrm{diag}(\lambda_1, \dots, \lambda_K)$ | top-$K$ truncated eigenpair |
| $\eta = 0.95$ | spectral energy retention threshold |
| $\boldsymbol{\mu}^{(c)},\; \boldsymbol{\sigma}^{(c)\,2}$ | per-class feature mean and variance ($\in \mathbb{R}^F$) |
| $h(\mathcal{G}) \in [0, 1]$ | cross-class edge fraction (heterophily ratio) |
| $\mathcal{L}_{\mathrm{dm}}, \mathcal{L}_{\mathrm{spec}}, \mathcal{L}_{\mathrm{het}}$ | the three condensation losses |
| $\lambda_{\mathrm{spec}}, \lambda_{\mathrm{het}}$ | loss weights (default $1.0$) |

Conventions: bold uppercase ($\mathbf{X}$) denotes a matrix and lowercase
($\mathbf{x}_i$) its $i$-th row; $|\cdot|$ denotes elementwise absolute value
(used to handle signed adjacency); $\|\cdot\|_F$ is the Frobenius norm.

---

## 3.2 Overview of the Three-Stage Pipeline

HetGC consists of three stages.

```
 ┌────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
 │ Graph G    │───▶│  Stage 1: Spectral   │───▶│  Stage 2: Real       │
 │ (A, X, Y)  │    │   Node Selection     │    │   Subgraph           │
 └────────────┘    │   |V_s| = n_s        │    │   Extraction         │
                   └──────────────────────┘    └──────────┬───────────┘
                                                          │
                                                          ▼
                                           ┌──────────────────────────┐
                                           │ Stage 3: Condensation    │
                                           │   Loss-Driven Refinement │
                                           │   L_dm + L_spec + L_het  │
                                           └──────────┬───────────────┘
                                                      │
                                                      ▼
                                           ┌──────────────────────────┐
                                           │ Condensed graph G'       │
                                           │  → Student training      │
                                           └──────────────────────────┘
```

Stages 1–2 implement the *subgraph-based* nature of HetGC: instead of learning
an adjacency matrix from scratch, we select representative nodes and use the
resulting induced subgraph directly. Stage 3 performs the *condensation*
proper on top of the induced subgraph by jointly optimizing learnable
features and (optionally) spectral edge-weight coefficients. The remainder
of this chapter details each stage.

---

## 3.3 Stage 1 — Spectral Node Selection

### 3.3.1 Preprocessing: Truncated Eigendecomposition of the Normalized Laplacian

To obtain spectral information, we decompose the normalized Laplacian.

$$
\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}
           = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\top}
$$

For small graphs ($N \le 5{,}000$) we use full decomposition via
`torch.linalg.eigh`; for larger graphs we use `torch.lobpcg` to compute only
the top-$K$ eigenpair, saving memory and time. The number $K$ of components
to keep is determined by an **energy retention** criterion:

$$
K = \min \left\{ k : \frac{\sum_{i=1}^{k} \lambda_i^2}{\sum_{i=1}^{N} \lambda_i^2} \ge \eta \right\}, \qquad \eta = 0.95.
$$

The output is the pair $(\mathbf{U}_K, \boldsymbol{\Lambda}_K)$ that feeds into
the node-scoring procedure of the next subsection.

### 3.3.2 Variants of Node Selection

We compare three strategies (in the final experiments we use `random` and
`spectral_importance` as main variants, and `spectral_hetero` only in
ablation).

**(a) Random.** Allocate the per-class budget proportionally and sample
uniformly within each class. Despite its simplicity, this baseline is
surprisingly strong on heterophily graphs.

**(b) Spectral Importance** (low-frequency biased). Approximate the dominant
eigenvector $\mathbf{v}^{\star}$ of the normalized adjacency $\tilde{\mathbf{A}}$
via 10 power iterations, and select the top $n_s$ nodes by $|\mathbf{v}^{\star}_i|$:

$$
\mathbf{v}^{(t+1)} = \frac{\tilde{\mathbf{A}}\mathbf{v}^{(t)}}{\|\tilde{\mathbf{A}}\mathbf{v}^{(t)}\|_2},
\qquad
V_s = \mathrm{top}\text{-}n_s\{\,|\mathbf{v}^{\star}_i|\,\}.
$$

This emphasizes hub nodes important for smooth signals, suiting homophily
graphs.

**(c) Spectral Heterophily** (full-spectrum + cross-class degree, ablation
only). For $\mathbf{L} = \sum_k \lambda_k \mathbf{u}_k \mathbf{u}_k^{\top}$,
combine eigenvector importances over the low-frequency band ($\lambda < 1$)
and high-frequency band ($\lambda \ge 1$):

$$
\begin{aligned}
\mathrm{imp}_{\mathrm{low}}(i) &= \sum_{k:\lambda_k<1} |\mathbf{u}_k(i)|, \quad
\mathrm{imp}_{\mathrm{high}}(i) = \sum_{k:\lambda_k\ge1} |\mathbf{u}_k(i)|, \\
\mathrm{cross}(i) &= \sum_{j:\tilde{y}_i \ne \tilde{y}_j} |\mathbf{A}_{ij}|, \\
\mathrm{score}(i) &= \alpha \widehat{\mathrm{imp}}_{\mathrm{low}}(i)
                   + (1-\alpha-\beta) \widehat{\mathrm{imp}}_{\mathrm{high}}(i)
                   + \beta \widehat{\mathrm{cross}}(i),
\end{aligned}
$$

where $\tilde{y}$ is a pseudo-label obtained by feature $k$-means (5 centroids,
3 iterations), $\widehat{\cdot}$ denotes $[0, 1]$ normalization, and we fix
$\alpha = 0.3, \beta = 0.4$.

### 3.3.3 Min-Node Floor

To prevent degenerate cases at extreme compression where the per-class budget
could fall to zero, we apply a lower bound:

$$
n_s = \max\big(\lceil r \cdot N \rceil,\; 3C,\; 10\big).
$$

This floor is applied identically to all baselines, ensuring fair comparison.

---

## 3.4 Stage 2 — Real Subgraph Extraction

For the selected $V_s \subset V$, we extract the **induced subgraph**:

$$
\mathbf{A}_{\mathrm{sub}} = \mathbf{A}[V_s, V_s], \quad
\mathbf{X}_{\mathrm{sub}} = \mathbf{X}[V_s], \quad
\mathbf{Y}_{\mathrm{sub}} = \mathbf{Y}[V_s].
$$

$\mathbf{A}_{\mathrm{sub}}$ is a *submatrix of the original adjacency*, not a
learnable synthetic matrix. **This is the structural distinction between
subgraph-based GC and synthetic-adjacency GC** (e.g., GCond/DosCond), and the
spectral / topological properties of the resulting graph are inherited
naturally from the original (Proposition 1 below).

To avoid materializing the full $N \times N$ dense matrix on large graphs, a
sparse-only extraction path (`_extract_subgraph_sparse`) is implemented; only
the resulting $n_s \times n_s$ subgraph is densified. The mathematical
equivalence between sparse and dense paths is verified to 0.000 pp difference
across all seeds in §18a (Appendix B).

---

## 3.5 Stage 3 — Condensation Loss

Treating $(\mathbf{A}_{\mathrm{sub}}, \mathbf{X}_{\mathrm{sub}}, \mathbf{Y}_{\mathrm{sub}})$
as fixed targets, we train—via Adam for 1,000 epochs—learnable synthetic
features $\tilde{\mathbf{X}} \in \mathbb{R}^{n_s \times F}$ and spectral
edge-weight coefficients $\boldsymbol{c} \in \mathbb{R}^K$. The total loss is a
weighted sum of three terms:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{dm}}
            + \lambda_{\mathrm{spec}} \mathcal{L}_{\mathrm{spec}}
            + \lambda_{\mathrm{het}} \mathcal{L}_{\mathrm{het}}.
$$

We use neither a teacher GNN nor a knowledge-distillation term; the condensed
graph is learned purely from these three losses.

### 3.5.1 Class-Conditional Feature Moment Matching $\mathcal{L}_{\mathrm{dm}}$

Force the condensed graph to preserve the per-class first- and second-moment
statistics of features:

$$
\mathcal{L}_{\mathrm{dm}}
= \frac{1}{C} \sum_{c=1}^{C} \Big[
   \big\| \boldsymbol{\mu}^{(c)}_{\mathrm{syn}} - \boldsymbol{\mu}^{(c)}_{\mathrm{orig}} \big\|_2^2
 + 0.1\,\big\| \boldsymbol{\sigma}^{(c)\,2}_{\mathrm{syn}} - \boldsymbol{\sigma}^{(c)\,2}_{\mathrm{orig}} \big\|_2^2
\Big]
$$

where $\boldsymbol{\mu}^{(c)} = \tfrac{1}{|V_c|}\sum_{i \in V_c} \mathbf{x}_i$
and $\boldsymbol{\sigma}^{(c)\,2}$ are the mean and variance of feature
vectors of class $c$. The original statistics are computed once and detached.
The variance weight 0.1 is set to prevent overshadowing the mean-matching term.

**Important distinction.** This loss matches statistics of *raw features*
directly. In contrast to the embedding matching used in GCond family (which
requires a GCN forward pass), $\mathcal{L}_{\mathrm{dm}}$ does **not depend on
any GNN backbone**; condensation is therefore not biased toward a particular
downstream architecture.

### 3.5.2 Laplacian Power-Moment Matching $\mathcal{L}_{\mathrm{spec}}$

Match the spectral characteristics of the condensed subgraph to those of the
original subgraph, but without recomputing eigendecomposition every epoch.
Instead, we use **Laplacian power moments**:

$$
\mathcal{L}_{\mathrm{spec}}
= \tilde{m}\!\left(\frac{\mathrm{Tr}(\mathbf{L}_{\mathrm{syn}}^2)}{n_s},\, \frac{\mathrm{Tr}(\mathbf{L}_{\mathrm{orig}}^2)}{n_s}\right)
+ 0.5\,\tilde{m}\!\left(\frac{\mathrm{Tr}(\mathbf{L}_{\mathrm{syn}}^3)}{n_s},\, \frac{\mathrm{Tr}(\mathbf{L}_{\mathrm{orig}}^3)}{n_s}\right)
+ 0.3\,\tilde{m}\!\left(\frac{\|\mathbf{L}_{\mathrm{syn}}\|_F}{n_s},\, \frac{\|\mathbf{L}_{\mathrm{orig}}\|_F}{n_s}\right)
$$

where $\tilde{m}(a, b) = \mathrm{MSE}(a/s, b/s)$ with $s = \max(|a|, |b|, 1)$
is a scale-normalized MSE preventing dataset-dependent magnitude differences
from dominating the gradient.

**Equivalence to eigenvalue matching.** By Newton's identity,
$\mathrm{Tr}(\mathbf{L}^k) = \sum_{i=1}^{n_s} \lambda_i^k$ is the $k$-th
power-sum of the spectrum, and $K$ such power-sums are in 1-to-1 correspondence
with the elementary symmetric polynomials of the $K$ eigenvalues. Thus
matching $\mathrm{Tr}(\mathbf{L}^k)$ is *information-theoretically equivalent*
to matching the eigenvalues themselves, while eliminating per-epoch
eigendecomposition (Proposition 2 below).

**Connection to heterophily.** $\mathrm{Tr}(\mathbf{L}^3)$ is an odd-power
moment that captures the sign asymmetry of the spectrum. This corresponds to
the asymmetry of the high-frequency band ($\lambda > 1$), the very signature
of heterophily graphs. The second term (weight 0.5) is therefore the principal
pathway by which heterophily is preserved.

**Implementation stabilization** (§19 fixes). Because the raw adjacency may
take signed values, we use $D_{ii} = \sum_j |A_{ij}|$ for the degree, and
clamp $D_{ii}$ from below by $10^{-4}$ to prevent $D^{-1/2}$ blowup. Without
these two fixes, $\mathcal{L}_{\mathrm{spec}}$ exploded to $\sim 10^9$ on some
datasets (Actor, Cornell).

### 3.5.3 Heterophily Ratio Matching $\mathcal{L}_{\mathrm{het}}$

We match the most direct definition of heterophily—the **cross-class edge
fraction**—in a differentiable form:

$$
h(\mathcal{G}) = \frac{\sum_{i,j} |A_{ij}|\, \mathbf{1}[y_i \ne y_j]}{\sum_{i,j} |A_{ij}|},
\qquad
\mathcal{L}_{\mathrm{het}} = \big( h(\mathcal{G}_{\mathrm{syn}}) - h(\mathcal{G}_{\mathrm{orig\ sub}}) \big)^2.
$$

This is a single-scalar squared-difference regularizer. Because the
**cross-class edge fraction is the very definition of heterophily**, this
loss directly forces the condensation to retain that quantity. The simplicity
of a single scalar enables transfer across datasets without per-dataset
hyperparameter tuning.

### 3.5.4 Variants of the Learning Objective (Loss Combos)

The ablation in Chapter 4 compares four configurations. All four perform the
same 1,000-epoch gradient loop and differ only in loss weighting.

| Variant | $\lambda_{\mathrm{spec}}$ | $\lambda_{\mathrm{het}}$ | Description |
|---|:--:|:--:|---|
| `dm_only` | 0 | 0 | Activate only feature-moment matching ($\mathcal{L}_{\mathrm{dm}}$). |
| `het_only` | 0 | 1 | Activate $\mathcal{L}_{\mathrm{dm}} + \mathcal{L}_{\mathrm{het}}$. |
| `spec_only` | 1 | 0 | Activate $\mathcal{L}_{\mathrm{dm}} + \mathcal{L}_{\mathrm{spec}}$. |
| `spec_het` | 1 | 1 | Activate all three losses (full HetGC). |

These four variants isolate the contributions of (i) feature statistics alone,
(ii) plus heterophily-ratio matching, (iii) plus spectral power-moment matching,
and (iv) the combination of both spectral terms. The comparison in §4.5
simultaneously demonstrates the method's component contribution under strong
heterophily (Actor) and its consistency under homophily (Cora).

### 3.5.5 Theoretical Justification

Two design choices of HetGC—the use of an induced subgraph and the
trace-power form of spectral matching—are naturally justified by standard
linear-algebra results, summarized as the following two propositions.

**Proposition 1 (Principal-Submatrix Interlacing).** Let
$\mathbf{L} \in \mathbb{R}^{N \times N}$ be the normalized Laplacian of the
original graph and $\mathbf{L}_{V_s}=\mathbf{L}[V_s,V_s]\in\mathbb{R}^{n_s\times n_s}$
its principal submatrix. Order the eigenvalues ascendingly as
$\lambda_1 \le \cdots \le \lambda_N$ and $\mu_1 \le \cdots \le \mu_{n_s}$.
Then by Cauchy's interlacing theorem,

$$
\lambda_i \;\le\; \mu_i \;\le\; \lambda_{i + (N - n_s)}, \qquad i = 1, \dots, n_s.
$$

Hence, in the principal-submatrix view, the selected-node spectrum is
structurally bounded by the parent spectrum. This provides a non-arbitrary
spectral prior for node selection.

Importantly, the Laplacian actually used in condensation is the
**re-normalized induced-subgraph Laplacian** built from
$\mathbf{A}_{\mathrm{sub}}=\mathbf{A}[V_s,V_s]$. Since re-normalization changes
degrees after edge truncation, interlacing is not required to hold exactly for
that final operator. We therefore treat Proposition 1 as an initialization
constraint and use $\mathcal{L}_{\mathrm{spec}}$ to correct the residual
post-condensation mismatch.

**Proposition 2 (Power-Sum Spectral Equivalence).** For a symmetric
$\mathbf{L}$, $\mathrm{Tr}(\mathbf{L}^k) = \sum_{i=1}^{n} \lambda_i^k$ is the
$k$-th power-sum of the spectrum. By Newton's identities, the set of
power-sums $\{p_k = \mathrm{Tr}(\mathbf{L}^k)\}_{k=1}^{n}$ and the set of
elementary symmetric polynomials $\{e_k(\boldsymbol{\lambda})\}_{k=1}^{n}$ are
in 1-to-1 correspondence via the recursion

$$
k\, e_k = \sum_{j=1}^{k} (-1)^{j-1}\, e_{k-j}\, p_j, \qquad k = 1, 2, \dots, n.
$$

Therefore matching $\mathrm{Tr}(\mathbf{L}^2), \mathrm{Tr}(\mathbf{L}^3)$ in
$\mathcal{L}_{\mathrm{spec}}$ is **information-theoretically equivalent to
matching the eigenvalues themselves**, while admitting per-epoch backprop via
matrix multiplication only—a substantial computational advantage
($O(N^3) \to O(n_s^2 F)$).

These two propositions are referenced in Chapter 5 to argue that HetGC's
design choices are not arbitrary. Figure 4 (Chapter 4) then reports the
post-condensation spectral outcome directly (Orig vs HetGC vs GCond), showing
that HetGC preserves high-frequency structure better than the GCond baseline.

---

## 3.6 Student Training and Evaluation

Once the condensed graph
$\mathcal{G}' = (\mathbf{A}', \tilde{\mathbf{X}}', \mathbf{Y}_{\mathrm{sub}})$
is obtained, we train a GPRGNN (Chien et al., 2021; hidden 256, $K=10$,
lr 0.01, weight decay $5 \times 10^{-4}$) for 3,000 epochs with cross-entropy.
GPRGNN's learnable propagation coefficients $\gamma_k$ automatically choose
between low-pass and high-pass filters depending on homophily / heterophily,
making it a dataset-agnostic evaluator.

The student is **evaluated on the test split of the original graph**, so
test-time inputs use the original structure. This setup follows the standard
"train on condensed, evaluate on original" protocol of GCond and other GC
methods.

In Chapter 4 Table 5 we report results under the same setup but with a GCN
student, and in §4.6a additionally with an APPNP student, to analyze the
effect of the evaluator backbone.

---

## 3.7 Full Training Algorithm

```
Input : G = (A, X, Y), compression ratio r ∈ (0, 1]
Output: G' = (A', X~', Y_sub)

# Stage 1 — Spectral Node Selection
n_s   <- max(ceil(r * N), 3C, 10)
L     <- I - D^(-1/2) A D^(-1/2)
U_K, Λ_K <- TruncatedEigh(L, energy retention η = 0.95)
V_s   <- SelectNodes(U_K, Λ_K, n_s, method ∈ {random, spec_imp, spec_het})

# Stage 2 — Real Subgraph Extraction
A_sub, X_sub, Y_sub <- A[V_s, V_s], X[V_s], Y[V_s]

# Stage 3 — Condensation Loss Optimization
Init  X_tilde <- X_sub                    (learnable)
Init  c       <- 1.0-like                 (learnable spectral coeffs)

for epoch = 1 .. 1000:
    A_tilde = sigmoid-weighted spectral reconstruction from (U_K, Λ_K, c)
    L_dm   = class-conditional MSE of (mean, var) between X_tilde and X_sub
    L_spec = scale-normalized MSE on Tr(L^2), Tr(L^3), ||L||_F
    L_het  = (h(A_tilde, Y_sub) - h(A_sub, Y_sub))^2
    L      = L_dm + λ_spec · L_spec + λ_het · L_het
    Adam.step(L)
    track best loss, restore best state

return (A_tilde*, X_tilde*, Y_sub)
```

### 3.7.1 Computational Complexity

The time and space complexities of each stage are summarized below.

| Stage | Time | Space | Note |
|---|---|---|---|
| 1. Eigendecomposition (full eigh) | $O(N^3)$ | $O(N^2)$ | $N \le 5{,}000$, dense Laplacian |
| 1. Eigendecomposition (LOBPCG top-K) | $O(N \cdot K^2 + \tau K^3)$ | $O(N \cdot K)$ | $N > 5{,}000$, $\tau$ = #iterations |
| 2. `random` selection | $O(N)$ | $O(N)$ | trivial |
| 2. `spectral_importance` (power iter, $T_p = 10$) | $O(T_p \cdot \mathrm{nnz}(\mathbf{A}))$ | $O(N)$ | sparse-friendly |
| 2. `spectral_hetero` (cross-class degree) | $O(N^2)$ | $O(N^2)$ | label_diff $\in \mathbb{R}^{N \times N}$—source of OOM on large graphs |
| 3. Loss loop ($T = 1000$ epochs) | $O(T \cdot n_s^2 \cdot F)$ | $O(n_s^2 + n_s F)$ | very fast since $n_s \ll N$ |
| Subgraph extraction (sparse path) | $O(\mathrm{nnz}(\mathbf{A}))$ | $O(\mathrm{nnz}(\mathbf{A}_{\mathrm{sub}}))$ | avoids densification |

**Wall clock**: condensation 2.7–4.4 s, total 6–7.5 s per dataset under the default
config (comp=0.05, 1,000 cond epochs + 3,000 student epochs); see Chapter 4 §4.7
Table 6. The most expensive step
is Stage-1 eigendecomposition; Stage 3, operating on the small condensed
graph, takes only 5–20 s for 1,000 epochs.

**Scalability bottleneck.** Some `spectral_hetero` computations and dense
fallbacks in Stage 2 require $O(N^2)$ memory, causing OOM on Flickr
($N = 89$ K). The mathematical equivalence between the sparse and dense
adjacency paths is verified to 0.000 pp difference across all seeds in §18a
(Appendix B), so Flickr support is achievable by a sparse-only path
implementation (Chapter 6 future work).

---

## 3.8 Distinguishing Features (Tied to Chapter 1 Contributions)

1. **Subgraph-based GC sub-paradigm**. We position HetGC as a specific instance
   of subgraph-based GC, in which $\mathbf{A}'$ is a submatrix of $\mathbf{A}$
   and is therefore free of backbone bias introduced by synthetic adjacency
   matrices.
2. **Real subgraph preservation**. $\mathbf{A}'$ is a submatrix of the original
   adjacency, so the spectral / topological properties of the parent graph
   are inherited (Proposition 1).
3. **Backbone-free distribution matching**. $\mathcal{L}_{\mathrm{dm}}$
   matches per-class statistics of *raw features* directly, with no GNN
   forward pass. The condensation does not commit to any particular backbone.
4. **Heterophily-aware spectral preservation**. Two indicators—the odd-power
   moment $\mathrm{Tr}(\mathbf{L}^3)$ and the cross-class edge fraction
   $h(\mathcal{G})$—explicitly preserve heterophily characteristics.
5. **Evaluator-aware positioning**. The strength of HetGC peaks under
   heterophily-capable evaluators (e.g., GPRGNN) and degrades under GCN
   evaluators by a backbone-mismatch effect; a complete analysis is given in
   Chapter 5.
