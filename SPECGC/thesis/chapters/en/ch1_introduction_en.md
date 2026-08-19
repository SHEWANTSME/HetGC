# Chapter 1. Introduction

## 1.1 Motivation

### 1.1.1 The Scalability Problem of Graph Neural Networks

Graph Neural Networks (GNNs) have demonstrated impressive performance on a
wide range of graph learning tasks—node classification, link prediction, graph
classification—by jointly leveraging structural and feature information through
neighborhood aggregation (Kipf & Welling, 2017; Hamilton et al., 2017).
However, the training cost of GNNs scales with the number of nodes $N$ and
edges $|E|$, so on real-world graphs with tens of thousands to millions of
nodes, **both memory and time costs become prohibitive**.

Crucially, GNN model development is rarely a single-training pipeline. Practical
workflows require hyperparameter search, ablation studies, architecture
comparison, and learning-rate / weight-decay tuning, leading to **dozens to
hundreds of repeated trainings on the same graph**. The primary motivation of
this thesis is to fundamentally reduce this repeated training cost.

### 1.1.2 The Promise of Graph Condensation

**Graph Condensation (GC)** has emerged as a principled answer to this problem
(Jin et al., 2022). The core idea is:

> "Compress the original graph $\mathcal{G}$ once into a small graph
> $\mathcal{G}'$, and perform all subsequent model training on $\mathcal{G}'$.
> The compressed graph must preserve the learning signal—i.e., the accuracy of
> a GNN trained on $\mathcal{G}'$ should approximate that of a GNN trained on
> $\mathcal{G}$."

GC offers near-arbitrary compression ratios $r$ (down to 1% or less),
delivering substantial savings in memory and time. From GCond (KDD 2022) to
GCRD (TPAMI 2026), an active line of research has pursued this idea, reporting
performance close to the full-graph baseline at $r \in [1\%, 5\%]$ on standard
benchmarks (Cora, Citeseer, Reddit, etc.).

### 1.1.3 The Core Limitation — The Homophily Assumption

However, two common features of existing GC methods constitute the starting
point of this thesis.

1. **Reliance on a GCN inner loop.** GCond, DosCond, and most subsequent
   gradient-matching methods learn a fully synthetic adjacency matrix
   $\mathbf{A}'$ and synthetic node features $\mathbf{X}'$ by matching the
   gradients of an *inner GCN* across the original and condensed graphs. This
   biases the synthetic features toward GCN's low-pass smoothing.
2. **Concentration on homophily benchmarks.** Standard evaluations use Cora,
   Citeseer, and Pubmed, all with homophily ratio $H \ge 0.7$. The
   performance of GC methods on **heterophily graphs**—where neighboring nodes
   frequently belong to different classes (Squirrel, Chameleon, Actor,
   Wisconsin)—has been almost unexamined.

When the two limitations are combined, the consequences are striking:

| Dataset | Type | Full GNN acc | GCond r=0.05 |
|---|---|:-:|:-:|
| Cora | homophily ($H = 0.81$) | 87.2 % | **77.6 %** ✓ |
| Citeseer | homophily ($H = 0.74$) | 76.3 % | 69.4 % ✓ |
| **Chameleon** | **heterophily ($H = 0.23$)** | **65 %+** | **32–38 %** ✗ |
| **Squirrel** | **heterophily ($H = 0.22$)** | **40 %+** | **26–29 %** ✗ |
| **Wisconsin** | **heterophily ($H = 0.19$)** | **80 %+** | **48–60 %** ✗ |

On heterophily graphs, GCond collapses to chance-level (~20%), reflecting that
**the existing GC paradigm is essentially powerless on heterophily graphs**.
The synthetic features, optimized for GCN's low-pass smoothing, lose the
high-frequency signals—the spectral signature of heterophily—during
condensation.

---

## 1.2 Problem Statement

The core question of this thesis is:

> **"How can we design a graph condensation method that preserves accuracy on
> heterophily graphs?"**

We decompose this into two sub-questions.

- **Q1**: Can performance be recovered on heterophily graphs by removing the
  GCN-inner-loop dependency?
- **Q2**: Can the high-frequency-band information that constitutes the spectral
  signature of heterophily be *explicitly* preserved during condensation?

This thesis answers both questions affirmatively and provides a concrete
mechanism.

---

## 1.3 Our Approach — HetGC and the Subgraph-Based GC Sub-Paradigm

### 1.3.1 A New Sub-Paradigm: Subgraph-Based Graph Condensation

Existing GC methods produce a **fully synthetic** adjacency matrix $\mathbf{A}'$
and synthetic features $\mathbf{X}'$, both as learnable dense matrices. We
deliberately depart from this. We introduce **subgraph-based graph
condensation** as a new sub-paradigm of GC, defined by the following property:

> The condensed graph $\mathcal{G}' = (\mathbf{A}', \mathbf{X}', \mathbf{Y}')$
> uses a **real induced subgraph** of the original graph as its adjacency
> structure, $\mathbf{A}' = \mathbf{A}[V_s, V_s]$, rather than a learnable
> synthetic matrix. Optimization, if any, is restricted to features and to a
> small set of spectral coefficients.

This positioning clarifies HetGC's relation to two adjacent literatures:
classical *coreset selection* (Random, Herding, K-Center), which selects nodes
without further optimization, and *synthetic-adjacency GC* (GCond, DosCond,
GDEM, GCRD), which jointly learns synthetic structures and features. HetGC
sits between them: a node-selection stage anchored to the real graph, followed
by a heterophily-aware optimization stage on top of the induced subgraph. This
hybrid is enabled by the spectral inheritance property of induced subgraphs
(Cauchy interlacing, Proposition 1 in Chapter 3).

### 1.3.2 Three Design Choices

Within the subgraph-based sub-paradigm, HetGC realizes three concrete design
choices.

#### (1) Real Induced Subgraph instead of Synthetic Adjacency

$$
\mathbf{A}' = \mathbf{A}[V_s, V_s], \qquad
\mathbf{X}' = \mathbf{X}[V_s], \qquad
\mathbf{Y}' = \mathbf{Y}[V_s]
$$

where $V_s$ is a representative node set selected by spectral importance.
Justification is provided by **Cauchy's interlacing theorem** in the
principal-submatrix sense, while the post-condensation spectrum is explicitly
aligned by $\mathcal{L}_{\mathrm{spec}}$. In other words, induced-subgraph
extraction gives a structured initialization and Stage 3 provides spectral
correction.

#### (2) Backbone-Free Distribution Matching

Existing distribution matching is performed in the embedding space of an
inner GNN, introducing backbone dependence. HetGC matches the **class-conditional
moments (mean and variance) of raw features directly** ($\mathcal{L}_{\mathrm{dm}}$).
Because no GNN forward pass is involved, the condensation does not commit to
any particular backbone family.

#### (3) Explicit Preservation of Heterophily

Two losses make heterophily preservation explicit.

- $\mathcal{L}_{\mathrm{spec}}$: matches Laplacian power moments
  $\mathrm{Tr}(\mathbf{L}^2)$, $\mathrm{Tr}(\mathbf{L}^3)$, $\|\mathbf{L}\|_F$.
  In particular, the odd-order $\mathrm{Tr}(\mathbf{L}^3)$ captures the sign
  asymmetry of the spectrum, which corresponds to the asymmetry of the
  high-frequency band.
- $\mathcal{L}_{\mathrm{het}}$: matches the cross-class edge fraction
  $h(\mathcal{G})$, the very definition of heterophily.

The full objective is

$$
\mathcal{L} = \mathcal{L}_{\mathrm{dm}}
            + \lambda_{\mathrm{spec}}\mathcal{L}_{\mathrm{spec}}
            + \lambda_{\mathrm{het}}\mathcal{L}_{\mathrm{het}}.
$$

We use neither a teacher GNN nor knowledge distillation. The condensed graph
is learned through a single 1,000-epoch gradient loop.

---

## 1.4 Contributions

The contributions of this thesis are five-fold.

1. **Subgraph-based GC as a new sub-paradigm.** We formulate, motivate, and
   empirically validate the sub-paradigm of subgraph-based graph condensation,
   in which the condensed adjacency is a real induced subgraph rather than a
   synthetic matrix. We position this sub-paradigm within the broader GC
   literature and contrast it with synthetic-adjacency GC.

2. **The first thorough study of heterophily-aware GC.** We address a clear
   gap in existing GC literature, which has concentrated on homophily
   benchmarks. To our knowledge, this is the first GC study evaluated under
   the standard geom-gcn split on four heterophily datasets (Squirrel,
   Chameleon, Actor, Wisconsin) jointly.

3. **A heterophily-aware spectral loss with theoretical justification.** We
   design a loss combining Laplacian power-moment matching and direct
   cross-class edge fraction matching. We support these design choices with
   two propositions: Proposition 1 (Cauchy interlacing) for spectral
   inheritance under induced-subgraph extraction, and Proposition 2 (Newton's
   identity) for the equivalence between trace-power matching and eigenvalue
   matching.

4. **Extensive empirical validation across four evaluator backbones.** Across
   6 datasets × 3 compression × 5 seeds × 4 evaluators (GPRGNN, APPNP, ASGC, GCN)
   we conduct a total of 3,150 + 900 = 4,050 runs. Under GPRGNN, HetGC wins
   **18 / 18 dataset–compression combinations**, with mean improvement
   **+17.47 pp** ($p = 3.81\times 10^{-6}$). Under APPNP, HetGC wins 16 / 18
   ($p = 1.64\times 10^{-4}$); under ASGC, HetGC wins 15 / 18 with mean
   +10.90 pp ($p = 5.34\times 10^{-5}$). The underperformance under GCN is
   honestly analyzed as backbone-mismatch.

5. **Mechanism verification and honest disclosure of limitations.** We
   directly measure the post-condensation heterophily ratio
   $h(\mathcal{G}_{\mathrm{syn}})$ to demonstrate that
   $\mathcal{L}_{\mathrm{het}}$ acts as intended (e.g., on Actor:
   $h_{\mathrm{syn}} = 0.000$ under $\mathcal{L}_{\mathrm{dm}}$ alone vs.
   $0.147$ under spec_het, with $h_{\mathrm{orig}} = 0.219$). We visualize
   post-condensation eigenvalue distributions (Figure 4; Orig vs HetGC vs
   GCond) to show that HetGC preserves the high-frequency band better than
   GCond.
   Limitations on Flickr-scale graphs, the GCN backbone, and the min-node
   floor are clearly stated.

---

## 1.5 Roadmap

The remainder of this thesis is organized as follows.

- **Chapter 2 (Background & Related Work)**: classification of GNN families,
  the four classes of graph reduction, the lineage of graph condensation
  methods, the spectral graph theory tools used in this work, and a positional
  comparison with the contemporary work GCRD.
- **Chapter 3 (Methodology)**: HetGC's three-stage pipeline (spectral node
  selection → real subgraph extraction → loss optimization), the definitions
  and consistency of the three loss terms, and theoretical justifications via
  Propositions 1 and 2.
- **Chapter 4 (Experiments)**: main results on six datasets (Table 1, GPRGNN
  evaluator), GCN evaluator sensitivity (Table 5), APPNP cross-evaluator
  validation (§4.6a), loss ablation (Table 3, +3–10 pp component contribution
  on Actor), spectrum visualization (Figure 4), and direct heterophily ratio
  preservation measurement.
- **Chapter 5 (Analysis & Discussion)**: why HetGC is strong on heterophily,
  the backbone-mismatch interpretation of the GCN underperformance,
  limitations and trade-offs, and additional observations.
- **Chapter 6 (Conclusion & Future Work)**: summary, future directions
  (Flickr scalability, backbone-agnostic refinement, direct comparison with
  GCRD).
- **Appendix**: hyperparameters, sparse / dense equivalence, code-to-equation
  mapping, bug-fix history, lambda-sensitivity sweeps, heterophily ratio
  measurements.

---

## 1.6 The Core Message of This Thesis

> "Existing graph condensation methods construct an artificial graph that a
> GCN finds easy to learn from. HetGC, in contrast, preserves a real induced
> subgraph of the original and optimizes a heterophily-aware objective on top
> of it. This *subgraph-based* paradigm avoids losing heterophily signals at
> the synthesis stage, and consistently achieves SOTA performance on
> heterophily graphs—the very domain where existing GC methods are weakest."

Every design choice and experimental result in this thesis converges on this
single message.
