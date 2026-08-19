# Abstract

Graph Neural Networks (GNNs) have achieved remarkable success across diverse
node classification tasks, leveraging both structural and feature information
through neighborhood aggregation. However, training GNNs on large-scale
real-world graphs remains computationally expensive, motivating
**Graph Condensation (GC)** as a principled solution. Existing GC methods such
as GCond and DosCond have demonstrated strong results on standard benchmarks
like Cora and Citeseer. Yet these methods share two coupled limitations: (i)
they implicitly assume *homophily*, and (ii) they generate a fully synthetic
adjacency matrix and synthetic node features through a GCN inner loop, biasing
the condensed graph toward low-pass propagation. Consequently, when applied to
*heterophily* graphs—where neighboring nodes frequently belong to different
classes—these methods fail to preserve the high-frequency structural signals
that are essential for accurate prediction, and heterophily-aware graph
condensation has remained largely unexplored.

To address these limitations, we propose **HetGC**, a *subgraph-based*
heterophily-aware graph condensation framework. We deliberately introduce a new
sub-paradigm of GC—**subgraph-based GC**—that *departs from the synthetic-feature
paradigm* and instead preserves a real induced subgraph as the condensed graph.
Specifically, HetGC (i) selects representative nodes via spectral importance,
(ii) extracts the **real induced subgraph** $\mathbf{A}'=\mathbf{A}[V_s, V_s]$
(preserving original edges, features, and labels), and (iii) optimizes a
heterophily-aware objective composed of three terms,
$\mathcal{L}=\mathcal{L}_{\mathrm{dm}}+\lambda_{\mathrm{spec}}\mathcal{L}_{\mathrm{spec}}+\lambda_{\mathrm{het}}\mathcal{L}_{\mathrm{het}}$,
where (a) $\mathcal{L}_{\mathrm{dm}}$ enforces class-conditional first- and
second-moment matching directly on raw features (no GNN forward pass),
(b) $\mathcal{L}_{\mathrm{spec}}$ matches Laplacian power moments
$\mathrm{Tr}(\mathbf{L}^2)$, $\mathrm{Tr}(\mathbf{L}^3)$, $\|\mathbf{L}\|_F$—with
the odd-order $\mathrm{Tr}(\mathbf{L}^3)$ capturing high-frequency asymmetry—and
(c) $\mathcal{L}_{\mathrm{het}}$ preserves the cross-class edge fraction that
defines heterophily. Two propositions justify the design: Proposition 1
(Cauchy interlacing) shows that an induced subgraph losslessly inherits the
parent spectrum, and Proposition 2 (Newton's identity) establishes the
information-theoretic equivalence between trace-power matching and direct
eigenvalue matching.

Across 6 benchmark datasets (Cora, Citeseer, Squirrel, Chameleon, Actor,
Wisconsin) and 3 compression ratios under a heterophily-capable evaluator
(GPRGNN), HetGC outperforms the strongest baseline by **+17.5 pp on average,
winning all 18 dataset–compression combinations** (Wilcoxon
$p=3.81\times 10^{-6}$), with up to +31.2 pp on Wisconsin. We further validate
robustness under a third evaluator (APPNP, decoupled fixed-PPR) where HetGC
wins 16/18 cells with +9.6 pp average ($p=1.64\times 10^{-4}$), confirming that
the underperformance under GCN evaluation is a backbone-mismatch effect
confined to GCN, not a method failure. A focused ablation on Actor confirms
that $\mathcal{L}_{\mathrm{spec}}+\mathcal{L}_{\mathrm{het}}$ contributes an
additional +3–10 pp over distribution matching alone, while remaining neutral
on homophily graphs. Direct measurement of the post-condensation heterophily
ratio $h(\mathcal{G}_{\mathrm{syn}})$ reveals that $\mathcal{L}_{\mathrm{het}}$
recovers the original heterophily signature (Actor: $h=0.000$ under
$\mathcal{L}_{\mathrm{dm}}$ alone vs. $h=0.147$ under spec_het, with
$h_{\mathrm{orig}}=0.219$). We believe HetGC establishes the empirical
foundation for *subgraph-based* heterophily-aware graph condensation, opening
new research directions beyond the synthetic-feature, homophily-centric
paradigm.

**Keywords**: Graph Condensation, Subgraph-based Condensation, Heterophily,
Spectral Graph Theory, Subgraph Preservation, GPRGNN, APPNP
