# Abstract

## English Version

Graph Neural Networks (GNNs) have achieved remarkable success across diverse
node classification tasks, leveraging both structural and feature information
through neighborhood aggregation. However, training GNNs on large-scale
real-world graphs remains computationally expensive, motivating
**Graph Condensation (GC)** as a principled solution. Recent GC methods have
demonstrated strong results on standard benchmarks such as Cora and Citeseer.
However, these methods implicitly assume homophily and generate synthetic node
features through a GCN backbone, biasing the condensed graph toward low-pass
propagation. Consequently, when applied to heterophily graphs—where neighboring
nodes frequently belong to different classes—these methods fail to preserve the
high-frequency structural signals essential for accurate prediction, leaving
heterophily-aware graph condensation largely unexplored.

To address these limitations, we propose **HetGC**, a heterophily-aware graph
condensation framework that departs from the synthetic-feature paradigm. HetGC
selects representative nodes via spectral importance, extracts the **real
subgraph** (preserving original edges and features), and optimizes a
heterophily-aware objective composed of three terms:
$\mathcal{L} = \mathcal{L}_{\text{dm}} + \lambda_{\text{spec}}\mathcal{L}_{\text{spec}} + \lambda_{\text{het}}\mathcal{L}_{\text{het}}$,
where (i) $\mathcal{L}_{\text{dm}}$ enforces class-conditional first- and
second-moment matching directly on raw features (no GNN forward), (ii)
$\mathcal{L}_{\text{spec}}$ matches Laplacian power moments
$\text{Tr}(\mathbf{L}^2), \text{Tr}(\mathbf{L}^3), \|\mathbf{L}\|_F$ — with the
odd-order $\text{Tr}(\mathbf{L}^3)$ capturing high-frequency asymmetry, and
(iii) $\mathcal{L}_{\text{het}}$ preserves the cross-class edge fraction that
defines heterophily.

Across 6 benchmark datasets (cora, citeseer, squirrel, chameleon, actor,
wisconsin) and 3 compression ratios under a heterophily-capable evaluator
(GPRGNN), HetGC outperforms the strongest baseline by **+17.47 pp on average,
winning all 18 dataset–compression combinations**, with up to +31.2 pp on
Wisconsin. A focused ablation on the most challenging heterophily dataset
(Actor) further confirms that
$\mathcal{L}_{\text{spec}} + \mathcal{L}_{\text{het}}$ contributes an
additional +3–10 pp over distribution matching alone, while remaining neutral
on homophily graphs. We believe HetGC establishes a strong empirical foundation
for heterophily-aware graph condensation, opening new research directions
beyond the homophily assumption.

**Keywords**: Graph Condensation, Heterophily, Spectral Graph Theory,
Subgraph Preservation, GPRGNN

---

## 한국어 버전

그래프 신경망(GNN)은 인접 정보 aggregation 을 통해 구조와 특징을 동시에 활용
하여 다양한 노드 분류 과제에서 뛰어난 성능을 보여왔다. 그러나 대규모 그래프에서
의 학습 비용은 여전히 막대하여, 이를 해결하기 위한 그래프 압축(Graph
Condensation, GC) 연구가 활발하다. 최근 GC 방법들은 Cora·Citeseer 같은 표준
벤치마크에서 강한 성능을 보고하지만, 대부분 GCN 기반 inner-loop 로 합성 노드
특징을 생성하기 때문에 (i) homophily 가정에 강하게 의존하고 (ii) 생성된 표현이
저주파(low-pass) propagation 에 편향된다. 그 결과 인접 노드의 클래스가 자주
다른 **이질성(heterophily) 그래프** 에서는 분류에 핵심적인 고주파 구조 신호를
보존하지 못하여 성능이 급격히 저하되며, 이질성 그래프를 대상으로 하는 GC 연구는
아직 거의 다뤄지지 않았다.

본 논문은 이러한 한계를 극복하기 위해 **HetGC**(Heterophily-aware Graph
Condensation) 프레임워크를 제안한다. HetGC 는 (1) spectral importance 기준으로
대표 노드를 선택한 뒤, (2) **합성 인접행렬을 만들지 않고 원본의 induced
subgraph 를 그대로 보존**하며, (3) 다음 세 항으로 구성된 이질성 인지 손실을
최적화한다.

$$
\mathcal{L} \;=\; \mathcal{L}_{\text{dm}} \;+\; \lambda_{\text{spec}}\,\mathcal{L}_{\text{spec}} \;+\; \lambda_{\text{het}}\,\mathcal{L}_{\text{het}}
$$

여기서 $\mathcal{L}_{\text{dm}}$ 은 raw feature 에 대한 클래스 조건부 평균·분산
정합 (GNN forward 없음), $\mathcal{L}_{\text{spec}}$ 은 정규화 Laplacian 의
power moment $\text{Tr}(\mathbf{L}^2), \text{Tr}(\mathbf{L}^3), \|\mathbf{L}\|_F$
를 정합하는 손실 (odd-power 항 $\text{Tr}(\mathbf{L}^3)$ 이 고주파 비대칭성 capture),
$\mathcal{L}_{\text{het}}$ 은 cross-class edge 비율 $h(\mathcal{G})$ 의 차이를
정합하는 손실이다.

6 개 벤치마크(cora, citeseer, squirrel, chameleon, actor, wisconsin) × 3 압축률
실험에서, 이질성 친화 evaluator(GPRGNN) 기준 HetGC 는 **18 / 18 (dataset ×
압축률) 조합 모두에서 최강 baseline 을 평균 +17.47 pp 격차로 능가**하였으며,
Wisconsin 에서 최대 +31.2 pp 의 향상을 달성하였다. 가장 어려운 이질성 dataset
인 Actor 에 대한 ablation 은 $\mathcal{L}_{\text{spec}} + \mathcal{L}_{\text{het}}$
가 distribution matching 단독 대비 **추가 +3 ~ +10 pp 의 일관된 이득** 을 제공
하면서도 homophily 그래프에서는 neutral 함을 확인하여, 본 method 의 정합성과
component 기여도를 동시에 입증한다. HetGC 는 이질성 인지 그래프 압축을 위한
견고한 경험적 토대를 제공하며, homophily 가정을 넘어선 새로운 연구 방향을 제시
한다.

**키워드**: Graph Condensation, Heterophily, Spectral Graph Theory,
Subgraph Preservation, GPRGNN
