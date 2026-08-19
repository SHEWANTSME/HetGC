# Chapter 2. 배경 지식 및 관련 연구 (Background & Related Work)

본 장은 HetGC 의 이해와 위치 설정에 필요한 세 영역을 정리한다. §2.1 그래프
신경망의 분류와 heterophily 그래프에서의 한계, §2.2 그래프 축소 (graph reduction)
의 큰 분류 및 그래프 압축 (graph condensation, GC) 의 계보, §2.3 본 연구가 사용하는
spectral graph theory 의 핵심 도구. 마지막 §2.4 에서 HetGC 가 기존 GC 연구와 갖는
차별점과 동시대 연구 (GCRD, TPAMI 2026) 와의 관계를 명시한다.

---

## 2.1 그래프 신경망 (Graph Neural Networks)

### 2.1.1 Message-Passing GNN

대부분의 그래프 신경망은 **message-passing** 패러다임을 따른다. 각 노드의 표현은
이웃 노드들의 표현을 aggregate 하여 갱신된다.

$$
\mathbf{H}^{(l+1)} = \sigma\!\left(\hat{\mathbf{A}}\, \mathbf{H}^{(l)} \mathbf{W}^{(l)}\right),
\qquad \hat{\mathbf{A}} = \mathbf{D}^{-1/2}(\mathbf{A} + \mathbf{I})\mathbf{D}^{-1/2}
$$

대표적 모델로 GCN (Kipf & Welling, 2017), GAT (Veličković et al., 2018), GraphSAGE
(Hamilton et al., 2017) 가 있다. 이들의 공통적 가정은 **homophily** — 이웃 노드가
같은 클래스에 속할 확률이 높다는 것이다. 이 가정이 깨지는 heterophily 그래프에서는
이웃의 정보를 평균화하는 low-pass smoothing 이 클래스 정보를 오히려 흐릿하게 만든다.

### 2.1.2 Spectral GNN

GNN 은 spectral filter 의 관점에서 해석할 수 있다. 정규화 Laplacian
$\mathbf{L} = \mathbf{I} - \hat{\mathbf{A}}$ 의 eigendecomposition $\mathbf{L} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\top}$
에 대해, GNN 한 층의 propagation 은 다음과 같은 spectral filter 적용으로 표현된다.

$$
\mathbf{H}^{(l+1)} = \mathbf{U} g(\boldsymbol{\Lambda}) \mathbf{U}^{\top} \mathbf{H}^{(l)} \mathbf{W}
$$

여기서 $g(\lambda)$ 가 filter 함수이다. GCN 은 $g(\lambda) = 1 - \lambda$ 의 fixed
low-pass filter 이고, ChebNet (Defferrard et al., 2016) 은 Chebyshev polynomial 을,
BernNet (He et al., 2021) 은 Bernstein polynomial 을 사용해 학습 가능한 filter 를
구성한다.

### 2.1.3 Heterophily-Aware GNN

Heterophily 그래프에서는 high-frequency band ($\lambda > 1$) 의 정보가 클래스 구별에
중요하다. 이를 활용하는 대표적 방법:

- **GPRGNN** (Chien et al., 2021): Generalized PageRank propagation 과 학습 가능한
  weight $\gamma_k$ 로 low-pass / high-pass / band-pass filter 를 자동 선택.
  $\mathbf{Z} = \sum_{k=0}^{K} \gamma_k \hat{\mathbf{A}}^k \mathrm{MLP}(\mathbf{X})$
- **H2GCN** (Zhu et al., 2020): ego-feature 와 neighbor 정보를 분리하여 다단 hop
  neighbor 를 별도로 활용.
- **FAGCN** (Bo et al., 2021): 학습 가능한 edge attention 으로 low-pass / high-pass
  신호를 균형 있게 결합.
- **ACM-GCN** (Luan et al., 2022): channel-wise mixing 으로 homophily / heterophily
  channel 분리.

### 2.1.4 Decoupled Architecture

별개로, **decoupled** 패러다임 (Klicpera et al., 2019; Wu et al., 2019) 은 feature
transformation 과 propagation 을 분리한다.

$$
\mathbf{Z} = \mathrm{Prop}(\mathrm{MLP}(\mathbf{X}), \mathbf{A})
$$

대표 모델 **APPNP** (Klicpera et al., 2019) 는 다음 propagation 을 사용한다.

$$
\mathbf{H}^{(k+1)} = (1 - \alpha)\hat{\mathbf{A}} \mathbf{H}^{(k)} + \alpha \mathbf{H}^{(0)}, \quad \mathbf{H}^{(0)} = \mathrm{MLP}(\mathbf{X})
$$

이는 fixed PPR (Personalized PageRank) propagation 으로 low-pass dominant 이지만
identity skip $\alpha \mathbf{H}^{(0)}$ 가 over-smoothing 을 회피한다. APPNP 는
**heterophily-aware 가 아니다** (high-frequency 를 강조하지 않음). 그러나 GCN 과
architecture family 가 다르므로 (decoupled vs coupled, identity skip 유무), GCN
기반 method 의 결과물을 평가할 때 별도의 backbone family 로 작용한다 (Chapter 4
§4.6a 의 cross-evaluator 분석에서 활용).

### 2.1.5 Heterophily 정의

본 연구는 edge-level cross-class fraction 을 사용한다.

$$
h(\mathcal{G}) = \frac{|\{(i,j) \in E : y_i \ne y_j\}|}{|E|}, \qquad H(\mathcal{G}) = 1 - h(\mathcal{G})
$$

$H \ge 0.5$ 이면 homophily, $H < 0.5$ 이면 heterophily. 노드 단위 정의 (Pei et al.,
2020) 등 다른 변형이 있으나, edge-level 정의가 손실 함수 $\mathcal{L}_{\text{het}}$
의 직접적 대상이 되므로 본 논문 전반에서 일관되게 사용한다.

---

## 2.2 그래프 축소 (Graph Reduction)

대규모 그래프에서의 학습 비용을 줄이기 위한 그래프 축소는 크게 네 분류로 나뉜다.

| 분류 | 핵심 아이디어 | 대표 method | 압축률 한계 |
|---|---|---|---|
| **Coreset Selection** | 일부 노드 부분집합 추출 | Random, Herding, K-Center | 노드 수의 비례 축소 |
| **Sparsification** | 노드 그대로, edge 일부만 유지 | spectral sparsification, edge dropout | 노드 수 보존 |
| **Coarsening / Summarization** | 노드 cluster 병합 | METIS, Loukas (2019) | 압축률 제한적 |
| **Graph Condensation** | 작은 합성 그래프 학습 | GCond, DosCond, DM | **임의 압축률 가능** |

본 연구의 대상인 **graph condensation** 은 가장 압축률이 자유롭고 (1% 이하 가능)
정확도 보존이 우수하다고 알려져 있다. 다만 합성 노드 feature 와 인접행렬을 학습
하는 과정에서 inner-loop GNN (대부분 GCN) 의 가정이 결과물에 spillover 되는 문제가
존재한다 — 본 연구가 다루는 핵심 문제이다.

### 2.2.1 Graph Condensation 계보

**(1) Coreset baseline (학습 무관)**

- **Random sampling**: 클래스 비례 균일 샘플링.
- **Herding** (Welling, 2009): 각 클래스 평균과 선택 subset 평균의 오차를 최소화
  하는 greedy algorithm.
- **K-Center** (Sener & Savarese, 2018): geometric coverage 를 maximize 하는 noun
  selection.

**(2) Gradient-Matching 기반 GC**

- **GCond** (Jin et al., 2022, KDD): bi-level optimization 으로 합성 그래프에서
  GCN gradient 가 원본 그래프의 GCN gradient 와 일치하도록 학습. 합성 인접행렬
  $\mathbf{A}'$ 와 노드 feature $\mathbf{X}'$ 모두 학습 가능. 표준 benchmark 에서
  강력한 성능 달성.
- **DosCond** (Jin et al., 2023): GCond 의 one-step gradient matching 변형. 더
  빠르고 안정적. 본 연구의 baseline 중 하나.
- **SFGC** (Zheng et al., 2024): structure-free GC, 노드 feature 만 학습하고 edge
  은 nearest-neighbor 로 사후 구성.

**(3) Distribution Matching 기반 GC**

- **DM** (Zhao et al., 2023): 합성 그래프의 representation 분포가 원본 그래프와
  일치하도록 학습. gradient matching 보다 단순하고 빠름.
- **GCDM** (Liu et al., 2022): condensed graph 의 distribution matching 을 layer-wise
  로 수행.

**(4) Spectral 기반 GC**

- **GDEM** (Liu et al., 2024): graph spectrum decomposition 으로 eigenbasis 를
  보존하는 합성 그래프 학습. 본 연구와 가장 가까운 spectral 접근.
- **SimGC** (Tan et al., 2024): structure 와 feature 를 simultaneous 로 학습. 본
  연구의 baseline 중 하나였으나 final 실험에서 모든 dataset 에서 15 ~ 24 % 의 random
  수준 수렴 실패가 관측되어 분석 대상에서 제외 (Chapter 4 §4.1.4).

**(5) Heterophily-targeted GC** (동시대 연구, §2.4 참조)

- **GCRD** (Chen et al., 2026, TPAMI): adaptive node weighting 과 fine-grained
  subclass distribution matching 으로 heterophilic 노드의 영향을 down-weight.
  본 연구와 동시대에 등장한 가장 직접적 경쟁 work.

---

## 2.3 Spectral Graph Theory 의 핵심 도구

본 연구의 method 와 분석에서 사용되는 spectral 도구를 정리한다.

### 2.3.1 정규화 Laplacian과 Eigendecomposition

무방향 그래프 $\mathcal{G} = (V, E, \mathbf{A})$ 의 정규화 Laplacian:

$$
\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}, \quad \mathbf{L} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\top}
$$

여기서 eigenvalue $0 = \lambda_1 \le \lambda_2 \le \cdots \le \lambda_N \le 2$.

- **Low-frequency band** ($\lambda \approx 0$): smooth 한 신호 (homophily). 같은
  클러스터 내 노드들이 비슷한 값을 갖는 component.
- **High-frequency band** ($\lambda \approx 2$): oscillating 신호 (heterophily).
  인접 노드 사이 큰 차이를 갖는 component.

Heterophily 그래프의 클래스 정보는 high-frequency band 에 집중된다. GCN 의 fixed
filter $g(\lambda) = 1 - \lambda$ 는 high-freq 를 strong attenuate 하므로 heterophily
에서 정보 손실이 발생한다.

### 2.3.2 Cauchy Interlacing 정리

본 연구의 induced subgraph 사용을 정당화하는 핵심 정리이다 (Chapter 3 Proposition 1).

> **정리** (Cauchy interlacing). $\mathbf{M} \in \mathbb{R}^{N \times N}$ 이 대칭
> 행렬이고 $\mathbf{M}_S \in \mathbb{R}^{n_s \times n_s}$ 가 $\mathbf{M}$ 의 principal
> submatrix 일 때, eigenvalue 를 오름차순으로 $\lambda_i, \mu_i$ 라 하면
> $$
> \lambda_i \le \mu_i \le \lambda_{i + (N - n_s)}, \qquad i = 1, \ldots, n_s.
> $$

즉, induced subgraph 의 eigenvalue 는 원본 그래프 eigenvalue 의 정해진 구간 안에
묶여 있어 spectrum 이 lossless 하게 부분 상속된다. 이는 합성 인접행렬
(GCond/DosCond) 이 갖지 못하는 성질이다.

### 2.3.3 Newton 의 항등식과 Power-Sum

본 연구의 $\mathcal{L}_{\text{spec}}$ 은 eigenvalue 를 직접 다루는 대신 trace power
$\text{Tr}(\mathbf{L}^k) = \sum_i \lambda_i^k$ (power-sum) 를 매칭한다.
Newton 의 항등식에 의해 $\{p_k\}_{k=1}^{n}$ 의 집합과 elementary symmetric polynomial
$\{e_k\}_{k=1}^{n}$ 의 집합은 1:1 대응한다.

$$
k\, e_k = \sum_{j=1}^{k} (-1)^{j-1}\, e_{k-j}\, p_j
$$

따라서 trace-power matching 은 eigenvalue 직접 매칭과 정보적으로 등가이며, 매 epoch
eigendecomposition 을 다시 풀 필요 없이 행렬 곱셈만으로 backprop 가능하다는 실용적
이점을 갖는다 (Chapter 3 Proposition 2).

### 2.3.4 Energy Retention

본 연구의 truncated eigendecomposition 에서 채택할 component 수 $K$ 를 결정하는
기준:

$$
K = \min \left\{k : \frac{\sum_{i=1}^{k} \lambda_i^2}{\sum_{i=1}^{N} \lambda_i^2} \ge \eta \right\}, \qquad \eta = 0.95
$$

$\eta = 0.95$ 가 효율과 정보 보존의 합리적 절충점이다 (Chapter 3 §3.3.1).

---

## 2.4 동시대 Heterophily-Targeted GC — GCRD 와 본 연구의 위치

### 2.4.1 GCRD 요약

**GCRD** (Graph Condensation via Homophily Node Refining and Fine-Grained
Distribution Matching, TPAMI 2026) 은 본 연구와 가장 직접적으로 경쟁하는 동시대
work 이다. 핵심 아이디어:

- **Homophily Node Refining**: adaptive node weighting $w_i$ 를 학습하여 heterophilic
  노드의 영향을 down-weight, homophilic 노드를 emphasize.
- **Fine-grained Class Distribution Matching**: K-Center 로 subclass prototype
  추출 → class centroid $\mu_c$ 와 prototype 간 standardized distance 정합.
- **Synthetic graph 구조**: $\mathbf{A}' = \sum_k (1-\lambda_k) \mathbf{u}'_k \mathbf{u}'_k^{\top}$
  (eigenbasis-based reconstruction, GDEM 차용).
- **Loss 구성** (5 항): $\mathcal{L}_e + \mathcal{L}_w + \mathcal{L}_c + \mathcal{L}_{\text{sub}} + \mathcal{L}_{\text{smo}}$.
- **이론적 보장**: Theorem 1 (label-irrelevant info elimination), Theorem 2 (decision
  boundary margin upper bound).

### 2.4.2 GCRD 와 HetGC 의 핵심 차이

| 측면 | GCRD (TPAMI 2026) | **HetGC (본 연구)** |
|---|---|---|
| Heterophily 처리 전략 | adaptive node reweighting (heterophilic 노드 weight↓) | spectral node selection + scalar heterophily ratio loss |
| Synthetic adjacency | $\mathbf{A}' = \sum_k (1-\lambda_k) \mathbf{u}'_k \mathbf{u}'_k^{\top}$ (eigenbasis 합성) | $\mathbf{A}' = \mathbf{A}[V_s, V_s]$ (real induced subgraph) |
| Class distribution matching | fine-grained subclass prototype distance | class-conditional first/second-moment (mean + variance) on raw features |
| Spectral 처리 | eigenbasis matching (GDEM 차용) | Laplacian power moment $\text{Tr}(\mathbf{L}^k)$ matching |
| Heterophily benchmark 수 | **Squirrel 1 개** | **Squirrel + Chameleon + Actor + Wisconsin (4 개)** |
| Squirrel split | transductive 130 / 130 / 4941 (homophily-style) | geom-gcn split 0 (60 / 20 / 20 %) |
| 메인 evaluator | GCN | GPRGNN (heterophily-capable) + APPNP (decoupled) + GCN (sensitivity) |
| 이론 보장 | Theorem 1 + 2 | Proposition 1 (Cauchy interlacing) + Proposition 2 (Newton 항등식) |
| 코드 공개 | 미공개 (2026-04 시점) | 본 논문 공개 예정 |

### 2.4.3 본 연구의 위치

GCRD 와 HetGC 는 같은 문제 (heterophily-aware graph condensation) 를 다루지만 **본질적
으로 다른 패러다임** 을 제안한다.

- GCRD: **synthetic adjacency** 를 spectral basis 로 합성하면서 heterophilic 노드를
  reweighting 으로 완화. 합성 그래프 패러다임을 유지.
- HetGC: **synthetic adjacency 를 만들지 않고** 원본의 induced subgraph 를 그대로
  보존. heterophily 정보를 합성 과정에서 잃지 않음.

또한 evaluation scope 면에서 차이가 있다.

- GCRD 는 heterophily 검증을 squirrel 1 개에 한정하며, 그마저 transductive 130-train
  의 homophily-style split 을 사용한다. 이는 reviewer 가 "정말로 heterophily 환경
  에서 검증되었나?" 라고 질문할 여지를 남긴다.
- HetGC 는 4 개 heterophily dataset 의 표준 split (geom-gcn) 을 사용하여 hetero
  특성이 강한 환경에서 직접 검증한다.

직접적 실험 비교는 두 가지 이유로 본 논문에서 수행하지 않았다. (i) GCRD 의 source
code 가 미공개로 reproducibility 가 보장되지 않는다. (ii) Squirrel 의 split 차이로
paper-reported 숫자를 직접 비교할 수 없다. 본 두 method 는 같은 동기를 다른 패러다임
으로 다루는 **independent contributions** 으로 보는 것이 적절하며, 향후 conference
extension 에서 직접 비교를 수행할 계획이다.

---

## 2.5 본 장의 요약

본 장은 다음을 정리하였다.

1. **GNN 분류**: message-passing (GCN, GAT 등) vs spectral (ChebNet, GPRGNN) vs
   decoupled (APPNP, SGC) — 세 분류는 architecture family 가 다르며 condensation
   결과물의 활용성이 달라진다.
2. **Heterophily-aware GNN**: GPRGNN, H2GCN, FAGCN 등이 high-frequency 신호를 활용
   하여 heterophily 그래프에서 강하다.
3. **Graph Reduction**: coreset / sparsification / coarsening / **condensation**
   네 분류 중 condensation 이 가장 자유로운 압축률을 제공한다.
4. **GC 계보**: gradient-matching (GCond, DosCond), distribution-matching (DM,
   GCDM), spectral (GDEM, GCRD) 등이 존재하며 모두 GCN inner-loop 에 의존한다.
5. **Spectral 도구**: 정규화 Laplacian, Cauchy interlacing, Newton 항등식 — 본 연구
   의 method 정합성과 이론적 정당화의 핵심 도구.
6. **GCRD 와의 위치**: 같은 문제, 다른 패러다임 — synthetic adjacency 합성 vs real
   subgraph 보존. HetGC 는 hetero benchmark 4 개 + 표준 split + 다양한 evaluator
   에서 검증되어 evaluation scope 가 더 광범위하다.

다음 Chapter 3 에서는 이 배경 위에 HetGC 의 구체적 method 를 정의한다.
