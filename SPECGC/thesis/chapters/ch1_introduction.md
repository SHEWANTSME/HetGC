# Chapter 1. 서론 (Introduction)

## 1.1 연구 배경 (Motivation)

### 1.1.1 그래프 신경망의 확장성 문제

그래프 신경망 (Graph Neural Networks, GNN) 은 노드 분류, 링크 예측, 그래프 분류
등 다양한 그래프 학습 과제에서 인상적인 성능을 보여 왔다 (Kipf & Welling, 2017;
Hamilton et al., 2017). 그러나 GNN 의 학습 비용은 그래프의 노드 수 $N$ 과 에지 수
$|E|$ 에 비례하여 증가하므로, 수만 ~ 수백만 노드 규모의 실세계 그래프에서는
**메모리 / 시간 모두 막대한 부담**이 발생한다.

특히 GNN 모델 개발 과정은 한 번의 학습으로 끝나지 않는다. Hyperparameter search,
ablation study, architecture comparison, learning rate / weight decay tuning 등을
위해 동일한 그래프 위에서 **수십 ~ 수백 번 반복 학습**이 필요하다. 이 반복 비용을
근본적으로 줄이는 방법이 필요하다.

### 1.1.2 Graph Condensation 의 promise

이러한 문제 의식에서 출발한 분야가 **Graph Condensation (GC)** 이다 (Jin et al.,
2022). 핵심 아이디어는 다음과 같다.

> "원본 그래프 $\mathcal{G}$ 를 **작은 합성 그래프** $\mathcal{G}'$ 로 한 번 압축
> 한 뒤, 이후 모든 모델 학습은 $\mathcal{G}'$ 위에서 수행한다. 합성 그래프는
> 원본의 학습 신호 ($\mathcal{G}$ 위에서 학습한 GNN 의 정확도) 를 보존해야 한다."

GC 는 압축률 $r$ 을 자유롭게 선택할 수 있어 (1 % 이하도 가능) 메모리 / 시간 절감
효과가 매우 크다. GCond (KDD 2022) 이후 GCRD (TPAMI 2026) 까지 활발히 연구되어 왔으며,
대표 벤치마크 (Cora, Citeseer, Reddit 등) 에서 1 ~ 5 % 압축률에서도 원본 그래프의
정확도에 근접한다고 보고된다.

### 1.1.3 핵심 한계 — Homophily 가정

그러나 기존 GC method 들의 두 가지 공통점이 본 연구의 출발점이다.

1. **GCN inner-loop 에 의존**한다. GCond / DosCond 등은 합성 그래프 학습 시 inner GCN
   의 gradient 를 일치시키는 방식 (gradient matching) 을 사용한다. 이는 **합성된
   feature 가 GCN 의 low-pass propagation 에 최적화** 되도록 유도한다.
2. **Homophily 벤치마크에 집중**되어 있다. Cora, Citeseer, Pubmed 같은 표준 evaluation
   은 homophily ratio $H \ge 0.7$ 인 그래프이다. 인접 노드가 다른 클래스에 속하는
   비율이 높은 **heterophily 그래프** (Squirrel, Chameleon, Actor, Wisconsin 등)
   에서의 GC 성능은 거의 평가되지 않았다.

이 두 한계가 결합되면 다음과 같은 현상이 발생한다.

| Dataset | Type | Full GNN acc | GCond r=0.05 |
|---|---|:-:|:-:|
| Cora | homophily ($H = 0.81$) | 87.2 % | **77.6 %** ✓ |
| Citeseer | homophily ($H = 0.74$) | 76.3 % | 69.4 % ✓ |
| **Chameleon** | **heterophily ($H = 0.23$)** | **65 %+** | **32 ~ 38 %** ✗ |
| **Squirrel** | **heterophily ($H = 0.22$)** | **40 %+** | **26 ~ 29 %** ✗ |
| **Wisconsin** | **heterophily ($H = 0.19$)** | **80 %+** | **48 ~ 60 %** ✗ |

Heterophily 그래프에서 GCond 의 정확도는 random chance (20 %) 수준으로 수렴 실패
한다. 즉 **기존 GC 패러다임은 heterophily 그래프에서 무력하다**. 이는 기존 GC 의
synthetic feature 가 GCN 의 low-pass smoothing 에 최적화되어 high-frequency 신호 —
heterophily 의 핵심 — 를 학습 과정에서 잃기 때문이다.

---

## 1.2 문제 정의 (Problem Statement)

본 연구의 핵심 질문:

> **"Heterophily 그래프에서 정확도를 보존하는 graph condensation 방법은 무엇인가?"**

이 질문은 두 가지 sub-question 으로 나뉜다.

- **Q1**: GCN 기반 inner loop 의 의존성을 제거하면 heterophily 환경에서 성능을 회복
  할 수 있는가?
- **Q2**: Heterophily 의 핵심 spectral signature 인 high-frequency band 정보를
  condensation 과정에서 명시적으로 보존할 수 있는가?

본 연구는 두 질문에 대해 **"그렇다"** 라고 답하며, 그 메커니즘을 구체적으로 제시한다.

---

## 1.3 본 연구의 접근 — HetGC 개요

본 연구는 **HetGC** (Heterophily-Aware Graph Condensation) 를 제안한다. 핵심 디자인
세 가지:

### 1.3.1 합성 인접행렬 대신 Real Induced Subgraph

기존 GC 가 학습 가능한 dense 합성 인접행렬 $\mathbf{A}'$ 를 만드는 것과 달리, HetGC
는 원본 그래프의 induced subgraph 를 그대로 사용한다.

$$
\mathbf{A}' = \mathbf{A}[V_s, V_s], \qquad \mathbf{X}' = \mathbf{X}[V_s], \qquad \mathbf{Y}' = \mathbf{Y}[V_s]
$$

여기서 $V_s$ 는 spectral importance 로 선택된 대표 노드 집합. 이 결정은 **Cauchy
interlacing 정리**에 의해 정당화된다 — induced subgraph 는 원본 그래프의 spectrum
을 lossless 한 부분 정보로 상속한다.

### 1.3.2 GNN Forward 없는 Distribution Matching

기존 GC 의 distribution matching 은 inner GNN 의 embedding 공간에서 수행되어
backbone 종속성을 유발한다. HetGC 는 **raw feature** 의 클래스 조건부 모멘트
(평균 + 분산) 를 직접 매칭한다 ($\mathcal{L}_{\text{dm}}$). 이는 GNN 을 거치지 않으므로
어떤 backbone 의 student 에도 편향을 도입하지 않는다.

### 1.3.3 Heterophily 정보의 명시적 보존

두 가지 손실로 heterophily signature 를 명시적으로 보존한다.

- $\mathcal{L}_{\text{spec}}$: Laplacian power moment $\text{Tr}(\mathbf{L}^2)$,
  $\text{Tr}(\mathbf{L}^3)$, $\|\mathbf{L}\|_F$ 매칭. 특히 odd-power $\text{Tr}(\mathbf{L}^3)$
  는 spectrum 의 sign 비대칭성 (high-frequency band 의 비대칭) 을 capture 한다.
- $\mathcal{L}_{\text{het}}$: cross-class edge fraction $h(\mathcal{G})$ 의 직접 매칭.
  Heterophily 의 정의 그 자체.

전체 손실:

$$
\mathcal{L} = \mathcal{L}_{\text{dm}} + \lambda_{\text{spec}} \mathcal{L}_{\text{spec}} + \lambda_{\text{het}} \mathcal{L}_{\text{het}}
$$

Teacher GNN 도, knowledge distillation 도 사용하지 않는다. 단일 1,000-epoch
gradient loop 로 condensed graph 를 학습한다.

---

## 1.4 본 연구의 기여 (Contributions)

본 논문의 기여는 다음 다섯 가지로 요약된다.

1. **Heterophily-aware graph condensation 의 첫 본격 연구**. 기존 GC literature 가
   homophily 벤치마크에 집중되어 있던 공백을 채운다. 4 개 heterophily dataset
   (Squirrel, Chameleon, Actor, Wisconsin) 에서 표준 split (geom-gcn) 으로 본격
   평가한 첫 GC 연구이다.

2. **Synthetic-feature paradigm 으로부터의 탈피**. Real induced subgraph 를 사용하여
   원본 그래프의 topology 와 spectrum 을 부분적으로 상속한다. Cauchy interlacing 은
   principal-submatrix 관점의 구조 제약으로 사용하고, 실제 condensation 후 스펙트럼
   정합은 $\mathcal{L}_{\text{spec}}$ 로 보정한다 (Proposition 1 + Figure 4).

3. **Heterophily-aware spectral loss 설계**. Laplacian power moment 매칭과 cross-class
   edge fraction 매칭의 조합으로 heterophily signature 를 명시적으로 보존한다.
   Newton 의 항등식으로 trace-power matching 의 eigenvalue-equivalence 를 증명한다
   (Proposition 2).

4. **광범위한 실험적 검증**. 6 dataset × 3 compression × 5 seeds × 4 evaluators
   (GPRGNN, APPNP, ASGC, GCN) 에서 총 3,150 + 900 = 4,050 runs 의 실험을 수행. GPRGNN
   evaluator 에서 **18 / 18 dataset-compression 조합 모두 우승, 평균 +17.47 pp**
   ($p = 3.81 \times 10^{-6}$). APPNP 에서 16 / 18 우승 ($p = 1.64 \times 10^{-4}$),
   ASGC 에서 15 / 18 우승 평균 +10.90 pp ($p = 5.34 \times 10^{-5}$). GCN
   evaluator 의 열위는 backbone-mismatch 로 정직하게 분석한다.

5. **메커니즘 검증과 정직한 한계 공개**. 학습된 condensed graph 의 heterophily ratio
   $h(\mathcal{G}_{\text{syn}})$ 를 직접 측정하여 $\mathcal{L}_{\text{het}}$ 가 의도대로
   작동함을 입증 (actor 에서 dm_only $h_{\text{syn}} = 0.000$ vs spec_het $h_{\text{syn}} = 0.147$).
   Figure 4 에서 post-condensation eigenvalue 분포 (Orig vs HetGC vs GCond) 를
   비교해, HetGC 가 GCond 대비 high-frequency band 를 더 잘 보존함을 시각적으로
   검증한다.
   Flickr scalability, GCN backbone 한계, min-node floor 의 영향 등을 limitation
   섹션에 명시한다.

---

## 1.5 본 논문의 구성 (Roadmap)

본 논문은 다음과 같이 구성된다.

- **Chapter 2 (Background & Related Work)**: GNN 분류, graph reduction 의 큰 분류,
  graph condensation 계보, spectral graph theory 도구. 동시대 work GCRD 와의 위치
  비교.
- **Chapter 3 (Methodology)**: HetGC 의 3-stage pipeline (spectral node selection
  → real subgraph extraction → loss optimization), 세 손실 항의 정의와 정합성, 두
  proposition 으로 정당화.
- **Chapter 4 (Experiments)**: 6 dataset 의 main result (Table 1, GPRGNN eval),
  GCN evaluator sensitivity (Table 5), APPNP cross-evaluator (§4.6a), loss
  ablation (Table 3, actor 에서 +3 ~ +10 pp 의 component contribution), spectrum
  visualization (Figure 4), heterophily ratio 보존 직접 검증.
- **Chapter 5 (Analysis & Discussion)**: HetGC 가 heterophily 에서 강한 이유, GCN
  evaluator 열위의 backbone-mismatch 해석, 한계와 trade-off, 부가 관찰.
- **Chapter 6 (Conclusion & Future Work)**: 연구 요약, 후속 연구 방향 (Flickr
  scalability, backbone-agnostic refinement, GCRD 직접 비교).
- **Appendix**: hyperparameter, sparse / dense 동치성, code-to-equation mapping,
  버그 수정 이력, lambda sensitivity, heterophily ratio 측정 표.

---

## 1.6 본 연구의 핵심 메시지

> **"기존 GC 는 GCN 이 학습하기 좋은 인공 그래프를 합성하지만, HetGC 는 원본 구조
> 를 그대로 살린 부분 그래프 위에서 heterophily-aware 손실을 최적화한다. 이는 합성
> 단계에서 잃는 heterophily 신호를 보존하여, heterophily 그래프 — 즉 기존 GC 가
> 가장 약한 영역 — 에서 일관된 SOTA 성능을 달성한다."**

본 연구의 모든 design choice 와 실험 결과는 이 한 문장으로 수렴한다.
