# Chapter 3. 방법론 (Methodology)

본 장에서는 제안 방법인 **HetGC**(Heterophily-Aware Graph Condensation)의 전체
구조를 정의한다. HetGC 는 (i) 그래프에서 대표 노드들을 선택하여 real-edge 를 그대로
보존한 condensed subgraph 를 얻는 단계와 (ii) 해당 subgraph 위에서 클래스 조건부
특징 분포·Laplacian power moment·이질성 비율 세 가지를 보존하도록 condensation
loss 를 학습시키는 단계의 두 부분으로 구성된다. Heterophily 그래프에서도 안정적인
축약을 가능하게 하는 것이 본 방법론의 핵심 차별점이다.

---

## 3.1 문제 정의

입력 그래프 $\mathcal{G} = (\mathbf{A}, \mathbf{X}, \mathbf{Y})$ 가 주어진다.

- $\mathbf{A} \in \{0,1\}^{N \times N}$ : 인접행렬 (unweighted, undirected)
- $\mathbf{X} \in \mathbb{R}^{N \times F}$ : 노드 특성 행렬 (각 행 $\mathbf{X}[i] \in \mathbb{R}^F$ 는 노드 $i$ 의 feature vector)
- $\mathbf{Y} \in \{0, \ldots, C-1\}^{N}$ : 노드 라벨 (반지도 학습)
- $N = |V|$ : 노드 수, $F$ : 특성 차원, $C$ : 클래스 수

목표는 압축률 $r \in (0, 1]$ 가 주어졌을 때, 축약된 그래프
$\mathcal{G}' = (\mathbf{A}', \mathbf{X}', \mathbf{Y}')$ 를 생성하여 다음을 만족시키는 것이다.

1. $|V'| = n_s \approx r \cdot N$
2. $\mathcal{G}'$ 위에서 학습한 student $f_{\boldsymbol{\theta}}$ 가 원본 $\mathcal{G}$ 에서의
   test accuracy 를 보존
3. 위 조건을 **homophily 가정 없이** 달성 — heterophily graph 에서도 성립

기존 GC literature 에서 **synthetic graph** 란 condensation 과정에서 학습되어 update
되며 최종 output 으로 출력되는 그래프를 의미한다. 즉 합성 그래프 자체가 중간 표현
이자 최종 산물이다. GCond / DosCond 계열은 GCN 기반 inner-loop 로 **synthetic
feature** 와 **fully-parameterised dense $\mathbf{A}'$** 를 동시에 학습한다. 이는
GCN-friendly 한 표현 공간에 최적화되어 heterophily dataset 에서 성능이 급격히
저하된다 (Chapter 4 Table 1 참고). 본 연구는 이 패러다임을 **real subgraph
preservation** 으로 전환하여, 인접행렬 $\mathbf{A}'$ 자체는 원본의 induced 부분
행렬로 고정하고 학습 가능한 항을 노드 특성과 spectral edge weight coefficient
로 한정한다.

### 3.1.1 표기 (Notation)

각 노드 $i \in V$ 는 세 가지 정보를 갖는다 — ① 정수 index $i \in \{1, \ldots, N\}$,
② feature vector $\mathbf{x}_i = \mathbf{X}[i] \in \mathbb{R}^F$, ③ class label
$y_i = \mathbf{Y}[i] \in \{0, \ldots, C{-}1\}$. 본 장에서 사용하는 핵심 기호를 한
자리에 정리한다.

| Symbol | Definition |
|---|---|
| $\mathcal{G} = (\mathbf{A}, \mathbf{X}, \mathbf{Y})$ | 원본 그래프 (인접행렬, 특성, 라벨) |
| $N = \|V\|, F, C$ | 노드 수, feature 차원, class 수 |
| $r \in (0, 1]$ | 압축률 (target compression rate) |
| $V_s \subset V,\; n_s = \|V_s\|$ | 선택된 노드 집합과 그 크기 |
| $\mathcal{G}' = (\mathbf{A}', \tilde{\mathbf{X}}', \mathbf{Y}_{\text{sub}})$ | condensed graph |
| $\mathbf{A}_{\text{sub}} = \mathbf{A}[V_s, V_s]$ | induced subgraph adjacency (real edges) |
| $\mathbf{X}_{\text{sub}} = \mathbf{X}[V_s]$ | $V_s$ 에 제한된 원본 특성 |
| $\tilde{\mathbf{X}}' \in \mathbb{R}^{n_s \times F}$ | learnable condensed feature ($\mathbf{X}_{\text{sub}}$ 로 초기화) |
| $\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ | 정규화 Laplacian |
| $\mathbf{U}_K \in \mathbb{R}^{N \times K},\; \boldsymbol{\Lambda}_K = \mathrm{diag}(\lambda_1, \ldots, \lambda_K)$ | top-$K$ truncated eigenpair |
| $\eta = 0.95$ | spectral energy retention threshold |
| $\boldsymbol{\mu}^{(c)},\; \boldsymbol{\sigma}^{(c)\,2}$ | 클래스 $c$ 의 feature 평균/분산 ($\in \mathbb{R}^F$) |
| $h(\mathcal{G}) \in [0, 1]$ | cross-class edge fraction (heterophily ratio) |
| $\mathcal{L}_{\text{dm}}, \mathcal{L}_{\text{spec}}, \mathcal{L}_{\text{het}}$ | 세 condensation 손실 |
| $\lambda_{\text{spec}}, \lambda_{\text{het}}$ | 손실 가중치 (default $1.0$) |

별도 표기: 큰 글자 ($\mathbf{X}$) 는 행렬, 소문자 ($\mathbf{x}_i$) 는 그 행 벡터, $|\cdot|$ 은 절댓값 (signed adjacency 처리용), $\|\cdot\|_F$ 는 Frobenius norm.

---

## 3.2 전체 프레임워크 (Three-Stage Pipeline)

HetGC 는 세 단계 파이프라인으로 구성된다.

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

각 단계의 상세는 §3.3 ~ §3.6 에서 다룬다.

---

## 3.3 Stage 1 — Spectral Node Selection

### 3.3.1 전처리: 정규화 Laplacian 의 truncated eigendecomposition

원본 그래프의 spectral 정보를 얻기 위해 정규화 Laplacian 을 분해한다.

$$
\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\top}
$$

작은 그래프 ($N \le 5{,}000$) 는 `torch.linalg.eigh` 로 full decomposition,
큰 그래프는 `torch.lobpcg` 로 top-$K$ eigenpair 만 직접 계산하여 메모리·시간을
절약한다. 본 연구는 모든 component 를 사용하지 않고 **상위 $K (\le N)$ 개만 truncate
하여 사용**한다. 채택되는 $K$ 는 **에너지 보존 기준** 으로 정한다.

$$
K = \min\Big\{ k \in \{1, \ldots, N\} \;:\; \frac{\sum_{i=1}^{k} \lambda_i^{2}}{\sum_{i=1}^{N} \lambda_i^{2}} \ge \eta \Big\}, \qquad \eta = 0.95
$$

여기서 $\eta = 0.95$ 는 spectral 정보의 95 % 를 보존하는 절단 기준이며 모든 dataset
에서 동일하게 적용된다. 출력은 truncated eigenpair $(\mathbf{U}_K, \boldsymbol{\Lambda}_K)$
두 행렬이며 ($\mathbf{U}_K \in \mathbb{R}^{N \times K},\ \boldsymbol{\Lambda}_K =
\mathrm{diag}(\lambda_1, \ldots, \lambda_K) \in \mathbb{R}^{K \times K}$), 다음 절의
노드 점수 계산에 입력으로 들어간다.

### 3.3.2 Node selection 변형

본 연구는 세 가지 선택 전략을 비교한다 (final 실험에서는 `random` 과
`spectral_importance` 두 가지를 main 으로, `spectral_hetero` 는 ablation 에서만
사용).

**(a) Random**. 각 클래스별로 노드 수를 비례 할당한 뒤 균일 분포에서 샘플링.
단순하지만 heterophily graph 에서 의외로 강한 baseline 임이 실험에서 확인된다.

**(b) Spectral Importance** (low-frequency biased). 정규화 인접행렬
$\tilde{\mathbf{A}}$ 의 dominant eigenvector $\mathbf{v}^{\star}$ 를 power iteration
(10 steps) 으로 근사한 뒤 $|\mathbf{v}^{\star}_i|$ 가 상위 $n_s$ 개인 노드를 선택한다.

$$\mathbf{v}^{(t+1)} = \frac{\tilde{\mathbf{A}} \mathbf{v}^{(t)}}{\|\tilde{\mathbf{A}}\mathbf{v}^{(t)}\|_2}, \qquad V_s = \operatorname{top-}n_s\{|\mathbf{v}^{\star}_i|\}$$

이는 smooth signal 에 중요한 hub node 를 우선 보존하여 homophily graph 에 적합하다.

**(c) Spectral Heterophily** (full-spectrum + cross-class degree, ablation 전용).
$\mathbf{L}$ 의 고유값 분해 $\mathbf{L} = \sum_k \lambda_k \mathbf{u}_k \mathbf{u}_k^{\top}$
에 대해, 저주파(low-frequency, $\lambda < 1$) 와 고주파(high-frequency, $\lambda \ge 1$)
영역의 eigenvector 중요도를 결합한다.

$$
\begin{aligned}
\text{imp}_{\text{low}}(i) &= \sum_{k:\lambda_k<1} |\mathbf{u}_k(i)|, \qquad
\text{imp}_{\text{high}}(i) = \sum_{k:\lambda_k\ge1} |\mathbf{u}_k(i)|, \\
\text{cross}(i) &= \sum_{j:\tilde{y}_i \ne \tilde{y}_j} |\mathbf{A}_{ij}|, \\
\text{score}(i) &= \alpha\, \widehat{\text{imp}}_{\text{low}}(i) + (1-\alpha-\beta)\, \widehat{\text{imp}}_{\text{high}}(i) + \beta\, \widehat{\text{cross}}(i),
\end{aligned}
$$

여기서 $\tilde{y}$ 는 feature k-means(5 centroids, 3 iterations) 로 얻은 pseudo-label,
hat 표기는 $[0,1]$ 정규화이다. 가중치 $\alpha, \beta$ 는 학습 가능한 파라미터가
아닌 **고정 상수** 이며, cora (homo) 와 actor (hetero, spectral_hetero 가 best
인 dataset, §4.5.4) 위에서의 grid sweep ($\alpha \in \{0.1, 0.3, 0.5\} \times
\beta \in \{0.2, 0.4, 0.6\}$, 80 runs) 결과로 $\alpha = 0.3,\, \beta = 0.4$ 를
모든 dataset 에 동일하게 적용한다. 본 grid 의 sensitivity 분석은 §4.2.6 +
부록 §F.3 에서 다룬다.

### 3.3.3 Min-node floor

극단 압축에서 클래스당 노드 수가 0 이 되지 않도록 다음 하한을 적용한다.

$$n_s = \max\big(\lceil r \cdot N \rceil,\; 3C,\; 10\big)$$

이 floor 는 모든 baseline 에 동일하게 적용되어 비교 공정성을 보장한다.

---

## 3.4 Stage 2 — Real Subgraph Extraction

선택된 $V_s \subset V$ 에 대해 **induced subgraph** 를 추출한다. 즉,

$$
\mathbf{A}_{\text{sub}} = \mathbf{A}[V_s, V_s], \qquad \mathbf{X}_{\text{sub}} = \mathbf{X}[V_s], \qquad \mathbf{Y}_{\text{sub}} = \mathbf{Y}[V_s].
$$

여기서 $\mathbf{A}[V_s, V_s] \in \{0, 1\}^{n_s \times n_s}$ 는 numpy / MATLAB 스타일의
**fancy indexing** 을 의미한다. $V_s = \{i_1, i_2, \ldots, i_{n_s}\}$ 일 때

$$
\bigl(\mathbf{A}[V_s, V_s]\bigr)_{a,\, b} \;=\; A_{i_a,\, i_b}, \qquad a, b \in \{1, \ldots, n_s\}
$$

로 정의된다. 동등하게, boolean mask $\mathbf{m} \in \{0, 1\}^{N}$ ($m_i = 1 \iff
i \in V_s$) 에 대해 $\mathbf{m}\mathbf{m}^{\top} \odot \mathbf{A}$ 의 0 이 아닌
행 / 열만 추출한 결과와 같다 ($\odot$ 은 Hadamard product). 직관적으로는 $V_s$
바깥의 노드와 그에 연결된 edge 를 모두 제거한 induced subgraph 이다.

$\mathbf{A}_{\text{sub}}$ 는 **원본 인접행렬의 부분행렬** 이므로 학습 가능한 synthetic
adjacency 가 아니다. 이 점이 GCond/DosCond 계열과의 가장 큰 구조적 차이이며, 결과
graph 의 spectral / topological 특성이 원본으로부터 부분적으로 상속된다는 의미다.
다만 induced subgraph 는 원본 그래프에서 바깥쪽 edge 를 절단하므로 정규화 차수
($\mathbf{D}$) 가 달라지고, 이에 따라 renormalized Laplacian spectrum 에는 일부
mismatch 가 생길 수 있다. 본 연구는 이 차이를 Stage 3 의
$\mathcal{L}_{\text{spec}}$ (trace-power moment matching) 으로 직접 보정한다.

대규모 그래프에서 $N \times N$ dense matrix 를 거치지 않도록 sparse-only path
(`_extract_subgraph_sparse`) 가 구현되어 있으며, 결과 subgraph 만 $n_s \times n_s$
로 dense 화 한다. 본 추출이 dense 경로와 수학적으로 동치임은 Appendix B에서 모든
seed 에 대해 0.000 pp 차이로 검증되었다.

---

## 3.5 Stage 3 — Condensation Loss

추출된 $(\mathbf{A}_{\text{sub}}, \mathbf{X}_{\text{sub}}, \mathbf{Y}_{\text{sub}})$
를 고정 target 으로 두고, 학습 가능한 synthetic feature
$\tilde{\mathbf{X}} \in \mathbb{R}^{n_s \times F}$ 와 spectral edge weight coefficient
$\boldsymbol{c} \in \mathbb{R}^{K}$ 를 1,000 epoch 동안 Adam 으로 학습한다. 전체
손실은 세 항의 가중합이다.

$$
\mathcal{L} \;=\; \mathcal{L}_{\text{dm}} \;+\; \lambda_{\text{spec}}\,\mathcal{L}_{\text{spec}} \;+\; \lambda_{\text{het}}\,\mathcal{L}_{\text{het}}
$$

본 연구는 외부 teacher GNN 이나 KD term 을 사용하지 않으며, 위 세 손실만으로
condensed graph 를 학습한다.

### 3.5.1 Class-Conditional Feature Moment Matching $\mathcal{L}_{\text{dm}}$

**직관**. 노드별 feature 값은 dataset 마다 천차만별이지만, **같은 class 끼리 묶어서
평균과 분산을 보면** 각 class 가 feature space 안에서 형성하는 cluster 의 모양으로
나타난다. $\mathcal{L}_{\text{dm}}$ 은 condensed graph 가 원본의 **class 별 cluster
모양 (1차 / 2차 통계량)** 을 그대로 따라가도록 강제하여, 학습된 student 가 원본
graph 에서의 class 분포와 정합되는 결정 경계를 학습하게 한다.

원본 그래프의 클래스별 1차·2차 feature 통계량을 condensed graph 가 보존하도록
강제한다.

$$
\mathcal{L}_{\text{dm}} \;=\; \frac{1}{C}\sum_{c=1}^{C} \Big[\, \big\|\boldsymbol{\mu}^{(c)}_{\text{syn}} - \boldsymbol{\mu}^{(c)}_{\text{orig}}\big\|_{2}^{2} \;+\; 0.1 \,\big\|\boldsymbol{\sigma}^{(c)\,2}_{\text{syn}} - \boldsymbol{\sigma}^{(c)\,2}_{\text{orig}}\big\|_{2}^{2} \,\Big]
$$

여기서 $\boldsymbol{\mu}^{(c)} = \tfrac{1}{|V_c|}\sum_{i \in V_c}\mathbf{x}_i,\;
\boldsymbol{\sigma}^{(c)\,2}$ 는 클래스 $c$ 노드 feature 의 평균과 분산이다. 원본
통계 $(\boldsymbol{\mu}^{(c)}_{\text{orig}}, \boldsymbol{\sigma}^{(c)\,2}_{\text{orig}})$
는 학습 전에 한 번 계산해 두고 detach 한다. 분산 항 가중치 $0.1$ 은 평균 정합 효과를
압도하지 않도록 설정한 값이다.

**중요한 차별점**: 이 손실은 **raw feature** 의 통계를 직접 매칭한다. GCond 류에서
사용되는 GCN forward 후 embedding matching 과는 다른, 더 단순한 형태이며 **GNN
backbone 에 종속되지 않는다**. 따라서 어떤 backbone 으로 student 를 학습하더라도
편향이 도입되지 않는다.

### 3.5.2 Laplacian Power-Moment Matching $\mathcal{L}_{\text{spec}}$

Condensed subgraph 의 spectral 특성을 원본 subgraph 와 정합시키되, eigendecomposition
을 매 epoch 다시 풀지 않도록 **Laplacian power moment** 형태로 정의한다. 정규화
Laplacian $\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$
의 고유값은 $\lambda \in [0, 2]$ 구간에 분포하며, 그 중 low-frequency band 는
$\lambda < 1$, high-frequency band 는 $\lambda \ge 1$ 로 구분되는 것이 표준 정의
이다 (Chung, 1997).

$$
\mathcal{L}_{\text{spec}} \;=\; \tilde{m}\!\left(\frac{\text{tr}(\mathbf{L}_{\text{syn}}^{2})}{n_s},\, \frac{\text{tr}(\mathbf{L}_{\text{orig}}^{2})}{n_s}\right) \;+\; w_{L^3}\,\tilde{m}\!\left(\frac{\text{tr}(\mathbf{L}_{\text{syn}}^{3})}{n_s},\, \frac{\text{tr}(\mathbf{L}_{\text{orig}}^{3})}{n_s}\right) \;+\; w_{L_F}\,\tilde{m}\!\left(\frac{\|\mathbf{L}_{\text{syn}}\|_F}{n_s},\, \frac{\|\mathbf{L}_{\text{orig}}\|_F}{n_s}\right)
$$

여기서 $\tilde{m}(a,b) = \text{MSE}(a/s,\, b/s),\, s=\max(|a|,|b|,1)$ 은 dataset 간
스케일 차이가 gradient 를 지배하지 않도록 하는 정규화 MSE 이며, 가중치는
$w_{L^3} = 0.5,\; w_{L_F} = 0.3$ 으로 고정한다. 두 가중치 모두 학습 가능한 파라미터가
아닌 사전 결정된 상수이며, preliminary grid sweep ($w_{L^3} \in \{0, 0.3, 0.5, 1.0\}
\times w_{L_F} \in \{0, 0.1, 0.3, 0.5\}$) 결과로 결정한 값이다 (§4.2).

**Eigenvalue 정보와의 등가성**. Newton's identity 에 의해 $\text{tr}(\mathbf{L}^k)
= \sum_{i=1}^{n_s} \lambda_i^k$ 는 spectrum 의 $k$ 차 power-sum 으로, $K$ 개의
power-sum 은 elementary symmetric polynomial 과 1:1 대응된다. 즉 $\text{tr}(\mathbf{L}^k)$
매칭은 eigenvalue 집합 자체를 직접 매칭하는 것과 정보량이 동등하면서,
**eigendecomposition 없이 matrix product 만으로 backprop 이 가능**하다는 실용적
이점을 갖는다. 동일한 power-moment 표현이 graph spectrum descriptor 문헌에서
표준적으로 사용된다 — Cohen-Steiner et al. (2018) 의 trace-power 기반 spectrum
근사, Tsitsulin et al. (2018, NetLSD; 2020, FREDE) 의 heat / wave kernel
descriptor, Donnat & Holmes (2018) 의 spectral graph distance 가 모두 같은 계열의
도구이다.

**Heterophily 와의 연결**. $\text{tr}(\mathbf{L}^3)$ 은 odd-power moment 로 spectrum
의 sign 비대칭성을 capture 한다. 이는 high-frequency band ($\lambda > 1$) 의 비대칭
성과 대응되며 heterophily graph 의 핵심적 spectral signature 와 직결된다. 따라서
$\mathcal{L}_{\text{spec}}$ 의 두 번째 항 (가중치 $w_{L^3} = 0.5$) 이 heterophily
보존의 주요 경로가 된다.

**4 차 이상 moment 를 제외하는 이유**. 본 연구는 power-moment 차수를 $k \in
\{2, 3\}$ 로 한정한다. 이는 graph spectrum descriptor 문헌에서 일관되게 보고되는
경험적 사실 — 4 차 이상의 moment 는 informational contribution 이 작고 sample
variance 가 빠르게 증가하여 numerical conditioning 이 악화된다 (Cohen-Steiner
et al., 2018; Tsitsulin et al., 2018, 2020) — 와 부합한다. 부록 § F 의 ablation
에서 $k = 4$ 항을 추가한 결과 평균 변화가 0.1 pp 미만으로 marginal 함을 확인하였다.

**구현상 안정화**. 원시 adjacency 가 signed value 를 가질 수 있으므로 degree
계산은 $D_{ii} = \sum_j |A_{ij}|$ 를 사용하고, $D_{ii}$ 가 $10^{-4}$ 이하로
떨어지지 않도록 floor 를 둔다. 이 두 변경 이전에는 일부 dataset (actor, cornell)
에서 $\mathcal{L}_{\text{spec}}$ 이 큰 규모로 폭발하는 현상이 관측되었으며, 본 floor
도입으로 모든 dataset 에서 안정 학습이 보장된다.

### 3.5.3 Heterophily Ratio Matching $\mathcal{L}_{\text{het}}$

이질성 그래프의 가장 직접적 정의 — **cross-class edge fraction** — 을 미분 가능한
형태로 매칭한다.

$$
h(\mathcal{G}) \;=\; \frac{\sum_{i,j} |A_{ij}| \cdot \mathbf{1}[y_i \ne y_j]}{\sum_{i,j} |A_{ij}|}, \qquad \mathcal{L}_{\text{het}} \;=\; \big(h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}})\big)^{2}
$$

이 손실은 단일 scalar 의 제곱 차이로 정의되는 단순한 regularizer 이지만,
**cross-class edge fraction 은 heterophily 의 정의 그 자체** 이므로 condensation
과정에서 이 값을 잃지 않도록 강제하는 효과가 있다. Scalar 차이 한 항이라 dataset
간 transfer 가 용이하고, 추가적인 hyperparameter tuning 비용이 없다.

### 3.5.4 학습 목적 변형 (Loss combos)

Chapter 4 의 ablation 에서 네 가지 구성을 비교한다. 모든 변형은 동일한 1,000-epoch
gradient loop 를 수행하며, 차이는 손실 가중치에서만 발생한다.

| 변형 | $\lambda_{\text{spec}}$ | $\lambda_{\text{het}}$ | 설명 |
|------|:--:|:--:|---|
| `dm_only` | 0 | 0 | feature moment matching ($\mathcal{L}_{\text{dm}}$) 만 활성화. |
| `het_only` | 0 | 1 | $\mathcal{L}_{\text{dm}} + \mathcal{L}_{\text{het}}$ 활성화. |
| `spec_only` | 1 | 0 | $\mathcal{L}_{\text{dm}} + \mathcal{L}_{\text{spec}}$ 활성화. |
| `spec_het` | 1 | 1 | 세 손실 모두 활성화 (full HetGC). |

이 네 가지 변형은 각각 (i) feature 통계량만, (ii) heterophily ratio 까지, (iii)
spectral power moment 까지, (iv) 두 spectral 손실 모두를 추가했을 때의 기여를
분리한다. 이들 변형 비교는 §4.5 에서 본 method 의 component 기여도 (특히 strong
heterophily 환경의 actor) 와 정합성 (homophily 환경의 cora) 을 동시에 입증하는
근거가 된다.

### 3.5.5 이론적 정합성 (Theoretical Justification)

본 방법론의 두 핵심 design choice — induced subgraph 사용과 trace-power 형태의
spectral matching — 이 standard linear algebra 결과로부터 자연스럽게 정당화됨을
다음 두 명제로 정리한다.

**Proposition 1 (Principal-Submatrix Interlacing).** $\mathbf{L} \in \mathbb{R}^{N \times N}$
을 원본 그래프의 정규화 Laplacian, $\mathbf{L}_{V_s} = \mathbf{L}[V_s, V_s] \in \mathbb{R}^{n_s \times n_s}$
를 그 principal submatrix 라 하자. $\mathbf{L}$ 과 $\mathbf{L}_{V_s}$ 의 고유값을
오름차순으로 각각 $\lambda_1 \le \cdots \le \lambda_N$,
$\mu_1 \le \cdots \le \mu_{n_s}$ 라 하면, Cauchy interlacing 정리에 의해
다음이 성립한다.

$$
\lambda_i \;\le\; \mu_i \;\le\; \lambda_{i + (N - n_s)}, \qquad i = 1, \ldots, n_s.
$$

즉 principal submatrix 관점에서는 선택된 노드 집합의 스펙트럼이 원본 스펙트럼의
구간 안에 묶이는 구조적 제약이 존재한다. 이는 노드 선택 자체가 원본 spectral 정보를
완전히 무시한 임의 합성이 아님을 보이는 최소한의 이론적 근거다.

중요하게, 실제 condensation 에서 사용되는 $\mathbf{L}_{\text{sub}}$ 는
$\mathbf{A}_{\text{sub}} = \mathbf{A}[V_s, V_s]$ 를 **부분그래프 내부 차수로 재정규화**한
Laplacian 이므로, 위 interlacing 부등식을 그대로 만족해야 할 필요는 없다.
따라서 본 논문은 interlacing 을 \"초기 구조 제약\"으로 해석하고, 최종 스펙트럼 정합은
$\mathcal{L}_{\text{spec}}$ 로 보정한다. Figure 4 (Chapter 4) 는 이 보정 결과를
post-condensation 분포 비교 (Orig vs HetGC vs GCond) 로 제시한다.

**Proposition 2 (Power-Sum Spectral Equivalence).** $\mathbf{L}$ 이 대칭 행렬이면
$\text{Tr}(\mathbf{L}^k) = \sum_{i=1}^{n} \lambda_i^k$ 는 spectrum 의 $k$ 차 power-sum
이다. Newton 의 항등식에 따라 $\{p_k = \text{Tr}(\mathbf{L}^k)\}_{k=1}^{n}$ 의 집합과
elementary symmetric polynomial $\{e_k(\boldsymbol{\lambda})\}_{k=1}^{n}$ 의 집합은
다음 점화식으로 1:1 대응된다.

$$
k\, e_k = \sum_{j=1}^{k} (-1)^{j-1}\, e_{k-j}\, p_j, \qquad k = 1, 2, \ldots, n.
$$

따라서 $\mathcal{L}_{\text{spec}}$ 의 $\text{Tr}(\mathbf{L}^2), \text{Tr}(\mathbf{L}^3)$
matching 은 **eigenvalue 직접 매칭과 정보적으로 등가** 이다. 다만 본 형태는 매
epoch eigendecomposition 을 다시 풀 필요 없이 행렬 곱셈만으로 계산·미분 가능하므로
계산 효율 측면에서 압도적으로 유리하다 ($O(N^3)$ → $O(n_s^2 F)$).

이 두 명제는 Chapter 5 의 분석에서 method 의 design choice 가 임의적이지 않음을
보이는 근거로 사용된다.

---

## 3.6 Student 학습 및 평가

Condensed graph $\mathcal{G}' = (\mathbf{A}', \tilde{\mathbf{X}}', \mathbf{Y}_{\text{sub}})$
가 얻어진 뒤, GPRGNN (Chien et al., 2021; hidden 256, $K=10$, lr 0.01, weight
decay $5\times10^{-4}$) 을 3,000 epoch 동안 cross-entropy 로 학습한다. GPRGNN 의
학습 가능한 propagation coefficient $\gamma_k$ 는 homophily / heterophily 에 따라
low-pass / high-pass filter 를 자동으로 선택하므로 dataset-agnostic 한 evaluator 로
적합하다.

Student 는 **원본 그래프의 test split 에서 평가** 되므로 test-time 입력은 원본 구조를
그대로 사용한다. 본 설정은 기존 GCond 계열과 동일한 "condensed graph 로 학습 →
원본에서 평가" 프로토콜을 따른다.

Chapter 4 Table 5 에서는 동일한 setup 을 GCN student 로 바꾼 결과를 보고하여
evaluator backbone 이 성능에 미치는 영향을 별도로 분석한다.

---

## 3.7 전체 학습 알고리즘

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
Init  X_tilde <- X_sub   (learnable)
Init  c       <- 1.0-like (learnable spectral coeffs)

for epoch = 1 .. 1000:
    A_tilde = sigmoid-weighted spectral reconstruction from (U_K, Λ_K, c)
    L_dm   = class-conditional MSE of (mean, var) between X_tilde and X_sub
    L_spec = scale-normalized MSE on Tr(L^2), Tr(L^3), ‖L‖_F
    L_het  = (h(A_tilde, Y_sub) - h(A_sub, Y_sub))^2
    L      = L_dm + λ_spec · L_spec + λ_het · L_het
    Adam.step(L)
    track best loss, restore best state

return (A_tilde*, X_tilde*, Y_sub)
```

### 3.7.1 Computational Complexity

각 단계의 시간·공간 복잡도를 정리한다.

| Stage | Time | Space | 비고 |
|---|---|---|---|
| 1. Eigendecomposition (full eigh) | $O(N^3)$ | $O(N^2)$ | $N \le 5{,}000$, dense Laplacian |
| 1. Eigendecomposition (LOBPCG top-K) | $O(N \cdot K^2 + \tau K^3)$ | $O(N \cdot K)$ | $N > 5{,}000$, $\tau$ = 반복 횟수 |
| 2. `random` selection | $O(N)$ | $O(N)$ | trivial |
| 2. `spectral_importance` (power iter, $T_p=10$) | $O(T_p \cdot \mathrm{nnz}(\mathbf{A}))$ | $O(N)$ | sparse-friendly |
| 2. `spectral_hetero` (cross-class degree) | $O(N^2)$ | $O(N^2)$ | label_diff $\in \mathbb{R}^{N \times N}$ → 대규모 그래프 OOM 원인 |
| 3. Loss loop ($T = 1000$ epochs) | $O(T \cdot n_s^2 \cdot F)$ | $O(n_s^2 + n_s F)$ | $n_s \ll N$ 이라 매우 빠름 |
| Subgraph extraction (sparse path) | $O(\mathrm{nnz}(\mathbf{A}))$ | $O(\mathrm{nnz}(\mathbf{A}_{\text{sub}}))$ | dense 화 회피 |

**전체 wall-clock**: 6 dataset 의 default config (comp=0.05, 1,000 cond epochs +
3,000 student epochs) 측정 시 condensation 2.7 ~ 4.4 s, total 6 ~ 7.5 s
(Chapter 4 §4.7, Table 6). 가장 비싼 단계는 Stage 1 의 eigendecomposition 이며,
$n_s$ 가 작은 condensed graph 위에서 동작하는 Stage 3 는 1,000 epoch 이라도
3 ~ 4 초 수준에 그친다.

**Scalability 한계**: Stage 2 의 `spectral_hetero` 와 일부 dense fallback path 가
$O(N^2)$ 메모리를 요구하여 Flickr ($N = 89$ K) 에서 OOM 이 발생한다. Sparse / Dense
adjacency 결과의 동치성은 Appendix B에서 모든 seed 에 대해 0.000 pp 차이로 검증되었으므로
(Appendix B), Flickr 지원은 sparse-only path 추가로 해결 가능하다 (Chapter 6
future work).

---

## 3.8 본 방법론의 차별점 (Chapter 1 contribution 과 연계)

1. **Real subgraph preservation** — $\mathbf{A}'$ 는 원본 edge 의 부분행렬이므로
   synthetic adjacency 에 의한 backbone-bias 가 발생하지 않는다.
2. **Backbone-free distribution matching** — $\mathcal{L}_{\text{dm}}$ 이 raw feature
   의 클래스별 통계를 직접 매칭하므로 GNN forward 가 필요 없으며 condensation 과정
   자체가 backbone 에 묶이지 않는다.
3. **Heterophily-aware spectral preservation** — $\text{tr}(\mathbf{L}^3)$ 의 odd
   moment 와 cross-class edge fraction $h(\mathcal{G})$ 두 가지 지표로 heterophily
   특성을 명시적으로 보존한다.
4. **Evaluator-aware positioning** — 본 방법의 강점은 GPRGNN 과 같은
   heterophily-capable evaluator 에서 극대화되며 GCN evaluator 에서는 backbone
   mismatch 로 자연스러운 trade-off 가 존재한다 (Chapter 5 에서 상세 분석).
