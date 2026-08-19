# 2026-05-01 미팅 정리 — HetGC 논문 Upgrade Plan

> 원본 자료: `KJH_research_Progress_0430_after_feedback.pdf` (19 pages)
> 본 문서: 교수님 피드백 정리 + Notation 재구성 + 이후 작업 process

---

## 0. 한눈에 보는 요약

본 미팅의 큰 줄기는 세 가지로 압축된다.

1. **Notation을 GC를 모르는 청중도 이해할 수 있도록 풀어 쓸 것**
2. **Hyperparameter 결정 과정을 main result 앞에 명시적으로 둘 것**
3. **Accuracy만 보여주는 것은 절반만 보여주는 것 — 시간/메모리/parameter 수까지 같이 제시할 것**

---

## 1. 미팅 피드백 정리 (PDF의 빨간/분홍 박스)

페이지별로 나열한 후 우선순위별로 재배치한다.

### 1.1 페이지별 원본 피드백

#### p7 — HetGC 접근법
- **분홍 박스**: "주요 정보, 구조, 노드, 엣지를 살리자" → 한 줄짜리 직관 메시지로 바꿔두기
- **빨간 박스**: "기존 GC에서 합성그래프의 역할이 뭐냐? : 중간 절차가 되는 그래프이며, update되어 최종적인 압축 그래프(output)이 되는 녀석"
  - → synthetic graph의 정의를 한 번 박아둘 것

#### p8 — Smoothness/frequency (1)
- **빨간 박스**: "실험 데이터셋이 그렇다면 노드마다 index가 있고 node 자체에 값이 있다는 말인가?"
  - → quadratic form $\mathbf{x}^\top \mathbf{L} \mathbf{x}$의 $\mathbf{x}$가 무엇인지(node feature 또는 label의 한 차원) 정확히 설명

#### p9 — Smoothness/frequency (2)
- **빨간 박스**: "GCN이랑 eigenvec-freq 대응에서 저 숫자가 맞는지 확인"
  - → $\lambda \in [0,2]$, $\lambda \in [-1,1]$ 범위와 GCN propagation 표기가 맞는지 검증
  - **확인 결과**: 슬라이드의 *"$\tilde{\mathbf{A}} = (\mathbf{I} + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2})$"*는 부정확.
    - GCN propagation은 $\tilde{\mathbf{A}} = \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ ($\lambda \in [-1, 1]$)
    - 또는 self-loop 버전 $\hat{\tilde{\mathbf{A}}} = (\mathbf{D}+\mathbf{I})^{-1/2}(\mathbf{A}+\mathbf{I})(\mathbf{D}+\mathbf{I})^{-1/2}$
    - **수정 필요**

#### p10 — Pipeline + 문제 정의
- 별도 박스 없음 (clean)

#### p11 — Stage 1, 2
- **빨간 박스**: "1. Random 2. Spectral Importance 3. Spectral Hetero 자세히"
- **빨간 박스**: "자세히 풀어서 설명해둬야함 + K가 truncate 되었다는 얘기도 해두고"
- **분홍 박스**: "이렇게 쓸거면 ablation하고, 걍 상수로 썼으면 숫자로 쓰자" — $g(\lambda_k)$ 처리
- **빨간 박스**: "notation이 제대로 전달되지 않음 바꿔야함! 특히 $\mathbf{A}[V_s, V_s]$ 이게 이해가 잘 안된다고 하심 -> masking 방식과 유사하다고 하니까 이해했고 그럼에도 불구하고 notation자체가 불친절"

#### p12 — Stage 3-1, 3-2
- **빨간 박스**: $\mathcal{L}_{\text{dm}}$ 직관 설명
  > "각 class label별로 node score가 고르게 / 노드별로 어떤건 값이 크고 어떤건 작을 수 있고, label별로 score값이 잘 모여지게끔 강제하는 역할 / node score의 더 친절한 설명이 필요"
- **빨간 박스**: $\mathcal{L}_{\text{spec}}$의 0.5, 0.3 가중치
  > "실험을 해본 결과 이런 값이 나왔다고 쓰면 되고, ablation으로 넣어두고 / $\mathbf{L}^2, \mathbf{L}^3$ 관련된건 다른 연구에서도 보통 이렇게 사용한다~ 라고 citation을 하면 됨 (메모리 부족이니 이런얘긴 빼고)"

#### p13 — Stage 3-3, Final Loss, 논리적 타당성
- **빨간 박스**: 4차 이상 moment 제외 이유
  > "기존 연구에서도 보통 3차까지 쓰고, 4승 이상은 기여도가 미비하다고 하는게 나을 것 같음 / 메모리 핑계로 얘기하면 왜 구현상 될 것 같은데 왜 못하냐? 라는 식의 논리적 허점이 드러날 수 있을 것 같아"

#### p15 — Dataset & Setup
- **빨간 박스**: "Prediction model" — Evaluator의 표기 모호성
- **빨간 박스**: GPRGNN 정당화
  > "GC에선 아직 GPRGNN기반인것은 없고, heterophily 기반의 가장 직접적인 모형이 GPRGNN이라서 이걸 썼다~ 라는 식의 어필 / GPRGNN을 쓰고 난 다음 한 두개의 evaluator를 더 추가해서 확인해도 되겠소"

#### p16 — Main Result & Loss Ablation
- **빨간 박스**: "해당 표에선 node classification accuracy 성능을 의미"
- **빨간 박스**: parameter setting의 사전 실험 필요
  > "앞서 모델 설명할 때 사용된 4~5개의 parameter들은 다 특정 값으로 설정하고 진행한건지? -> 네 맞습니다. -> 그게 맞다면 main result 설명 전에 parameter setting을 위한 실험 언급이 필요"

#### p17 — 이어지는 피드백 + Limitations 표지
- **빨간 박스**: preliminary experiment의 framing
  > "메인 데이터셋의 일부를 사용하거나, 아님 단순한 데이터셋을 사용해서 기존 초기 실험을 통해 (ablation study의 초기버전) 검증해보니 지금과 같은 parameter가 나왔고, 이걸 fix해서 main result를 했다~"
- **빨간 박스**: parameter를 critical/non-critical로 구분
  > "parameter 5개 중에서 3개는 아주 critical하지 않으니까 대략 이정도로 setting하고 propose하고, 나머지 두개에 대해선 parameter에 따라서 성능을 확인해보니 ~이러이러한 특성이 보여서 이렇게 확정했다 / 결과적으로 param 2개는 위 결과에 의해서 저렇게 설정하고, 3개는 고정시켜서 하면서 실험을 진행했다"
- **빨간 박스**: compression ratio별 trend
  > "main result도 그렇고, loss ablation도 그렇고 r(condensation ratio)에 따라서 비교 흐름이 보였으면 좋겠다"
- **빨간 박스**: Computational cost 분석 (가장 중요)
  > "지금 모델(HetGC)에서의 시간복잡도, parameter 개수, student에서의 학습시간 및 condense 시간비교 / 우리 방법이 acc는 좋지만 condense할때 시간이 많이 걸릴수도 있고, acc만 보여주면 절반만 보여주는 것 같은거지 / parameter에 대해서 언급할 때는 big-O notation으로 analytical하게 언급만 하고, 보여주는건 실험에 걸린 시간으로서 보여줄 수 있지"

#### p18 — Limitations + 추가 실험
- **빨간 박스**: Selected node interpretability future work
  > "Future work로 우리가 select한 노드들이 실제로 중요한 변수인지 해석하는 과정을 넣으면 좋으려나?"

---

### 1.2 카테고리별 재배치

#### A. Notation 친절성 (글쓰기 위주, 작은 작업)

| ID | 항목 | 위치 | 작업 |
|---|---|---|---|
| A-1 | Synthetic graph 정의 박아두기 | ch3.1 도입 | "condensation 과정에서 학습되어 update되며 최종 output이 되는 graph" 한 문장 |
| A-2 | "노드에 값이 있다"의 의미 | ch3.1 표기 | 노드 = (index, feature, label) triple로 정의 |
| A-3 | $\lambda$ 범위 검증 + GCN propagation 표기 수정 | ch3.5.2 / 슬라이드 p9 | $\tilde{\mathbf{A}} = \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$로 정정 |
| A-4 | $\mathbf{A}[V_s, V_s]$ fancy indexing 명시 | ch3.4 | mask $\mathbf{m}$, $(\mathbf{A}[V_s,V_s])_{ab} = A_{i_a i_b}$ 풀어 쓰기 |
| A-5 | $K$가 truncated 명시 | ch3.3.1 / 슬라이드 p11 | 에너지 보존 식 슬라이드에 추가 |
| A-6 | $g(\lambda_k)$를 상수로 표기하거나 ablation | ch3.3.2 | spectral_importance: $g=1$, spectral_hetero: $\alpha=0.3, \beta=0.4$로 숫자 명시 |
| A-7 | $\mathcal{L}_{\text{dm}}$ 직관 설명 | ch3.5.1 도입 | "class별 cluster의 모양 자체를 매칭" 한 줄 |

#### B. Loss 정당화 (citation으로 갈음)

| ID | 항목 | 위치 | 작업 |
|---|---|---|---|
| B-1 | $\mathcal{L}_{\text{spec}}$ 가중치 (0.5, 0.3) 정당화 | ch3.5.2 + appendix | $w_{L^3} \in \{0, 0.3, 0.5, 1.0\} \times w_{L_F} \in \{0, 0.1, 0.3, 0.5\}$ ablation 추가 |
| B-2 | $\operatorname{tr}(\mathbf{L}^k)$ moment matching 인용 | ch3.5.2 | Cohen-Steiner+18, Tsitsulin+18,20, NetLSD 등 |
| B-3 | 4차 이상 moment 제외 이유 재작성 | ch3.5.2 stabilization | 메모리 언급 삭제, 선행 연구 인용으로 대체 |

#### C. 실험 framing (가장 큰 보강 영역)

| ID | 항목 | 위치 | 작업 |
|---|---|---|---|
| C-1 | GPRGNN evaluator 정당화 | ch3.6 / ch4.1 | "heterophily-capable evaluator의 가장 단순한 representative" 단락 |
| C-2 | 추가 evaluator 실험 (APPNP, ASGC, H2GCN) | ch4 부록 | 새 실험 필요 |
| C-3 | "Evaluator vs Prediction model" 표기 통일 | 전체 | "downstream model" 또는 "student/evaluator" |
| C-4 | Accuracy metric caption에 명시 | ch4 모든 표 | "Test accuracy (%) for node classification, mean ± std over 5 seeds" |
| C-5 | Hyperparameter setup section 신설 | ch4.2 (NEW) | preliminary experiment + critical/non-critical 구분 |
| C-6 | Compression ratio sweep figure | ch4.4 (NEW) | x=r, y=acc 라인 그래프 + loss ablation도 r별 |
| C-7 | Computational cost section (필수) | ch4.7 (NEW) | wall-clock + Big-O + memory + param count |
| C-8 | Selected node interpretability | ch6 future work | GNNExplainer/SubgraphX 적용 제안 |

#### D. Limitations + Conclusion

| ID | 항목 | 위치 | 작업 |
|---|---|---|---|
| D-1 | parameter sensitivity 추가 | Limitations | dataset-sensitive hyperparameter 식별 |
| D-2 | 강한 heterophily 한계 | Limitations | roman-empire/amazon-ratings에서의 한계 |

---

### 1.3 우선순위 매트릭스

| 우선도 | 항목 | 추정 작업량 | 의존성 |
|---|---|---|---|
| 🔴 1 | C-7. Computational cost section 신설 | 큼 (실험 추가) | 별도 측정 스크립트 필요 |
| 🔴 2 | C-5. Hyperparameter setup section + ablation | 큼 | B-1과 묶어서 진행 |
| 🔴 3 | C-6. Compression ratio sweep figure | 중간 | 기존 16c, 17a 결과로 1차 작성 가능 |
| 🟡 4 | A-1~A-7. Notation 보강 | 작음 (글쓰기) | 독립 |
| 🟡 5 | C-1, C-2. Evaluator 정당화 + 추가 evaluator | 중간 (실험) | APPNP/ASGC pretrain 필요 |
| 🟢 6 | B-2, B-3. Citation 보강 + 메모리 언급 제거 | 작음 | 독립 |
| 🟢 7 | D-1, D-2. Limitations 보강 | 작음 | 독립 |

---

## 2. Notation 재구성

### 2.1 $\mathbf{D}$, $\mathbf{D}_{\text{sub}}$, $\mathbf{D}_{\text{syn}}$의 정확한 정의 (가장 흔한 혼동)

#### 핵심 — $\mathbf{D}$는 인접행렬의 대각이 아니다

undirected unweighted graph $\mathcal{G} = (V, E)$에서:

$$\mathbf{A}_{ij} = \begin{cases} 1 & \text{if } (i, j) \in E \\ 0 & \text{otherwise} \end{cases}$$

- **$\mathbf{A}$의 대각** $\mathbf{A}_{ii}$: self-loop 유무 (보통 0)
- **차수** $d_i$: 노드 $i$의 이웃 수 = $\sum_j \mathbf{A}_{ij}$ (행 합)
- **차수 행렬** $\mathbf{D}$: 차수들을 대각에 모은 별개의 대각행렬
  $$\mathbf{D}_{ii} = d_i = \sum_j \mathbf{A}_{ij}, \quad \mathbf{D}_{ij} = 0 \;(i \ne j)$$

→ **$\mathbf{D}$는 $\mathbf{A}$의 대각 추출이 아니라, 행 합을 대각에 채운 행렬**이다.
→ self-loop이 없으면 $\mathbf{A}$의 대각은 0이지만 $\mathbf{D}$의 대각은 0이 아님.

#### 예시

3-노드 path graph 1—2—3:

$$\mathbf{A} = \begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 1 \\ 0 & 1 & 0 \end{pmatrix}, \qquad \mathbf{D} = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 1 \end{pmatrix}$$

#### Subgraph 차수 행렬 $\mathbf{D}_{\text{sub}}$

$$(\mathbf{D}_{\text{sub}})_{ii} = \sum_j |(\mathbf{A}_{\text{sub}})_{ij}|$$

- $\mathbf{A}_{\text{sub}} = \mathbf{A}[V_s, V_s]$의 **행 합**을 대각에 모은 차수 행렬
- 절댓값은 학습 단계의 signed adjacency를 위한 안전판 (raw_subgraph 모드에서는 0/1이므로 무의미)

**중요**: $\mathbf{D}_{\text{sub}} \ne \mathbf{D}[V_s, V_s]$
- $\mathbf{D}[V_s, V_s]$: 원본 차수의 부분 — 노드 $i$의 **원본 그래프 전체**에서의 차수
- $\mathbf{D}_{\text{sub}}$: subgraph **내부에서**의 차수 — 외부로 가는 edge가 잘렸으므로 일반적으로 더 작음

→ ch3.4의 *"induced subgraph는 원본 그래프에서 바깥쪽 edge를 절단하므로 정규화 차수($\mathbf{D}$)가 달라지고"*가 정확히 이 의미.

#### $\mathbf{D}_{\text{syn}}$

학습 가능한 synthetic adjacency $\tilde{\mathbf{A}}$에 대해:

$$(\mathbf{D}_{\text{syn}})_{ii} = \max\!\Big(\sum_j |\tilde{\mathbf{A}}_{ij}|,\, 10^{-4}\Big)$$

- floor $10^{-4}$: $\tilde{\mathbf{A}}$의 모든 원소가 0에 가까울 때 $\mathbf{D}^{-1/2}$이 폭발하는 것을 막음 (§19 fix)

### 2.2 각 Stage별 정확한 입출력 표

| Stage | Input | Output | 비고 |
|---|---|---|---|
| **Stage 1** | $\mathcal{G}$, $r$ | $V_s \subset V$, $n_s$, $(\mathbf{U}_K, \boldsymbol{\Lambda}_K)$ | $V_s$가 핵심 출력. eigenpair는 raw_subgraph 모드에서 미사용 |
| **Stage 2** | $V_s$, $(\mathbf{A}, \mathbf{X}, \mathbf{Y})$ | $\mathbf{A}_{\text{sub}}, \mathbf{X}_{\text{sub}}, \mathbf{Y}_{\text{sub}}$ | $\mathbf{A}[V_s, V_s]$ fancy indexing |
| **Stage 3** | Stage 2 output | $\mathbf{A}', \tilde{\mathbf{X}}', \mathbf{Y}_{\text{sub}}$ | $\mathbf{Y}_{\text{sub}}$는 학습되지 않음 |

### 2.3 학습 가능 파라미터별 gradient 출처

| 파라미터 | $\mathcal{L}_{\text{dm}}$ | $\mathcal{L}_{\text{spec}}$ | $\mathcal{L}_{\text{het}}$ |
|---|:---:|:---:|:---:|
| $\tilde{\mathbf{X}}$ (synthetic feature) | ✅ | ❌ | ❌ |
| $\mathbf{c}$ (spectral edge coeff) | ❌ | ✅ | ✅ |

→ 두 파라미터의 학습 경로가 깔끔히 분리. `dm_only` ≡ `raw_subgraph`인 이유와 직접 연결.

### 2.4 $\mathcal{L}_{\text{het}}$의 두 그래프

$$\mathcal{L}_{\text{het}} = \big(h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}})\big)^2$$

| 그래프 | adjacency | label |
|---|---|---|
| $\mathcal{G}_{\text{orig sub}}$ | $\mathbf{A}_{\text{sub}}$ (Stage 2, frozen) | $\mathbf{Y}_{\text{sub}}$ |
| $\mathcal{G}_{\text{syn}}$ | $\tilde{\mathbf{A}}$ (Stage 3, learnable) | $\mathbf{Y}_{\text{sub}}$ (동일) |

**핵심**: 노드 집합과 라벨은 동일, **adjacency만 다름**. 라벨은 학습되지 않으므로 $\mathbf{1}[y_i \ne y_j]$는 상수 mask.

---

## 3. 이후 작업 Process

### 3.1 작업 순서 (의존성 기반)

```
Phase 1: 글쓰기만으로 가능 (1주)
├── A-1 ~ A-7: Notation 보강 (ch3 전체)
├── B-2, B-3: Citation 추가 + 메모리 언급 삭제
├── C-3: 표기 통일 (Evaluator/Student/Prediction model)
├── C-4: Table caption 정비
└── D-1, D-2: Limitations 보강

Phase 2: 기존 결과 재활용 + 추가 정리 (1~2주)
├── C-5: Hyperparameter setup section (4.2)
│   └── 의존: 16a/16b, 18a 기존 결과 재정리
├── C-6: Compression ratio sweep figure (4.4)
│   └── 의존: 15a, 16c, 17a 기존 결과 재정리
└── B-1: Spec loss 가중치 ablation
    └── 의존: 새 grid 실험 필요 (작은 dataset에서)

Phase 3: 새 실험 (2~3주)
├── C-7: Computational cost section (4.7)
│   ├── wall-clock 측정 스크립트 (condensation + student)
│   ├── peak GPU memory 측정
│   ├── parameter count 측정
│   └── 모든 baseline + HetGC 6 dataset
└── C-2: 추가 evaluator (APPNP, ASGC)
    └── 의존: 새 student 학습 코드 + pretrain

Phase 4: Future work + Polish (1주)
├── C-8: Selected node interpretability (개념만)
└── 최종 통합 review
```

### 3.2 Phase 1 — 글쓰기 작업 상세 (ch3 수정 사항)

#### ch3.1 도입부 추가
```
"기존 GC 계열의 synthetic graph는 fully-parameterised dense
($\mathbf{A}', \mathbf{X}'$)로 정의되며, optimization을 통해 update되어
최종 output condensed graph가 된다. 즉 synthetic graph 자체가
중간 표현이자 최종 산물이다. 본 연구는 이 패러다임을 real subgraph
preservation으로 전환한다."
```

#### ch3.1 표기 추가
```
"각 노드 $i$는 ① $\{1, \ldots, N\}$의 정수 index, ② feature vector
$\mathbf{x}_i = \mathbf{X}[i] \in \mathbb{R}^F$, ③ class label
$y_i \in \{0, \ldots, C{-}1\}$의 세 가지 정보를 갖는다."
```

#### ch3.4 — A[V_s, V_s] 풀어 쓰기
```
"$\mathbf{A}[V_s, V_s] \in \{0,1\}^{n_s \times n_s}$는 numpy/MATLAB
스타일 fancy indexing을 의미한다. $V_s = \{i_1, \ldots, i_{n_s}\}$일 때
$(\mathbf{A}[V_s, V_s])_{ab} = A_{i_a i_b}$로 정의되며, 이는 boolean
mask $\mathbf{m} \in \{0,1\}^N$ ($m_i = 1 \iff i \in V_s$)에 대해
$\mathbf{m}\mathbf{m}^\top \odot \mathbf{A}$의 0이 아닌 행/열만 추출한
결과와 같다."
```

#### ch3.5.1 직관 한 줄 추가
```
"$\mathcal{L}_{\text{dm}}$의 직관: 노드별 feature 값은 dataset마다
천차만별이지만, **같은 class끼리 묶어서 평균/분산을 보면** condensed
graph가 원본의 class별 분포 형태(클러스터 모양)를 그대로 따라가도록
강제한다."
```

#### ch3.5.2 stabilization 단락 재작성 (메모리 언급 삭제)
```
"4차 이상의 moment는 graph spectrum descriptor 문헌에서 일관되게
보고되듯, 정보 기여도가 작고 numerical conditioning이 악화된다
(Cohen-Steiner et al., 2018; Tsitsulin et al., 2018, 2020). 본 연구는
이에 따라 $k \in \{2, 3\}$로 한정하며, 부록 X의 ablation에서 $k=4$
추가가 평균 -0.X pp 변화로 marginal함을 확인했다."
```

#### Citation list 추가
- Cohen-Steiner et al. KDD 2018 — "Approximating the Spectrum of a Graph"
- Tsitsulin et al. KDD 2018 — "NetLSD: Hearing the Shape of a Graph"
- Tsitsulin et al. KDD 2020 — "FREDE: Anytime Graph Embeddings"
- Donnat & Holmes Annals of Applied Stats 2018 — "Tracking Network Dynamics"

### 3.3 Phase 2 — Hyperparameter section 작성 (ch4.2)

#### 5개 parameter의 critical/non-critical 분류

| 그룹 | parameter | 결정 방법 | 결정값 |
|---|---|---|---|
| **Fixed (3)** | $\eta$ (energy retention) | preliminary on cora/squirrel | 0.95 |
| | $w_{L^3}$ (spec loss weight) | grid ablation | 0.5 |
| | $w_{L_F}$ (Frobenius weight) | grid ablation | 0.3 |
| **Tuned (2)** | $\lambda_{\text{spec}}$ | dataset-type별 sweep | hetero: 1, homo: 1 |
| | $\lambda_{\text{het}}$ | dataset-type별 sweep | hetero: 1, homo: 0~1 |

#### 작성 framing
```
"본 절에서는 main experiment 전 preliminary 단계에서 결정된
hyperparameter를 정리한다.

5개 parameter 중 3개($\eta, w_{L^3}, w_{L_F}$)는 작은 dataset
(cora, squirrel)에서의 preliminary grid sweep 결과 critical
sensitivity가 작아 모든 dataset에서 동일한 값으로 고정하였다
(부록 X). 나머지 2개($\lambda_{\text{spec}}, \lambda_{\text{het}}$)는
dataset type(homo/hetero)에 따라 sweep을 수행하여 결정하였다
(Table 4.X). Main result(§4.3)는 이 결정 결과를 기반으로 한다."
```

### 3.4 Phase 3 — Computational cost 측정 (ch4.7)

#### 측정 항목

| 항목 | 측정 방법 |
|---|---|
| Condensation wall-clock (s) | `time.perf_counter()` for `run_strategy_with_student.py` Stage 1+2+3만 |
| Student training wall-clock (s) | Stage student loop 분리 측정 |
| Peak GPU memory (MB) | `torch.cuda.max_memory_allocated()` |
| Learnable param count | $\tilde{\mathbf{X}}$ ($n_s \times F$) + $\mathbf{c}$ ($K$) 합산 |
| Total time (s) | condensation + student |

#### Big-O complexity table (ch3.7.1 끌고 옴)

| Stage | Time | Space |
|---|---|---|
| Stage 1 (full eigh, $N \le 5K$) | $O(N^3)$ | $O(N^2)$ |
| Stage 1 (LOBPCG, $N > 5K$) | $O(N K^2 + \tau K^3)$ | $O(NK)$ |
| Stage 2 (sparse) | $O(\operatorname{nnz}(\mathbf{A}))$ | $O(\operatorname{nnz}(\mathbf{A}_{\text{sub}}))$ |
| Stage 3 ($T = 1000$) | $O(T \cdot n_s^2 F)$ | $O(n_s^2 + n_s F)$ |
| Student training ($T_s = 3000$) | $O(T_s \cdot n_s F^2)$ | $O(n_s F)$ |

#### Baseline 대비 표 (예시)

| Method | Condensation (s) | Student (s) | Peak Mem (MB) | # Params | Big-O |
|---|---|---|---|---|---|
| GCond | TBD | TBD | TBD | $O(n_s^2 + n_s F)$ | $O(T \cdot N \cdot F^2)$ |
| DosCond | TBD | TBD | TBD | $O(n_s^2 + n_s F)$ | $O(T \cdot N \cdot F^2)$ |
| **HetGC** | **30~90** | TBD | TBD | $O(n_s F + K)$ | $O(N^3 + T \cdot n_s^2 F)$ |

→ 현재 HetGC condensation은 dataset별 30~90s (CLAUDE.md 기록). Baseline 측정은 별도 스크립트 필요.

### 3.5 ch4 전체 재구성 권장 구조

```
4. Experiments
├── 4.1 Datasets & Setup
│   └── 4.1.1 Why GPRGNN as evaluator (NEW)
├── 4.2 Hyperparameter Determination (NEW)
│   ├── 4.2.1 Fixed parameters
│   └── 4.2.2 Tuned parameters
├── 4.3 Main Result (Table 1: GPRGNN eval)
├── 4.4 Compression Ratio Sweep (NEW)
│   └── Figure: r vs accuracy, 6 datasets × 5 methods
├── 4.5 Loss Ablation
├── 4.6 Backbone Sensitivity (GCN evaluator)
├── 4.7 Computational Cost Analysis (NEW)
│   ├── 4.7.1 Big-O complexity
│   └── 4.7.2 Wall-clock & memory comparison
└── 4.8 Additional Evaluators (NEW, optional)
    └── APPNP, ASGC results
```

### 3.6 Phase 4 — Future work section

```
"본 연구의 자연스러운 확장 방향:

1. Selected node interpretability — Stage 1에서 선택된 $V_s$가
   실제로 분류에 결정적인 노드인지 GNNExplainer (Ying et al., 2019),
   SubgraphX (Yuan et al., 2021) 등 사후 attribution 방법으로 검증.

2. Sparse-only path 확장 — 현재 Stage 2의 spectral_hetero가 dense
   $O(N^2)$ 메모리를 요구하여 Flickr 등 대규모 그래프에서 OOM. Sparse
   reformulation으로 해결 가능 (§3.7.1 footnote).

3. Heterophily 극단 dataset — roman-empire 등 매우 강한 heterophily
   에서는 본 방법의 가정이 약화됨 (§4.X). Adaptive node selection
   weighting의 도입을 향후 연구로 남김."
```

---

## 4. 다음 미팅 전까지의 체크리스트

- [ ] Phase 1 (글쓰기) 완료 — ch3 notation 보강, citation 추가
- [ ] Phase 2-A — Hyperparameter setup section 초안 작성
- [ ] Phase 2-B — Spec loss 가중치 ablation 실험 (작은 dataset에서)
- [ ] Phase 2-C — Compression ratio sweep figure 1차본
- [ ] Phase 3-A — Computational cost 측정 스크립트 작성
- [ ] Phase 3-B — Baseline (GCond, DosCond, Random, Herding) 시간/메모리 측정
- [ ] Phase 3-C — APPNP/ASGC evaluator 추가 실험
- [ ] Phase 4 — Future work / Limitations 보강
- [ ] 슬라이드 정정 (p9 GCN propagation 표기, p11 K truncation 추가, $g(\lambda_k)$ 숫자화)

---

## 5. 참고 자료 위치

- 원본 미팅 PDF: `thesis/meeting/meeting_file_0501/KJH_research_Progress_0430_after_feedback.pdf`
- 직전 미팅 PDF: `thesis/meeting/meeting_file_0501/junehyun_meeting_0501.pdf`
- Methodology 문서: `thesis/chapters/ch3_methodology.md`
- Abstract: `thesis/chapters/en/abstract_en.md`
- Final test 결과: `SPECGC/final_test_0421.md`
- Session 24/25/26 로그: `SPECGC/session_25.md`
- 실험 CSV 위치: `logs/student_test_log/<실험명>/results.csv`
