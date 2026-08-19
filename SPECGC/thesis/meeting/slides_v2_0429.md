---
marp: true
theme: default
paginate: true
size: 16:9
header: 'HetGC — Heterophily-Aware Graph Condensation (v2)'
footer: 'Advisor Meeting · 2026-04-29'
style: |
  section { font-size: 23px; }
  h1 { font-size: 38px; }
  h2 { font-size: 30px; }
  h3 { font-size: 24px; }
  table { font-size: 17px; margin-left: auto; margin-right: auto; }
  pre { font-size: 15px; }
  .small { font-size: 17px; }
  .accent { color: #c00; }
---

<!-- _class: lead -->
# HetGC: Heterophily-Aware Graph Condensation
### Real Subgraph Preservation Beyond GCN-Centric Condensation

교수님 미팅 자료 (심화 버전)  
2026-04-29

---

## 1) Graph Condensation (GC)란?

- 목표: 원본 그래프 $\mathcal{G}$를 작은 그래프 $\mathcal{G}'$로 압축
- 조건: $\mathcal{G}'$에서 학습한 GNN 성능이 $\mathcal{G}$에서 학습한 성능과 최대한 유사
- 효용: 하이퍼파라미터 탐색, 아블레이션, 백본 비교 시 반복 학습 비용 절감
- 핵심 질문: "작게 줄이되, 어떤 정보를 반드시 남겨야 하는가?"

$$
\text{Train on } \mathcal{G}' \quad \Rightarrow \quad \text{Test on original split of } \mathcal{G}
$$

---

## 2) GC 방법론 분류 (큰 그림)

| 축 | 대표 접근 | 질문 |
|---|---|---|
| Gradient Matching | GCond 계열 | "원본 gradient를 합성 그래프로 모사할 수 있는가?" |
| Distribution Matching | DM 계열 | "원본 통계를 합성 데이터가 유지하는가?" |
| Trajectory Matching | 장기 학습 경로 매칭 | "최적화 trajectory를 따라갈 수 있는가?" |

- Survey 관점의 공통 평가축: effectiveness / generalization / efficiency / fairness / robustness
- 실제 구현은 대부분 **GCN inner-loop 의존**이라는 공통점 보유

---

## 3) 최근 SOTA 맥락

| Method | Condensed Graph 생성 | Inner Backbone | 비고 |
|---|---|---|---|
| GCond | synthetic $A',X'$ 학습 | GCN | 고전 baseline |
| DosCond | distribution 최적화 | GCN | GCond 확장 |
| SimGC | synthetic + 추가 설계 | GCN 계열 | 본 논문 main 비교에서는 제외 |
| GCRD (TPAMI'26) | refining + fine-grained DM | GCN | heterophily 1개(Squirrel)만 검증 |

핵심 관찰: **"강한 성능"과 "GCN 친화성"이 함께 나타남**

---

## 4) 한계 1: 왜 GCN backbone 의존이 문제인가?

기존 파이프라인:

```text
Original Graph -> GCN inner-loop -> synthetic A', X' -> Student train/test
```

- synthetic graph가 GCN message passing에 유리한 방향으로 형성
- 결과적으로 low-pass bias가 축약 그래프에 내재화
- heterophily에서 필요한 high-frequency 구조 신호가 약화될 위험

---

## 5) 한계 2: homophily 가정의 암묵적 전제

- Homophily 그래프: 인접 노드가 같은 라벨일 확률이 높음
- GCN의 smoothing이 유리하게 작동
- Heterophily 그래프: 이웃 라벨 불일치가 많아 단순 smoothing이 정보 손실 유발

요점:

> 기존 GC는 "GCN이 잘 풀 수 있는 축약 그래프"는 만들지만,  
> "heterophily 신호를 보존한 축약 그래프"는 보장하지 못함

---

## 6) 한계 3: 정량 gap (Hook Slide)

| Dataset | Type | Full Graph GNN | GCond (r=0.05) | Gap |
|---|---|---:|---:|---:|
| Cora | Homophily | ~87% | ~77% | -10pp |
| Chameleon | Heterophily | ~65% | ~33% | **-32pp** |
| Wisconsin | Heterophily | ~80% | ~48% | **-32pp** |

- homophily에서는 "감소하지만 유지"
- heterophily에서는 "핵심 구조 신호 붕괴"

---

## 7) Homophily vs Heterophily 정의

$$
h(\mathcal{G})=\frac{\sum_{ij}|A_{ij}|\mathbf{1}[y_i \ne y_j]}{\sum_{ij}|A_{ij}|}
$$

- $h(\mathcal{G}) \approx 0$: homophily 성향 (동일 클래스 연결 위주)
- $h(\mathcal{G}) \approx 1$: heterophily 성향 (이질 클래스 연결 위주)

본 연구의 관점:

- heterophily ratio는 보조지표가 아니라 **보존 대상 자체**

---

## 8) Spectral 관점에서의 차이

- Low-frequency 성분: smooth signal, homophily에서 유효
- High-frequency 성분: 라벨 경계/비평활 신호, heterophily에서 중요

HetGC의 설계 방향:

1. real subgraph를 유지해 원본 topology를 직접 상속
2. Laplacian power moment로 spectral 특성을 직접 정합
3. cross-class edge fraction을 명시적 제약으로 유지

---

## 9) Dataset 성향 (발표용 정리)

| Group | Datasets | 해석 포인트 |
|---|---|---|
| Homophily 중심 | Cora, Citeseer, Pubmed | low-pass 가정이 상대적으로 유효 |
| Heterophily 중심 | Squirrel, Chameleon, Actor, Wisconsin | high-frequency/경계 신호 보존 필수 |

- 본 연구의 주 주장 검증 구간: heterophily 4개 + homophily 2개 동시
- 특정 한쪽 데이터만 유리한 cherry-pick을 지양

---

## 10) HetGC 전체 파이프라인

```text
Stage 1: Spectral Node Selection
    -> Stage 2: Real Subgraph Extraction
    -> Stage 3: L_dm + L_spec + L_het optimization
    -> Student GPRGNN training
```

- Teacher/KD 없이 3-term 손실 기반 condensation
- 핵심 차별점: synthetic adjacency 생성 대신 induced subgraph 보존

---

## 11) Stage 1: Spectral Node Selection

정규화 Laplacian:

$$
\mathbf{L}=\mathbf{I}-\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}
$$

truncated eigendecomposition 후 score:

$$
s_i=\sum_{k=1}^{K}|\mathbf{U}_K[i,k]|^2 g(\lambda_k), \quad V_s=\text{top-}n_s\{s_i\}
$$

노드 수:

$$
n_s=\max(\lceil rN \rceil, 3C, 10)
$$

---

## 12) Stage 2: Real Subgraph Extraction (핵심)

$$
\mathbf{A}_{sub}=\mathbf{A}[V_s,V_s],\quad
\mathbf{X}_{sub}=\mathbf{X}[V_s],\quad
\mathbf{Y}_{sub}=\mathbf{Y}[V_s]
$$

기존 GC와 본질적 차이:

- GCond/DosCond: learnable dense synthetic adjacency
- HetGC: **원본 edge를 부분행렬로 보존 (frozen topology)**

의미:

- 원본 spectral/topological 구조를 직접 상속
- condensation 단계의 backbone bias 완화

---

## 13) Stage 3-1: Distribution Matching ($\mathcal{L}_{dm}$)

클래스 조건부 feature 1차/2차 모멘트 정합:

$$
\mathcal{L}_{dm}
=\frac{1}{C}\sum_c\left(
\|\mu_c^{syn}-\mu_c^{orig}\|_2^2
+0.1\|\sigma_c^{2,syn}-\sigma_c^{2,orig}\|_2^2
\right)
$$

- GNN forward embedding이 아닌 **raw feature 통계 직접 매칭**
- backbone-free condensation 신호 제공

---

## 14) Stage 3-2: Spectral Matching ($\mathcal{L}_{spec}$)

$$
\mathcal{L}_{spec}
=\tilde m\!\left(\frac{\mathrm{Tr}(L_{syn}^2)}{n_s}\right)
+0.5\,\tilde m\!\left(\frac{\mathrm{Tr}(L_{syn}^3)}{n_s}\right)
+0.3\,\tilde m\!\left(\frac{\|L_{syn}\|_F}{n_s}\right)
$$

- trace-power moment 사용: 매 epoch eigendecomposition 없이 계산 가능
- $\mathrm{Tr}(L^3)$ 항이 heterophily 관련 비대칭/고주파 signature에 민감

---

## 15) Stage 3-3: Heterophily Matching ($\mathcal{L}_{het}$)

$$
h(\mathcal{G})=\frac{\sum_{ij}|A_{ij}|\mathbf{1}[y_i\ne y_j]}{\sum_{ij}|A_{ij}|},
\quad
\mathcal{L}_{het}=(h(\mathcal{G}_{syn})-h(\mathcal{G}_{orig\_sub}))^2
$$

총 손실:

$$
\mathcal{L}
=\mathcal{L}_{dm}
+\lambda_{spec}\mathcal{L}_{spec}
+\lambda_{het}\mathcal{L}_{het}
$$

- cross-class edge fraction 자체를 보존 대상으로 명시화

---

## 16) 논리적 타당성 검토 (Proposition)

**Proposition 1 (Spectral Inheritance)**  
induced subgraph Laplacian 고유값은 Cauchy interlacing을 만족  
$\Rightarrow$ 원본 spectrum의 부분 구조를 이론적으로 상속

**Proposition 2 (Power-Sum Equivalence)**  
$\mathrm{Tr}(L^k)=\sum_i\lambda_i^k$ + Newton's identity  
$\Rightarrow$ trace-power matching은 eigenvalue matching과 정보적으로 정합

**정직한 해석 (bypass mode)**  
`raw_subgraph`에서는 spectral coefficient 경로가 동결되어 $\mathcal{L}_{spec},\mathcal{L}_{het}$의 adjacency 경로 gradient가 사실상 0에 수렴.  
즉 일부 데이터셋에서는 "Stage1+2+DM"만으로도 강력함을 의미.

---

## 17) Experiment Setup

- Datasets: Cora, Citeseer, Squirrel, Chameleon, Actor, Wisconsin
- Compression: 일반 0.01/0.05/0.10, 소규모 데이터는 floor 정책 적용
- Seeds: 42, 100, 200, 300, 400
- Baselines: Random, Herding, GCond, DosCond
- Evaluator(Main): GPRGNN (heterophily-capable)

평가 프로토콜:

$$
\text{Condense on training data} \rightarrow \text{Train student on } \mathcal{G}' \rightarrow \text{Test on original split}
$$

---

## 18) Main Result (GPRGNN evaluator)

**18/18 조합 전체 승리**, 평균 **+18.6pp**

| Dataset | HetGC best | Best baseline | Gap |
|---|---:|---:|---:|
| Squirrel | 51.45 | 26.82 | +24.63 |
| Chameleon | 58.86~65.57 | 32.13~39.40 | +23~27 |
| Actor | 39.84 | 31.35 | +8.49 |
| Wisconsin | 90.59~92.94 | 57.06~64.12 | +28~34 |
| Cora | 90.10 | 72.18~77.60 | +12~18 |
| Citeseer | 82.74 | 69.45~73.16 | +9~13 |

---

## 19) GCRD(TPAMI 2026)와 직접 비교

| 측면 | GCRD | HetGC |
|---|---|---|
| 핵심 구조 | eigenbasis 기반 synthetic 재구성 | real induced subgraph |
| heterophily 검증 | Squirrel 1개 | Squirrel/Chameleon/Actor/Wisconsin 4개 |
| split | transductive 130/130/4941 | geom-gcn split(hetero), planetoid split(homo) |
| evaluator main | GCN | GPRGNN |
| 코드 공개 | 미공개(현재) | 공개 예정 |

핵심 메시지:

- GCRD는 이론 강점, HetGC는 heterophily benchmark 폭과 개선폭 강점
- 두 방법은 "동일 계열 개선"보다 "패러다임 차이"로 비교하는 것이 타당

---

## 20) Loss Ablation

| Setting | Cora (r=0.05) | Actor (r=0.05) |
|---|---:|---:|
| dm_only | ~89~90 | 30대 초중반 |
| het_only | ~89~90 | 38 내외 |
| spec_only | ~89~90 | 38 내외 |
| spec_het | ~89~90 | 38~39+ |

해석:

- Cora(homo): loss 조합 영향 미미(안정적 수렴)
- Actor(hetero): spec/het 계열이 dm_only 대비 +5~9pp
- heterophily 구간에서 구조 보존 손실의 실질 기여 확인

---

## 21) Limitations

1. **GCN evaluator 민감도**  
   GCN 기준 평균 약 -3pp: backbone mismatch의 자연스러운 trade-off
2. **대규모 그래프 확장성**  
   Flickr($N\approx89$K)에서 일부 dense 경로 OOM
3. **분산 이슈 구간**  
   Chameleon 특정 압축률에서 seed variance 확대

결론:

> "모든 evaluator에서 동일 SOTA"보다  
> "heterophily-capable evaluator에서 일관 우위"가 더 정직한 claim

---

## 22) 추가 실험 단계 2~4 + 질의사항

### 다음 실행 항목 (우선순위)
- (2) Spectrum visualization **완료** (Figure 4로 통합)  
  - orig vs HetGC-spec_het vs HetGC-raw vs GCond eigenvalue histogram
- (3) Heterophily ratio before/after **완료** (Table 4)  
  - $h(\mathcal{G}_{orig})$, $h(\mathcal{G}_{HetGC})$, $h(\mathcal{G}_{GCond})$ 정량 비교
- (4) Heterophily-aware evaluator 추가  
  - ASGC 기반 cross-evaluator 검증

### 교수님께 질문
1. 학위논문 main claim 강도: heterophily-focused vs broader GC claim
2. 단기 우선순위: Figure 4 기반 h-ratio 보강 vs ASGC evaluator 확장
3. 투고 전략: thesis 중심 정리 후 conference/journal 분화 여부

