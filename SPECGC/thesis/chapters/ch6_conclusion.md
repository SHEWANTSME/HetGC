# Chapter 6. 결론 및 향후 연구 (Conclusion & Future Work)

## 6.1 본 연구의 요약

본 연구는 **heterophily 그래프에서의 graph condensation** 이라는 미개척 영역을
대상으로 하여, 기존 GC 패러다임이 갖는 두 가지 근본적 한계 — (i) GCN inner-loop
의존, (ii) homophily 가정 — 를 동시에 극복하는 방법론 **HetGC** 를 제안하였다.

### 6.1.1 핵심 디자인 요약

HetGC 의 세 stage 와 각각의 design choice:

| Stage | Design choice | 정당화 |
|---|---|---|
| 1. Spectral Node Selection | spectral_importance / random + min-node floor | 원본 그래프의 topology 우선 보존 |
| 2. Real Subgraph Extraction | $\mathbf{A}' = \mathbf{A}[V_s, V_s]$ (induced) | **Proposition 1** (Cauchy interlacing) — spectrum lossless 부분 상속 |
| 3. Heterophily-Aware Loss | $\mathcal{L}_{\text{dm}} + \lambda_{\text{spec}}\mathcal{L}_{\text{spec}} + \lambda_{\text{het}}\mathcal{L}_{\text{het}}$ | $\mathcal{L}_{\text{spec}}$: **Proposition 2** (Newton 항등식) — eigenvalue equivalence; $\mathcal{L}_{\text{het}}$: heterophily 정의 직접 매칭 |

핵심 차별점: **synthetic adjacency 를 만들지 않고** 원본의 induced subgraph 를 그대로
보존하면서 heterophily signature 를 명시적으로 매칭하는 손실로 condensation 을 수행
한다.

### 6.1.2 주요 실험 결과

**Main result** (Chapter 4 Table 1, GPRGNN evaluator):

- 6 datasets × 3 compression = 18 cells **모두에서 우승**
- 평균 격차 **+17.47 pp**, median +15.73 pp, 최대 +31.18 pp (Wisconsin)
- 통계적 유의성: Wilcoxon $p = 3.81 \times 10^{-6}$
- Wisconsin / Chameleon 제외한 보수적 12 cells 에서도 평균 +12.82 pp 로 두 자릿수
  우위 유지

**Cross-evaluator robustness** (Chapter 4 §4.6a):

| Evaluator | Architecture family | wins | mean Δ | $p$-value |
|---|---|:-:|:-:|:-:|
| GPRGNN | decoupled + hop-wise learnable γ_k | **18 / 18** | **+17.47 pp** | $3.81 \times 10^{-6}$ |
| APPNP | decoupled + fixed PPR + identity skip | 16 / 18 | +9.64 pp | $1.64 \times 10^{-4}$ |
| ASGC | decoupled + feature-wise learnable filter | 15 / 18 | +10.90 pp | $5.34 \times 10^{-5}$ |
| GCN | coupled transform-smooth + low-pass | 3 / 18 | -4.33 pp | (열위) |

GCN 이외의 backbone family 모두에서 일관된 우위. GCN 열위는 baseline 들이 GCN
inner-loop 에 over-fit 된 결과 (backbone-mismatch).

**Loss component contribution** (Chapter 4 §4.5):

- Cora (homo): 모든 loss 조합 ~89 % 수렴 → method 의 **정합성**
- Actor (hetero): spec_het 가 dm_only 대비 **+3 ~ +10 pp** → method 의 **component
  기여도**
- Heterophily ratio 직접 측정 (§4.5.5): actor 에서 dm_only $h_{\text{syn}} = 0.000$
  vs spec_het $h_{\text{syn}} = 0.147$ — $\mathcal{L}_{\text{het}}$ 의 메커니즘 직접 검증

---

## 6.2 본 연구의 함의 (Implications)

### 6.2.1 기존 GC literature 에 대한 시사점

본 연구는 GC literature 에 다음 시사점을 제공한다.

1. **GCN inner-loop 는 universal 하지 않다**. GCN 기반 합성 feature 는 GCN 이외의
   backbone 에서 무력화되며, heterophily 에서는 본질적으로 부적합하다. 향후 GC
   method 는 backbone 종속성을 명시적으로 다뤄야 한다.
2. **Synthetic adjacency 의 대안 — induced subgraph**. Cauchy interlacing 으로
   정당화되는 induced subgraph 는 합성 인접행렬이 갖지 못하는 spectrum 보존성을
   제공한다. 본 패러다임은 향후 GC 연구에서 탐색할 가치가 있다.
3. **Heterophily 는 GC 의 사각지대**. 표준 벤치마크 (Cora, Citeseer) 의 강한 결과
   가 일반화되지 않는다는 점을 본 연구가 정량적으로 드러냈다 (full GNN 65 % →
   GCond 33 % 의 chameleon).

### 6.2.2 Evaluator-aware framing 의 중요성

본 연구의 GPRGNN / APPNP / GCN 세 evaluator 비교는 GC literature 에서 일반적으로
경시되는 **"evaluator backbone 이 결과에 미치는 영향"** 의 정량적 증거를 제공한다.
"SOTA" 라는 주장은 항상 **어느 evaluator 에서** 인지를 명시해야 하며, 본 연구는
GCN-only evaluation 의 한계를 명확히 보여준다.

### 6.2.3 단순함의 가치

본 연구는 teacher GNN, knowledge distillation, multi-hop knowledge graph, complex
optimization 등 없이 **단일 1,000-epoch gradient loop** 로 SOTA 성능을 달성한다.
$\lambda_{\text{spec}} = \lambda_{\text{het}} = 1$ 이라는 단일 default 로 6 datasets
모두에서 일관된 결과를 얻는다 (Appendix F: 16-조합 sweep 에서 < 1.1 pp range).
복잡한 multi-stage 방법론 (GCRD 의 5 항 손실 등) 이 simplicity 보다 우월하다는
가정에 도전한다.

---

## 6.3 한계 (Limitations)

본 연구의 한계는 Chapter 5 §5.3 에서 상세히 다루었으며 핵심을 정리하면:

1. **Flickr 와 같은 대규모 그래프 ($N \ge 90$ K) OOM**. Stage 2 의 일부 연산이
   $O(N^2)$ 메모리를 요구. Sparse / Dense 결과의 수학적 동치성은 Appendix B에서 검증
   되었으므로, sparse-only path 추가로 해결 가능 (다음 절).
2. **GCN-only downstream 환경**. GCond / DosCond 가 GCN-specialized 이므로 GCN evaluator
   에서 본 method 가 평균 -4.33 pp 열위. Real subgraph + heterophily-aware loss 가
   GCN 의 fixed low-pass filter 와는 본질적으로 mismatched 이다.
3. **Min-node floor 의 영향**. 극저 압축 (r < 0.01) 에서 $\max(rN, 3C, 10)$ floor
   가 적용되어 명목 압축률이 실제와 다를 수 있다. 본 정책은 baseline 에도 동일
   적용되어 비교 공정성은 유지된다.
4. **이론 보장의 깊이**. Proposition 1 / 2 가 design choice 의 정합성을 보이지만,
   GCRD 의 Theorem 1 / 2 (decision boundary margin upper bound) 처럼 학습된 condensed
   graph 의 일반화 성능 자체를 bound 하는 결과는 제시하지 않는다.
5. **Heterophily 강도와 격차의 상관**. Wisconsin, Chameleon 의 큰 격차 (+33, +25 pp)
   은 baseline 의 random 수준 수렴 실패에 부분적으로 기인하므로 effect size 부풀림
   의 가능성이 있다. 보다 보수적 격차는 actor 의 +8.86 pp 로 해석해야 한다 (Chapter 5
   §5.1.3).
6. **Hyperparameter sensitivity 와 dataset-specific tuning**. 본 method 의 5 개
   parameter 중 3 개 ($\eta = 0.95,\; w_{L^3} = 0.5,\; w_{L_F} = 0.3$) 는 모든
   dataset 에서 동일한 값으로 fix 하여 작동하지만, 나머지 2 개
   ($\lambda_{\text{spec}}, \lambda_{\text{het}}$) 는 dataset 의 homophily / heterophily
   특성에 따라 미세 조정될 때 성능이 약간 향상된다 (§4.2). 본 논문은 default 값
   $\lambda_{\text{spec}} = \lambda_{\text{het}} = 1$ 을 모든 main 실험에 적용하여
   universal default 의 가능성을 실증하였으나, dataset-specific 미세 조정 ($\pm 0.5$
   ~ $\pm 1.0$ pp 추가 이득) 의 가능성은 향후 작업으로 남는다.
7. **극단 heterophily ($H \le 0.1$) 에서의 한계**. Roman-empire ($H = 0.05$),
   Amazon-ratings ($H = 0.38$ 이지만 18-class) 같은 strong-heterophily large-class
   benchmark (본 논문 메인 실험에는 미포함) 에서는 (i) GPRGNN teacher 자체가 4–20 %
   수준으로 near-random 이거나 (ii) feature-dominant 패턴이 spectral 손실보다
   강하게 작용하여 본 method 의 가정이 약화된다. 이러한 환경은 "spectral 구조 보존
   이 의미있게 작동하기 위한 sweet-spot" 의 외부에 위치하며, 별도의 adaptive
   weighting 또는 feature-only fallback 이 필요할 수 있다 (Chapter 6 §6.4.7 참조).

---

## 6.4 향후 연구 방향 (Future Work)

본 연구가 열어 놓은 후속 연구 방향:

### 6.4.1 Scalability — Sparse-Only Pipeline

Chapter 3 §3.7.1 에서 $\mathrm{spectral\_hetero}$ 와 일부 dense fallback 이
$O(N^2)$ 메모리를 요구하여 Flickr 에서 OOM 이 발생함을 확인하였다. Sparse path
의 동치성은 Appendix B에서 검증되었으므로 (모든 seed 에서 0.000 pp 차이), 다음 단계는
**전 path 의 sparse-only 구현**이다. 이를 통해 Flickr (89 K), Reddit (230 K),
ogbn-arxiv (170 K), ogbn-products (2.4 M) 등 대규모 벤치마크에서의 검증이 가능
해진다.

### 6.4.2 Backbone-Agnostic Refinement

본 method 는 GCN evaluator 에서 평균 -4.33 pp 열위이다 (Chapter 4 §4.4). 이는
**downstream 시스템이 GCN 에 고정된 환경**에서 본 method 의 사용성을 제한한다.
향후 연구로 다음 두 방향이 가능하다.

1. **GCN-friendly feature refinement**: condensed graph 의 raw feature 를 GCN 의
   smoothing 에 친화적인 방향으로 사후 가공하는 optional 단계 추가. 기존 method
   의 synthetic feature 합성과 본질적으로 다른 방식 (raw feature 위에서의 smooth
   transformation) 으로 구현 가능.
2. **Multi-backbone joint training**: condensation 단계에서 GPRGNN / GCN 두 backbone
   의 student 를 동시 학습하여 양쪽 모두에서 합리적 성능을 보장하는 joint
   objective.

### 6.4.3 GCRD 와의 직접 실험 비교

GCRD (TPAMI 2026) 와 본 연구는 같은 동기의 다른 패러다임이며 (Chapter 2 §2.4),
직접 비교는 GCRD 의 source code 미공개 + Squirrel split 차이로 본 논문에서 수행하지
않았다. 향후 GCRD 의 코드 공개 또는 본 연구진의 재구현 후 동일 setting (geom-gcn
split, 4 hetero dataset) 에서 직접 비교 실험을 conference 차원의 후속 작업으로
계획한다.

### 6.4.4 Heterophily Ratio 의 GCond / DosCond 측정

Appendix §G.3 에서 제안한 바와 같이, GraphSlim 의 condensed graph cache 를 직접
load 하여 $h(\mathcal{G}_{\text{syn}})$ 를 측정하면 "synthetic adjacency 가 0
(homogeneous) 쪽으로 수렴" 가설을 직접 검증할 수 있다. 본 측정은 본 method 의
core message ("기존 GC 는 heterophily 정보를 잃는다") 를 직접 정량화하므로, 후속
work 의 강력한 supplementary evidence 가 될 수 있다.

### 6.4.5 이론적 보장의 강화

Proposition 1 / 2 는 design choice 의 정합성을 보이지만, 학습된 condensed graph 의
일반화 성능 자체에 대한 PAC-Bayes 또는 sample complexity bound 는 제시하지 않는다.
후속 연구로 다음 방향을 고려할 수 있다.

- $\mathcal{L}_{\text{het}}$ 의 정확한 보존이 downstream classifier 의 generalization
  error 에 미치는 효과의 이론적 quantification
- Cauchy interlacing 의 성질이 student GNN 의 spectral filter 학습에 미치는 영향의
  이론적 분석

### 6.4.6 더 넓은 Domain 으로의 확장

본 연구는 단일 그래프 노드 분류 (transductive setting) 에 한정되어 있다. 향후 확장:

- **Inductive setting**: condensed graph 위에서 학습한 model 을 새로운 노드 / 그래프
  에 적용
- **Graph classification**: 그래프 단위 분류 task 에서의 heterophily-aware
  condensation
- **Heterogeneous graphs**: 노드 / 에지 type 이 여러 종류인 그래프
- **Temporal / Dynamic graphs**: 시간 변화 그래프의 condensation

### 6.4.7 Strong-Heterophily 영역의 Adaptive 변형

§6.3의 7번째 항목에서 명시한 한계 — roman-empire / amazon-ratings 와 같은 극단
heterophily benchmark 에서의 작동 약화 — 는 본 method 의 두 가정과 정면 충돌
한다. (i) $\mathcal{L}_{\text{spec}}$ 의 power-moment matching 은 원본 spectrum 이
유의미한 정보를 담고 있다고 가정하지만, teacher GNN 자체가 near-random 수준이면
spectrum 정합 자체가 noise 매칭으로 변질된다. (ii) $\mathcal{L}_{\text{het}}$ 는
class 라벨에 의존하는 cross-class fraction 을 매칭하므로, class 수가 매우 많고
intra-class signal 이 약한 그래프에서는 단일 scalar 로 압축한 신호가 본질적
정보를 잃는다. 향후 작업으로는 (a) class-stratified heterophily ratio (per-class
보존), (b) feature 기반 weighting 으로 spectrum noise 를 down-weight 하는 adaptive
$\lambda_{\text{spec}}$ scheduler, (c) spectrum quality 가 임계값 이하일 때
$\mathcal{L}_{\text{dm}}$ 단독으로 fallback 하는 hybrid loop 가 가능하다.

### 6.4.8 Selected Node Interpretability

Stage 1 의 spectral node selection 이 선택한 $V_s \subset V$ 가 실제로 분류 task
에 결정적인 노드인지 사후 검증하는 것이 본 연구의 자연스러운 확장이다. GNNExplainer
(Ying et al., 2019), SubgraphX (Yuan et al., 2021), PGExplainer (Luo et al., 2020)
등의 사후 attribution 기법으로 (i) full graph 위에서 학습한 GNN 이 동일 클래스
정확도를 위해 의존하는 노드 집합과 본 method 의 $V_s$ 의 overlap 측정, (ii)
spectral_importance 가 선택하는 hub node 의 graph-theoretic centrality 정량화,
(iii) spectral_hetero 가 선택하는 boundary node (cross-class neighbor 다수) 의
heterophily attribution 분석 — 의 세 가지 후속 실험이 가능하다. 이는 본 method 의
node selection 이 임의가 아닌 task-relevant 한 선택임을 직접 입증하는 evidence
가 된다.

---

## 6.5 마무리

본 연구는 graph condensation 이라는 활발히 연구되는 분야에서 **heterophily 그래프** 라는
체계적으로 다뤄지지 않은 영역을 본격적으로 탐색하였다. 단순한 design choice
(real subgraph 보존 + heterophily-aware loss) 와 표준 spectral graph theory
도구 (Cauchy interlacing, Newton 항등식) 의 결합으로 광범위한 실험적 우위를 달성
하였으며, 그 결과를 정직하게 분석하고 한계를 공개하였다.

본 연구의 가장 큰 가치는 **"GCN inner-loop 와 homophily 가정 없이도 graph condensation
이 가능하다"** 는 점을 정량적으로 보여 GC literature 의 가정을 재고하게 만든다는
것이다. 본 연구가 heterophily-aware graph condensation 을 비롯한 후속 연구의
empirical / methodological foundation 이 되기를 기대한다.

---

## 6.6 본 학위논문이 제공하는 자료

재현성과 후속 연구의 가속을 위해 다음 자료를 공개한다.

| Resource | Location |
|---|---|
| 본 논문 chapters | `SPECGC/thesis/chapters/` |
| 결과 tables (md + LaTeX) | `SPECGC/thesis/tables/` |
| Figures (pdf + png) | `SPECGC/thesis/figures/` |
| 실험 스크립트 | `SPECGC/scripts/final_test{1,2,3,4}_*.sh` |
| Raw 결과 CSV | `SPECGC/logs/student_test_log/final_test*/results.csv` |
| Teacher checkpoint | `SPECGC/logs/teacher_checkpoints/shared_v2_*` |
| Source code | `SPECGC/run_strategy_with_student.py`, `SPECGC/models/` |
| Reproducibility 가이드 | Appendix D |

총 실험 규모: **3,150 main runs (Final Tests 1 ~ 3) + 900 cross-evaluator runs
(Final Test 4 APPNP + Final Test 5 ASGC) = 4,050 runs**, 모두 SUCCESS status.
본 논문의 모든 수치는 위 CSV
들로부터 `thesis/scripts/build_tables.py` 와 `build_figures.py` 로 재생성 가능하다.
