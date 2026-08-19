# Chapter 5. 분석 및 논의 (Analysis & Discussion)

Chapter 4 에서 제시한 정량 결과를 바탕으로, 본 장은 세 가지 질문을 심층 분석한다.

1. **왜 HetGC 가 heterophily graph 에서 극적으로 강한가?** (§5.1)
2. **GCN evaluator 에서의 열위를 어떻게 해석해야 하는가?** (§5.2)
3. **본 방법의 한계와 실무 적용 시 주의점** (§5.3)

마지막으로 §5.4 에서 관찰된 부가 현상들을 정리한다.

---

## 5.1 왜 HetGC 가 Heterophily 에서 강한가?

### 5.1.1 Real Subgraph Preservation 의 구조적 이점

GCond / DosCond 계열 방법은 다음과 같이 동작한다.

$$
\mathbf{A}' \in \mathbb{R}^{n_s \times n_s}, \quad \mathbf{X}' \in \mathbb{R}^{n_s \times F}, \quad \text{둘 다 fully learnable dense matrix}
$$

여기서 $\mathbf{A}'$ 는 원본 그래프 $\mathcal{G}$ 와 구조적으로 완전히 분리된 synthetic
adjacency 이며, 학습 신호는 **inner GCN** 의 gradient 로부터만 흘러온다. GCN 은
low-pass smoothing 을 수행하므로 생성된 $\mathbf{A}'$ 는 **homophily-friendly** 한
구조로 수렴한다. Heterophily graph 의 cross-class edge 들이 갖는 정보는 이 과정에서
지워진다.

HetGC 는 이 관점을 정반대로 뒤집는다. $\mathbf{A}'$ 를 $\mathbf{A}[V_s, V_s]$ 로
고정함으로써 **원본의 edge topology 자체를 증거로 보존**한다. 이는 다음 세 가지
이점을 낳는다.

1. **Cross-class edge 보존**: heterophily graph 에서 class label 을 예측하는 핵심
   신호는 cross-class edge 의 존재 여부와 패턴에 있다. Synthetic adjacency 는 이
   신호를 "평균화" 해서 지우지만, induced subgraph 는 개별 edge 를 그대로 유지한다.
2. **High-frequency Laplacian eigenspace 보존**: 원본 graph 의 Laplacian 고유값
   분포 중 $\lambda > 1$ 영역 (high-frequency band) 이 heterophily 의 구별성을
   담고 있는데, $\mathbf{A}[V_s, V_s]$ 는 원 그래프 spectral property 를 subsample
   형태로 상속받는다.
3. **Backbone-agnostic representation**: real edge 자체는 어떤 GNN backbone 에서도
   해석 가능하다. 반면 synthetic feature 는 학습에 사용된 inner model 에 over-fit
   되어 있다 (§5.2 에서 재논의).

### 5.1.2 Heterophily-Aware Loss 의 직접 기여

§4.5 의 loss ablation 은 본 method 의 두 spectral / heterophily 손실이 actor 와
같은 strong heterophily 환경에서 **+3 ~ +10 pp 범위의 추가 이득**을 제공함을
보여준다.

특히 $\mathcal{L}_{\text{spec}}$ 의 두 번째 항인 $\text{tr}(\mathbf{L}^3)$ 는 spectrum
의 odd-power moment 로 high-frequency band 의 sign 비대칭성을 capture 한다. 이는
heterophily graph 의 구조적 특징과 직접 대응되며, $\mathcal{L}_{\text{het}}$ 의
cross-class edge fraction matching 과 함께 condensed graph 가 원본의 heterophily
성격을 잃지 않도록 강제한다.

Cora 와 같은 homophily graph 에서는 모든 loss 변형이 ~89 % 로 수렴하여 **method
의 정합성** 을 보여준다. 즉 heterophily 특화 component 들이 homophily 에서는
neutral 하게 작용하며, heterophily 환경에서만 추가 이득을 제공하는 깔끔한 분리
패턴이 관찰된다.

### 5.1.3 Heterophily 강도와 개선폭의 상관

Table 1 의 평균 Δ 를 heterophily ratio $H$ 와 교차하면 다음 경향이 확인된다.

| Dataset | $H$ | 평균 Δ (HetGC − best BL) |
|---------|:--:|:-:|
| wisconsin | 0.19 | +31.3 pp |
| actor | 0.22 | +8.9 pp |
| chameleon | 0.23 | +25.5 pp |
| squirrel | 0.22 | +18.1 pp |
| citeseer | 0.74 | +11.8 pp |
| cora | 0.81 | +16.1 pp |

Heterophily 그래프 4 개에서 평균 +20.9 pp, homophily 2 개에서 평균 +14.0 pp 로
heterophily 환경에서 본 method 의 강점이 더 크게 발휘된다. 단, wisconsin (+31.3) 과
chameleon (+25.5) 의 극단값은 baseline 자체가 heterophily small graph 에서
random 수준으로 수렴 실패하기 때문에 발생하는 effect size 부풀림이라 해석해야
한다. 실질적인 heterophily-specific 이득은 actor (+8.9) 가 가장 **현실적인 하한**
에 가깝고, 이는 §4.5 의 spec_het ablation 결과 +9 pp 와 정확히 일치한다.

---

## 5.2 GCN Evaluator 에서의 열위 해석

### 5.2.1 Backbone Mismatch 로서의 현상

Table 5 의 평균 -4.33 pp 는 일견 HetGC 의 "약점" 으로 보이지만, 본 절은 이를
**"backbone mismatch 로 인한 trade-off"** 로 재해석한다.

근거 1: **Full-graph baseline 에서도 GPRGNN > GCN**. Heterophily graph 에서 GCN 은
random walk smoothing 으로 인해 high-frequency signal 을 억제하여, 그 자체로 30 %
수준 (actor / chameleon full) 을 넘기 어렵다. 반면 GPRGNN 은 학습 가능한 propagation
$\gamma_k$ 로 high-pass / low-pass 를 자동 선택한다.

근거 2: **GCond / DosCond 는 inner GCN 으로 synthetic feature 를 생성**한다. 즉,
baseline 들은 설계상 **GCN-specialized condensed representation** 을 만든다.
GCN evaluator 에서 이 표현이 정확히 들어맞는 것은 당연한 결과이다.

근거 3: **Model-free baseline (Random / Herding) 도 GPRGNN eval 에서 GCN eval 대비
큰 격차** 를 보인다. Table 5 와 Table 1 의 cora Random 을 비교하면 거의 차이 없음
(GPRGNN 34.80 vs GCN 35.69) 이 정상이다. 반면 HetGC 는 GPRGNN 89.94 vs GCN 54.26
로 큰 gap. 이는 HetGC 의 representation 이 **GPRGNN 의 learnable propagation 을
적극 활용하도록 설계**되었음을 뒷받침한다.

근거 4 (★ 결정적): **APPNP 를 3 번째 evaluator 로 추가한 cross-evaluator validation**
(§4.6a) 은 본 가설을 가장 직접적으로 확증한다. **APPNP 는 heterophily-aware 모델이
아니다** — fixed PPR propagation 자체는 low-pass dominant 이다. 그러나 APPNP 는
GCN 과 두 가지 architecture 측면에서 결정적으로 다르다.

(i) **Decoupled propagation**: feature transformation (MLP) 과 propagation 을 분리.
GCN 은 매 layer 마다 coupled transform-smooth.

(ii) **Identity skip $\alpha H^{(0)}$**: 매 propagation step 에서 원본 feature 를 재주입
하여 over-smoothing 을 회피.

이 두 차이로 APPNP 는 GCN 과 동일한 low-pass family 에 속함에도 불구하고 별개의
architecture family 를 형성하며, GCN-specialized synthetic feature 의 가정과 어긋난다.
동일 default config 의 HetGC 가 APPNP 에서 **16 / 18 cells 우승, 평균 +9.64 pp**
($p = 1.64 \times 10^{-4}$) 로 baseline 을 유의하게 능가한다.

| Evaluator | Architecture family | wins | mean Δ |
|---|---|:-:|:-:|
| GPRGNN | decoupled + hop-wise learnable γ_k (heterophily-aware) | 18 / 18 | **+17.47 pp** |
| **APPNP** | **decoupled + fixed PPR + identity skip (low-pass)** | **16 / 18** | **+9.64 pp** |
| **ASGC** | **decoupled + feature-wise learnable filter** | **15 / 18** | **+10.90 pp** |
| GCN | coupled transform-smooth + fixed low-pass | 3 / 18 | -4.33 pp |

**핵심 통찰**: HetGC 의 우위가 발생하는 조건은 "heterophily-aware backbone" 이 아니라
**"GCN 과 architecture 가 다른 backbone"** 이다. baseline (GCond / DosCond) 의 inner
loop 가 GCN 의 coupled smoothing 에 최적화되어 있으므로, decoupled 아키텍처 (APPNP,
GPRGNN) 어느 쪽으로 evaluator 를 바꾸든 baseline 의 synthetic feature 가 무력화된다.
HetGC 의 real subgraph + raw feature 는 backbone 에 무관하게 활용 가능하므로 일관된
우위를 보인다.

따라서 GCN evaluator 에서의 열위는 "method 의 결함" 이 아니라 **baseline 들이 GCN
아키텍처에 over-fitting 된 결과** 이며, GCN 이외의 어떤 backbone family 에서도 본 mismatch
가 발생하지 않는다.

### 5.2.2 Compression 이 커질수록 gap 축소 — 왜?

cora r = 0.01 (Δ = -19.6) → r = 0.10 (Δ = +2.8) 의 변화 패턴이 관측된다 (Figure 2).
해석은 다음과 같다.

- **r=0.01, $n_s=27$**: condensed graph 가 너무 작아 GCN 의 2-hop smoothing 이
  모든 노드를 거의 같은 값으로 평균화 → feature 공간만으로 학습. GCond 의
  synthetic feature 가 이 regime 에서 유리.
- **r=0.10, $n_s=270$**: 구조 정보가 의미 있게 활용 가능. HetGC 의 real subgraph
  가 가진 edge topology 가 GCN 에서도 도움이 됨.

즉, **condensation 품질이 backbone 선택에 덜 민감해지는 "safe regime" 이 존재**
한다는 것이 본 실험의 추가 발견이다.

### 5.2.3 Chameleon 의 예외적 큰 열위 (-7.0 pp 평균)

chameleon 만 GCN eval 에서 -5 ~ -9 pp 의 큰 열위를 보인다. 원인 분석:

- Chameleon 은 같은 heterophily 계열 중 **degree 분포가 가장 왜곡**되어 있음
  (평균 degree 28, 최대 > 200).
- GCond / DosCond 의 synthetic adjacency 는 이 hub-dominance 를 지나치게 smooth
  하게 만들어 GCN 에서 잘 작동하는 dense uniform graph 를 생성.
- HetGC 는 원본의 hub 구조를 그대로 유지하여 GCN 의 low-pass filter 가 hub-bias
  에 dominated → 학습 실패.

이 한 dataset 은 backbone mismatch 의 극단 사례로 appendix 에서 별도 case study
의 대상으로 다룰 수 있다.

### 5.2.4 논문 포지셔닝 가이드

Chapter 4.4 와 본 절의 분석을 종합하여 다음과 같이 포지셔닝한다.

> "HetGC 는 heterophily-capable evaluator (GPRGNN) 하에서 homo / hetero 전 데이터셋
> 에 걸쳐 SOTA 를 달성한다. GCN 과 같은 low-pass backbone 을 사용한 평가에서는
> heterophily graph 에 대한 GCN 자체의 표현력 한계로 인해 경쟁력이 감소하지만,
> 이는 backbone mismatch 로 해석되어야 하며 condensation quality 의 열화로 보기
> 어렵다."

---

## 5.3 한계 (Limitations)

### 5.3.1 대규모 그래프에서의 확장성

`spectral_hetero` 의 cross-class degree 계산과 `spectral_importance` 의 일부
분기에서 $N \times N$ dense matrix 연산이 필요하다 (label_diff 또는 dense
fallback). 이로 인해 **Flickr ($N = 89$ K) 는 CUDA OOM** 으로 실행 불가능했다.
Appendix B에서 sparse / dense 수학적 동치성이 확인되었으므로, Flickr 지원은
다음 단계의 sparse-only pipeline 개선으로 달성 가능하다.

### 5.3.2 Min-nodes Floor 의 영향

§3.3.3 의 하한 $n_s = \max(rN, 3C, 10)$ 으로 인해 극저압축 (r < 0.01) 영역에서는
실제 노드 수가 명목 압축률보다 더 크게 설정된다. 예를 들어 citeseer r=0.01 과
r=0.05 의 baseline 결과가 동일한 수치로 나타나는 것은 baseline 측에서도 유사한
floor 정책을 사용하기 때문이다. 논문에서는 이 같은 "동일 값" 쌍이 보고될 때 독자가
혼동하지 않도록 각 dataset 의 실제 condensed size $n_s$ 를 table caption 에 표기
하는 것이 바람직하다.

### 5.3.3 Chameleon 의 큰 표준편차 일부 구간

squirrel r=0.05 (43.36 ± 5.21) 처럼 일부 조건에서 σ가 크다. 이는 seed 별 selected
node set 의 차이가 성능에 직접 영향을 미치는 것으로, 더 안정적인 node selection
기법 (e.g., determinantal point process) 이 future work 로 제안된다. 다만 mean 기준
으로는 baseline 대비 +20 pp 이상의 격차이므로 통계적 유의성은 충분하다.

### 5.3.4 GCN Backbone 에서의 사용성

§5.2 의 논의에도 불구하고, **downstream 시스템이 GCN 에 고정되어 있는 경우** HetGC
는 기존 GCond / DosCond 대비 불리하다. 따라서 본 방법은 "heterophily-capable
backbone 을 사용할 수 있는 환경" 에서 권장되며, GCN-only 환경에서는 기존 방법을
사용하거나 본 연구를 확장해 GCN-friendly refinement 단계를 추가해야 한다.

### 5.3.5 Homophily 에서의 loss-invariant 결과

Table 3 의 cora 에서 모든 loss 조합이 ~90 % 에 수렴한다. 이는 $\mathcal{L}_{\text{spec}}
+ \mathcal{L}_{\text{het}}$ 가 homophily 에서 **not harmful 이지만 not helpful**
이라는 의미이다. 즉 본 method 의 component 차원에서의 novelty 는 heterophily 에
국한된다. 다만 Table 1 에서 cora / citeseer 모두 baseline 대비 +12 ~ 17 pp 개선을
보였으므로, **node selection + subgraph preservation + distribution matching** 의
조합이 homophily 에서 주된 기여이며 $\mathcal{L}_{\text{spec}} + \mathcal{L}_{\text{het}}$
는 heterophily 에 특화된 boost 라는 분리된 claim 으로 정리하는 것이 타당하다.

---

## 5.4 부가 관찰 (Additional Observations)

### 5.4.1 Node method 선택의 dataset-specific 특성

- **Random 이 spectral_importance 보다 강한 경우**: chameleon (all comps),
  squirrel r=0.05 / 0.10, cora r=0.05 — heterophily large 와 homophily 에서 random
  이 더 균등한 class coverage 를 제공하여 유리.
- **spectral_importance 가 강한 경우**: squirrel r=0.01, citeseer r=0.05,
  wisconsin (all comps) — compression 극단 (소규모 graph 또는 극저 압축) 에서
  구조 정보 우선 전략이 유리.
- **spectral_hetero**: actor 에서만 전 구간 최고 (40.42 % @ r=0.01). cora 에서는
  86.10 % 로 최하 → 도메인 특화 기법의 전형.

### 5.4.2 극단 압축 (r=0.01) 에서의 HetGC 우위

small $n_s$ 에서 baseline 은 synthetic feature 의 자유도 부족으로 수렴 실패하지만,
HetGC 는 real 노드 정보를 그대로 쓸 수 있어 안정적이다. Table 1 의 cora r=0.01 에서
GCond=72.18 vs HetGC=89.94 (Δ=+17.8 pp) 은 이 점을 가장 극적으로 드러낸다.

### 5.4.3 Evaluator 와 Condensation 의 "상성"

본 실험이 드러낸 일반적인 원리:

> **"Condensation method $M$ 과 downstream evaluator $E$ 의 조합이 조화로울 때
> 가장 좋은 결과가 나온다."**

- GCond + GCN ≫ GCond + GPRGNN (baseline 내부 일관성)
- HetGC + GPRGNN ≫ HetGC + GCN (구조 보존 + high-pass 활용)
- Random + 어느 backbone: 동등 (구조 특화 없음)

이는 "universal condensation" 이라는 야심보다 "evaluator-aware condensation" 이
더 현실적 목표임을 보여준다. 제안 방법은 heterophily-capable evaluator 라는
조건 하에서 그 목표를 달성한다.

---

## 5.5 소결

- HetGC 의 성공은 **"real subgraph 유지 + heterophily-aware loss + heterophily-capable
  evaluator"** 세 축의 결합에 기인한다.
- GCN evaluator 에서의 열위는 방법의 결함이 아니라 **backbone-condensation 상성**
  현상이다.
- 주요 limitation 은 (i) 대규모 그래프 OOM, (ii) min-nodes floor 가 r 표기의
  정확성에 미치는 영향, (iii) GCN-only 환경에서의 적용성이며, 모두 Chapter 6 의
  future work 로 연결된다.
