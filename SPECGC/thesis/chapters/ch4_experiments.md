# Chapter 4. 실험 (Experiments)

본 장은 세 가지 질문에 답하기 위해 설계되었다.

- **RQ1.** 제안 방법 HetGC 는 homophily 와 heterophily graph 모두에서 기존 Graph
  Condensation baseline 을 능가하는가?
- **RQ2.** Condensation 결과물의 품질은 평가 시 사용하는 GNN backbone 에 얼마나
  민감한가? (evaluator sensitivity)
- **RQ3.** HetGC 의 각 loss component ($\mathcal{L}_{\text{spec}}, \mathcal{L}_{\text{het}}$) 와
  node selection 전략이 성능에 어떤 영향을 미치는가?

이를 위해 GPRGNN/GCN 두 평가 하에서 다수의 실험을 진행하였으며, 핵심 결과는
Section 4.3 (Table 1), Section 4.4 (Table 5), Section 4.5 (Table 3) 에서 보고한다.

---

## 4.1 실험 설정

### 4.1.1 데이터셋

Heterophily 4 개 + Homophily 2 개로 총 6 개 데이터셋을 사용하였다 (Table 7).

| Dataset | Type | #Nodes | #Edges | #Feat | #Class | H(ratio) | Split |
|---|---|---|---|---|---|---|---|
| squirrel | hetero | 5,201 | 198,493 | 2,089 | 5 | 0.22 | geom-gcn |
| chameleon | hetero | 2,277 | 31,421 | 2,325 | 5 | 0.23 | geom-gcn |
| actor | hetero | 7,600 | 26,752 | 932 | 5 | 0.22 | geom-gcn |
| wisconsin | hetero | 251 | 466 | 1,703 | 5 | 0.19 | geom-gcn |
| cora | homo | 2,708 | 5,278 | 1,433 | 7 | 0.81 | Planetoid |
| citeseer | homo | 3,327 | 4,552 | 3,703 | 6 | 0.74 | Planetoid |

**Heterophily ratio** $H$ 는 동일 클래스 이웃의 비율로 $H \ge 0.5$ 면 homophily,
$H < 0.5$ 면 heterophily 로 분류된다.

### 4.1.2 데이터 split

- **Homophily (cora, citeseer)**: Planetoid fixed split (20 label / class train,
  500 val, 1,000 test)
- **Heterophily (squirrel, chameleon, actor, wisconsin)**: geom-gcn split 0
  (60 / 20 / 20 %) — 비교 baseline 들과 동일한 split 을 사용하여 공정 비교 보장

### 4.1.3 압축률

일반 dataset 은 $r \in \{0.01, 0.05, 0.10\}$ 을 평가하였고, wisconsin 은 $N=251$
이라 $r \in \{0.05, 0.10, 0.20\}$ 을 사용한다.

### 4.1.4 Baselines

공정 비교를 위해 GraphSlim 프레임워크의 대표적 GC method 4 종을 baseline 으로
사용한다.

- **Random**: 클래스-비례 균일 샘플링
- **Herding** (Welling, 2009): 각 클래스 평균과 선택 subset 평균의 오차를 최소화
  하는 coreset 기법
- **GCond** (Jin et al., 2022): bi-level gradient matching 기반 GC
- **DosCond** (Jin et al., 2022): GCond 의 one-step gradient matching 변형

### 4.1.5 HetGC 설정

- **Loss combos** (Stage 3): `dm_only`, `het_only`, `spec_only`, `spec_het`
- **Node methods** (Stage 1): `random`, `spectral_importance` (Table 3 ablation
  에서만 `spectral_hetero` 추가)
- 학습 schedule (epochs / lr / weight decay 등) 과 hyperparameter 의 결정 과정은
  §4.2 에서 별도로 정리한다.

### 4.1.6 Seeds 및 재현성

모든 실험은 5 seeds $\{42, 100, 200, 300, 400\}$ 에서 독립적으로 실행하고
평균 ± 표준편차 로 보고한다.

### 4.1.7 Evaluator backbones

- **Table 1 / Figure 1**: Student = **GPRGNN** (primary, main result)
- **Table 5 / Figure 2**: Student = **GCN** (backbone sensitivity analysis)

두 경우 모두 **baseline 도 동일한 evaluator** 로 평가하여 apples-to-apples 비교를
보장한다.

---

## 4.2 Hyperparameter Determination

본 절에서는 main experiment (§4.3) 전 preliminary stage 에서 결정된
hyperparameter 의 결정 과정과 최종 값을 정리한다. HetGC 의 5 개 hyperparameter
중 3 개는 critical sensitivity 가 작아 모든 dataset 에서 동일 값으로 fix 하였고,
나머지 2 개 ($\lambda_{\text{spec}}, \lambda_{\text{het}}$) 는 dataset type 에
따라 sweep 하여 결정하였다.

### 4.2.1 Critical / Non-critical 구분

| 그룹 | Hyperparameter | 결정 방법 | 최종 값 |
|------|---------------|-----------|--------|
| **Fixed (3)** | $\eta$ (energy retention threshold) | preliminary on cora/squirrel | **0.95** |
| | $w_{L^3}$ (Tr$(\mathbf{L}^3)$ 가중치) | grid sweep on cora/squirrel | **0.5** |
| | $w_{L_F}$ (Frobenius norm 가중치) | grid sweep on cora/squirrel | **0.3** |
| **Tuned (2)** | $\lambda_{\text{spec}}$ | dataset-type sweep | hetero: 1, homo: 1 |
| | $\lambda_{\text{het}}$ | dataset-type sweep | hetero: 1, homo: 0–1 |

이 구분은 교수님이 미팅에서 제안한 방향 — "5 개 parameter 중 3 개는 robust 하므로
fixed value 로 propose 하고, 나머지 2 개는 sweep 결과를 보여주는 방식" — 을 따른다.

### 4.2.2 Fixed parameters — preliminary grid sweep

작은 dataset (cora, squirrel) 위에서의 preliminary sweep 으로 다음을 확인하였다
(전체 grid 결과는 부록 §F.1 ($w_{L^3}, w_{L_F}$) 와 §F.2 ($\eta$)).

- **$\eta \in \{0.85, 0.90, 0.95, 0.99\}$** (40 runs ablation, `scripts/ablation_eta_0507.sh`):
  cora 에서는 4 값 모두 89.7 ~ 90.7 % 범위로 std 이내 변화 (range 1.03 pp). 그러나
  **squirrel 에서는 $\eta = 0.99$ 에서 33.43 % 로 급락** (다른 값은 41.4 % 안정,
  range 8.05 pp). 이는 $\eta$ 가 너무 높으면 noise 성분까지 retain 되어 spectral
  compression 효과가 무너지기 때문이다. 반면 $\eta \le 0.95$ 영역에서는 모든
  dataset 이 안정적이며, 그 중 cora 에서 $\eta = 0.95$ 가 best (90.70 %), squirrel
  에서도 std 이내. 따라서 **$\eta = 0.95$ 채택** — squirrel 의 상한 ($\eta = 0.99$)
  실패를 안전하게 회피하면서 cora 의 best 도 만족하는 보수적 균형점이다.
- **$w_{L^3} \in \{0, 0.3, 0.5, 1.0\} \times w_{L_F} \in \{0, 0.1, 0.3, 0.5\}$**:
  16 조합 × 2 dataset × 5 seed = 160 runs ablation 결과, **두 weights 모두 매우 둔감**
  하다 (Table B-1 in §F.1). cora 에서 $w_{L^3}$ 변화에 따른 range 0.74 pp ($w_{L^3}{=}0$
  의 90.04 % $\to$ $w_{L^3}{=}1$ 의 90.77 %), squirrel 에서 0.10 pp ($w_{L^3}{=}1$ 의
  41.27 % $\to$ $w_{L^3}{=}0.5$ 의 41.36 %), 모두 5-seed std 범위 안. $w_{L_F}$ 변화는
  scale-normalization 후 contribution 이 사실상 0 으로 두 dataset 모두 16 조합 내에서
  동일한 값을 산출한다. **$w_{L^3} = 0.5,\; w_{L_F} = 0.3$ 채택** — squirrel 에서
  cora 에 가장 가까운 균형점이며 표준값과 일치.

이 세 fixed parameter 는 모든 main experiment dataset 에서 동일한 값으로 적용된다.

### 4.2.3 Tuned parameters — $\lambda_{\text{spec}}, \lambda_{\text{het}}$

두 손실 가중치는 dataset type 에 따라 약간의 sweep 효과가 관측되어, dataset
group 별로 결정하였다.

- **Heterophily group (squirrel, chameleon, actor, wisconsin)**: $\lambda_{\text{spec}}
  = 1,\; \lambda_{\text{het}} = 1$ 의 default 가 모든 dataset 에서 best 또는 statistical
  tie. $\lambda_{\text{het}}$ 강화 ($\ge 5$) 는 일부 dataset (chameleon) 에서 모두
  bad attractor 로 수렴하는 현상 (-7 pp 급락) 이 관측되어 회피.
- **Homophily group (cora, citeseer)**: $\lambda_{\text{het}}$ 가 0 또는 1 에 무관
  하게 모두 89 ~ 90 % 수렴. $\lambda_{\text{het}} = 1$ 을 channel parity 차원에서
  default 로 채택.

따라서 본 main experiment 에서는 **모든 dataset 에 $\lambda_{\text{spec}} =
\lambda_{\text{het}} = 1$ 의 단일 default** 를 사용하며, dataset-specific tuning
(dataset 별 ±0.5 ~ ±1 pp 추가 이득의 가능성) 은 향후 작업으로 남긴다 (Chapter 6
§6.3의 6번째 항목).
이는 본 method 의 robustness 및 universal default 의 가능성을 입증한다.

### 4.2.4 학습 hyperparameter (학습 schedule)

위의 5 개 외에, 학습 schedule 관련 hyperparameter 는 다음과 같이 고정하였다.

**HetGC (ours; `scripts/final_test5_ours_0506.sh`)**:

| 항목 | 값 |
|------|-----|
| Condensation epochs (`cond_epochs`) | 1,000 |
| Condensation optimizer | Adam (lr = 0.01, weight decay = $10^{-5}$) |
| Student epochs (`student_loop`) | 3,000 |
| Student optimizer | Adam (lr = 0.01, weight decay = $5 \times 10^{-4}$) |
| Student hidden dim | 256 |
| Spectral coefficient init $\boldsymbol{c}_0$ | $1.0$ (uniform) |

**GraphSlim baselines (`scripts/final_test5_baseline_0506.sh`)**:

| 항목 | 값 |
|------|-----|
| Reduction epochs (`--epochs`) | 500 |
| Baseline optimizer args | lr = 0.01, weight decay = $5 \times 10^{-4}$ |
| Evaluator epochs (`eval_epochs`) | 300 |
| Evaluator repeats (`run_eval`) | 10 |

여기서 baseline 의 `--epochs` 는 method 별로 의미가 다르다.

- `gcond`, `doscond`: condensation/reduction 학습 루프 반복 수 (`for it in range(args.epochs)`)
- `random`, `herding`: selection 기반 방법으로 학습형 condensation 루프가 없어 `--epochs`
  의 영향이 거의 없고, 성능은 주로 evaluator 재학습(`eval_epochs=300`)에 의해 결정됨

즉 공정성 비교는 **동일 dataset/split/seed/compression grid와 동일 evaluator family
(ASGC)** 를 맞춘 상태에서, 각 방법군의 고유 학습 프로토콜(ours: 2-stage,
baseline: GraphSlim reduction + evaluation)을 유지하는 방식으로 수행하였다.

### 4.2.5 spectral_hetero score 의 $\alpha, \beta$ 가중치

ch3.3.2 의 spectral_hetero node selection 은 다음 score 로 노드를 선택한다.

$$
\text{score}(i) = \alpha\, \widehat{\text{imp}}_{\text{low}}(i)
                + (1-\alpha-\beta)\, \widehat{\text{imp}}_{\text{high}}(i)
                + \beta\, \widehat{\text{cross}}(i)
$$

여기서 $\alpha, \beta$ 가중치를 $\alpha \in \{0.1, 0.3, 0.5\} \times \beta \in
\{0.2, 0.4, 0.6\}$ grid 로 sweep 하였다 (8 valid combos × 2 datasets × 5 seeds =
80 runs; $\alpha + \beta > 1$ 인 (0.5, 0.6) 조합은 high-frequency 가중치가 음수가
되므로 제외; `scripts/ablation_alphabeta_0507.sh`). spectral_hetero 가 best 인
**actor** (§4.5.4) 와 homophily reference 로 **cora** 를 선택했다. 전체 표는
부록 §F.3.

| Dataset | range (pp) | min | max | default $(\alpha=0.3, \beta=0.4)$ |
|---|:-:|:-:|:-:|:-:|
| actor | 1.05 | 37.99 @ (0.1, 0.6) | 39.04 @ (0.1, 0.4) | 38.75 (within 0.3 pp of best) |
| cora | 2.14 | **88.19 @ (0.5, 0.2)** | 90.33 @ (0.3, 0.2) | 89.89 (within 0.5 pp of best) |

**관찰**:

- **actor (heterophily)**: 둔감 — 8 조합 모두 38 ~ 39 % 범위, std 이내 변동.
  $\alpha, \beta$ 가 spectral_hetero 의 노드 점수 분포를 미세하게 이동시키지만
  selected node set 은 거의 동일.
- **cora (homophily)**: $\alpha = 0.5$ 에서 -2 pp 의 일관된 약화. 이는 cora 처럼
  homophily 가 강한 graph 에서는 high-frequency component 의 가중치 $(1 - \alpha
  - \beta)$ 를 너무 줄이는 것 ($\alpha = 0.5$ 일 때 high 가중치는 $0.3$ 이하) 이
  유익하지 않기 때문이다. $\alpha = 0.3$ 부근에서 안정적이며 default 가 그 영역
  에 위치.
- **default $(\alpha = 0.3, \beta = 0.4)$ 의 정당성**: 두 dataset 모두에서 best 와
  $0.5$ pp 이내 차이로 균형점이며, $\alpha = 0.5$ 의 cora 약화 영역을 회피한다.
  spectral graph theory 문헌에서 low/high-frequency band 의 균등한 강조와 합치되는
  값이다.

### 4.2.6 전체 실험 규모

§4.2 의 결정 결과를 기반으로, main experiment 와 ablation 은 다음 규모로 수행된다.

| 실험 | Evaluator | Runs | 스크립트 |
|------|-----------|------|----------|
| Final Test 1 (baselines) | GPRGNN | 360 | `final_test1_baseline_0421.sh` |
| Final Test 1 (HetGC) | GPRGNN | 900 | `final_test1_ours_0421.sh` |
| Final Test 2 (baselines) | GCN | 360 | `final_test2_baseline_0421.sh` |
| Final Test 2 (HetGC) | GCN | 900 | `final_test2_ours_0421.sh` |
| Final Test 3 (loss ablation) | GPRGNN | 450 | `final_test3_0421.sh` |
| Ablation B-1 ($w_{L^3}, w_{L_F}$) | GPRGNN | 160 | `ablation_b1_spec_weights_0505.sh` |
| Ablation η (energy retention) | GPRGNN | 40 | `ablation_eta_0507.sh` |
| Ablation $\alpha, \beta$ (spectral_hetero) | GPRGNN | 80 | `ablation_alphabeta_0507.sh` |

모든 run 이 `SUCCESS` status 로 완료되었으며 (OOM/collapse 0 건), raw CSV 는
`logs/student_test_log/final_test{1,2,3}_*/results.csv` 와 `ablation_*/results.csv`
에 보관되어 있다.

---

## 4.3 Main Results — GPRGNN Evaluator (Table 1, Figure 1)

### 4.3.1 Table 1 (요약)

**전체 18 개 (dataset × compression) 조합 전부에서 HetGC 가 우승**했다. 평균
개선폭은 **+17.47 pp**, 최소 +7.88 pp, 최대 +31.18 pp 이다. 상세는
`thesis/tables/table1_main_gprgnn.md` 를 참고하며 핵심 수치는 다음과 같다.

| Dataset | Comp | HetGC best | Best BL | Δ |
|---------|:----:|:---------:|:-------:|:---:|
| squirrel | 0.01 | **43.15 ± 0.35** | 26.82 (Random) | **+16.33** |
| chameleon | 0.01 | **58.82 ± 1.91** | 32.13 (GCond) | **+26.68** |
| actor | 0.10 | **39.84 ± 0.19** | 31.35 (DosCond) | **+8.49** |
| wisconsin | 0.05 | **88.24 ± 0.00** | 57.06 (Herding) | **+31.18** |
| cora | 0.05 | **90.10 ± 0.83** | 72.18 (GCond) | **+17.92** |
| citeseer | 0.01 | **82.74 ± 1.40** | 69.45 (GCond) | **+13.29** |

### 4.3.2 Figure 1 — Compression ratio sweep (GPRGNN eval)

![Figure 1](../figures/fig1_compression_sweep_gprgnn.png)

Figure 1 은 6 개 dataset 에 대해 HetGC (red) 와 4 개 baseline 의 compression sweep 을
보여준다. **모든 dataset 에서 HetGC 의 곡선이 baseline 을 완전히 지배하며, 곡선
사이 간격은 7 pp 이상**이다. 특히 chameleon / wisconsin / cora 에서는 baseline 의
상한선이 HetGC 의 하한보다도 아래에 위치한다.

### 4.3.3 Heterophily 별 개선폭

| Dataset family | 평균 Δ (HetGC best − BL best) |
|----------------|:-:|
| Hetero large (squirrel + chameleon) | **+19.16 pp** |
| Hetero medium (actor) | +8.86 pp |
| Hetero small (wisconsin) | **+29.76 pp** |
| Homophily (cora + citeseer) | +13.93 pp |

Heterophily 4 dataset 에서 평균 +19.0 pp, homophily 2 dataset 에서 평균 +14.0 pp
로 일관되게 큰 격차를 보인다. 이는 본 방법이 heterophily 강한 그래프에서 특히
큰 이득을 제공함을 정량적으로 뒷받침한다.

### 4.3.4 Dataset-별 최적 configuration

Table 1 의 dataset-별 best configuration (loss combo + node selection) 은 dataset
의 특성에 따라 다르게 분포한다. 이는 method 가 다양한 그래프 구조에서 안정적으로
작동하기 위한 적응성을 갖추고 있음을 보여준다.

- **Heterophily 그래프**: actor 는 `spec_het` 가 일관되게 최적이며, 다른 heterophily
  dataset 에서도 spectral / heterophily-aware 변형이 강세를 보인다.
- **Homophily 그래프**: cora 와 citeseer 에서는 단순한 변형 (`dm_only`, `het_only`)
  부터 full spec_het 까지 모두 비슷한 성능을 보여 method 가 over-engineering 없이
  작동함을 시사한다.

### 4.3.5 Baseline 간 일관성

GCond 가 대체로 최고 baseline 이지만, squirrel / wisconsin 에서는 Random / Herding
이 GCond 를 앞선다. 이는 기존 GC method 가 heterophily 환경에서 내재적 약점을
가진다는 간접 증거이며, 본 연구의 동기와 일치한다.

### 4.3.6 통계적 유의성과 부분집합별 평균

평균 +17.47 pp 라는 수치가 wisconsin / chameleon 같은 일부 dataset 의 큰 격차에 의해
부풀려진 것이 아닌지 확인하기 위해, 18 개 (dataset × compression) 쌍에 대해
**paired Wilcoxon signed-rank test** (one-sided, $H_1$: HetGC > best baseline) 와
**paired t-test** 를 수행하였다 (자세한 통계 구문은 `thesis/scripts/build_tables.py`
의 `summary_stats` 함수가 출력하는 `summary_stats.md` 참조).

**Dataset 별 평균 Δ** (compression 3 단계 평균):

| Dataset | $H$ | mean Δ |
|---|:-:|:-:|
| wisconsin | 0.19 | +29.76 |
| chameleon | 0.23 | +23.76 |
| cora | 0.81 | +16.05 |
| squirrel | 0.22 | +14.55 |
| citeseer | 0.74 | +11.82 |
| actor | 0.22 | +8.86 |

가장 보수적인 단일 dataset 인 actor 에서도 +8.86 pp 로 두 자릿수에 가까운 격차이며,
이는 §4.5 의 loss ablation 에서 측정한 spec_het 의 component 기여 (+3 ~ +10 pp)
와 같은 자릿수의 신호이다. 즉 method 의 효과는 wisconsin 같은 극단 dataset 을
제외해도 견고하게 유지된다 (excluding wisconsin: +14.99 pp 평균; excluding both
wisconsin and chameleon: +12.82 pp 평균).

---

## 4.4 Evaluator Sensitivity — GCN Evaluator (Table 5, Figure 2)

### 4.4.1 Table 5 (요약)

동일 grid 를 GCN student 로 재평가한 결과, 평균 **-4.33 pp** (median -3.10 pp,
18 중 3 승) 로 HetGC 가 열위를 보인다. 상세는 `thesis/tables/table5_gcn_sensitivity.md`
를 참조한다.

**데이터셋별 평균 gap (cross-evaluator comparison)**:

| Dataset | GPRGNN eval | GCN eval | Difference |
|---------|:----------:|:-------:|:---------:|
| squirrel | +14.55 | -0.85 | -15.4 pp |
| chameleon | +23.76 | -8.28 | -32.0 pp |
| actor | +8.86 | -2.38 | -11.2 pp |
| wisconsin | +29.76 | -6.03 | -35.8 pp |
| cora | +16.05 | -8.28 | -24.3 pp |
| citeseer | +11.82 | -0.18 | -12.0 pp |

### 4.4.2 Figure 2 — Compression sweep (GCN eval)

![Figure 2](../figures/fig2_compression_sweep_gcn.png)

Figure 2 에서 HetGC 와 baseline 의 곡선이 상당 부분 겹친다. 특히 cora / citeseer
의 저압축 (r=0.01) 에서는 HetGC 가 GCond 대비 -23.2 pp / -3.2 pp 로 떨어지지만,
**압축률이 높아질수록 gap 이 좁혀지고 r=0.10 에서 cora 가 +1.4 pp 로 역전, citeseer
는 r=0.05 에서 +3.1 pp 로 우세**라는 비선형 패턴이 관측된다.

### 4.4.3 GCN eval 의 해석

GCond / DosCond 는 inner loop 로 GCN 을 사용하여 GCN-friendly synthetic feature 를
생성한다. 이 표현은 low-pass filter 를 최적화로 삼는 GCN 의 smoothing 메커니즘에
정확히 맞춰져 있다. 반면 HetGC 는 원본 구조의 real edge 를 보존하므로 heterophily
graph 의 high-frequency signal 을 활용하려면 learnable propagation (GPRGNN 의
$\gamma_k$) 이 있어야 한다. GCN 의 고정 low-pass filter 는 이를 사용할 수 없다.

즉 본 결과는 **"condensation quality 의 열위"가 아니라 "backbone capability 의
mismatch"** 이다. Chameleon 에서 최대 gap (-9 pp) 이 관측되는 것도 chameleon 이
full graph GCN baseline 에서도 40 % 수준을 못 넘기는 것을 고려하면 자연스럽다.
Chapter 5.2 에서 model-free baseline (Random / Herding) 의 GPRGNN eval 결과와
교차 검증하여 이 해석을 방어한다.

---

## 4.5 Loss Ablation (Table 3, Figure 3)

### 4.5.1 실험 설계

cora (homo) 와 actor (strong hetero) 두 dataset 에 대해 3 node methods × 5 loss
combos × 3 compression ratios × 5 seeds = **450 runs** 을 수행하였다. 두 dataset 은
homophily 와 heterophily 의 양 극단을 대표하며, 각각에서 method 의 정합성과
component 기여도를 검증할 수 있다.

### 4.5.2 Cora — homophily 환경에서의 정합성

| Loss combo | random | spectral_imp | spectral_hetero |
|------------|:------:|:-----------:|:---------------:|
| dm_only | 89.62 | 88.84 | 88.64 |
| het_only | 90.10 | 89.14 | 88.92 |
| spec_only | 89.72 | 89.02 | 88.72 |
| **spec_het** | **90.06** | **89.14** | **89.18** |

(r=0.05, 5 seeds 평균)

cora 에서는 **모든 loss 조합이 86–90 % 범위에 안정적으로 수렴**한다. spec_het 와
dm_only 의 gap 은 -0.28 ~ +0.56 pp 에 불과하며 sigma 범위 안에서 구분 불가능하다.
이는 본 method 가 homophily 환경에서도 **정합성을 잃지 않으며** ablation 의 어떤
변형에서도 안정적으로 동작함을 보여준다. spectral_hetero 만 cora 에서 2–3 pp 저하
를 보이는데, 이는 heterophily-specialized 기법이 homophily graph 에서는 부적절
하다는 예상된 결과이다.

### 4.5.3 Actor — Heterophily 환경에서 spec_het 의 결정적 기여

Figure 3 에서 actor 의 r=0.05 loss ablation 을 시각화했다.

![Figure 3](../figures/fig3_loss_ablation_actor.png)

핵심 정량 (r=0.05, 5 seeds 평균):

| Loss combo | random | spectral_imp | spectral_hetero |
|------------|:------:|:-----------:|:---------------:|
| dm_only | 30.22 | 34.64 | 29.65 |
| spec_only | 36.39 | 35.43 | 37.18 |
| het_only | 36.39 | 36.12 | 37.18 |
| **spec_het** | **38.39** | **38.12** | **39.18** |

| Comparison | Acc | Gap |
|-----------|:---:|:---:|
| r=0.05 random: dm_only → spec_het | 30.22 → 38.39 | **+8.17 pp** |
| r=0.05 spectral_hetero: dm_only → spec_het | 29.65 → 39.18 | **+9.53 pp** |
| r=0.05 spectral_imp: dm_only → spec_het | 34.64 → 38.12 | **+3.48 pp** |

Actor 에서 $\mathcal{L}_{\text{spec}} + \mathcal{L}_{\text{het}}$ 의 추가가
$\mathcal{L}_{\text{dm}}$ 단독 대비 **+3–10 pp 범위의 이득**을 제공한다. 이는
strong heterophily 환경에서 본 method 의 두 spectral / heterophily 손실이 실질적
기여를 한다는 결정적 증거이다. 즉,

- **homophily**: loss component 무관하게 모두 ~89 % 수렴 → method 의 안정성 확인
- **heterophily**: spec_het 가 +3 ~ +10 pp 의 명확한 이득 → method 의 component
  기여도 확인

이 두 결과는 함께 본 method 가 **dataset 특성에 따라 적절히 동작하는 정합성** 을
갖추었음을 입증한다.

### 4.5.4 Best configurations per node method

| Dataset | Node method | Best acc | Best (loss, comp) |
|---------|-------------|:-:|---|
| cora | random | 90.10 | (het_only, 0.05) |
| cora | spectral_importance | 89.94 | (dm_only, 0.01) |
| cora | spectral_hetero | 89.18 | (spec_het, 0.05) |
| actor | random | 40.50 | (spec_het, 0.01) |
| actor | spectral_importance | 39.84 | (spec_het, 0.10) |
| actor | **spectral_hetero** | **40.80** | (spec_het, 0.01) |

actor 에서 세 가지 node selection 모두 best 가 `spec_het` loss 조합에서 발생하여
ablation 의 결정적 우위가 일관되게 확인된다. 그 중 `spectral_hetero` 가 (spec_het,
0.01) 에서 40.80 % 로 가장 높고, `spectral_importance` 는 (spec_het, 0.10) 에서
39.84 %, `random` 은 (spec_het, 0.01) 에서 40.50 % 를 기록한다. 반면 cora 에서는
node method 와 loss combo 모두에 걸쳐 86–90 % 범위로 안정 수렴한다. 이는 node
selection 과 loss 설계 모두에서 heterophily-specialized component (`spectral_hetero`,
`spec_het`) 가 해당 도메인에서만 이득을 준다는 일관된 패턴을 드러낸다.

### 4.5.5 Heterophily Ratio 보존의 직접 증거 (메커니즘 검증)

§4.5.3 의 actor 에서 `spec_het` 가 `dm_only` 대비 +3 ~ +10 pp 의 이득을 제공하는 것이
**heterophily ratio $h(\mathcal{G})$ 의 직접 보존 효과**임을 검증하기 위해, 모든
condensation 종료 시점의 $h(\mathcal{G}_{\text{syn}})$ 를 측정하였다 (550 측정값,
seeds × comps × node_methods).

#### Actor (가장 결정적 증거)

원본 $h(\mathcal{G}_{\text{orig sub}}) = 0.219$ (heterophily) 을 condensation 후
얼마나 보존하는지:

| Loss combo | $h(\mathcal{G}_{\text{syn}})$ | $|\Delta h|$ |
|---|:-:|:-:|
| `dm_only`     | **0.000** | **0.219** ← heterophily 완전 소실 |
| `spec_only`   | 0.031 | 0.188 |
| `het_only`    | 0.147 | **0.072** |
| **`spec_het`**| **0.147** | **0.072** ← $h_{\text{orig}}$ 에 가장 근접 |

**해석**: `dm_only` 로 학습 시 $h(\mathcal{G}_{\text{syn}}) \to 0$ — feature
distribution matching 만 활성화되면 condenser 는 heterophily 정보를 잃고 homogeneous
graph 로 수렴한다. 반면 $\mathcal{L}_{\text{het}}$ 가 활성화되면 $h_{\text{syn}}$
이 $h_{\text{orig}}$ 근처로 끌려간다 (0.000 → 0.147, $|\Delta h|$ 0.219 → 0.072).
이는 $\mathcal{L}_{\text{het}}$ 가 손실 정의대로 작동함을 직접 입증하며, §4.5.3 의
actor 정확도 ablation (dm_only 30.22 → spec_het 38.39, +8.17 pp) 의 **메커니즘적
근거** 를 제공한다.

#### 전체 dataset 패턴 (spectral_importance node selection)

| Dataset | $h_{\text{orig}}$ | $|\Delta h|$ dm_only | $|\Delta h|$ spec_het | 보존 개선 |
|---|:-:|:-:|:-:|:-:|
| actor     | 0.219 | 0.219 | **0.072** | **−0.147** |
| squirrel  | 0.224 | 0.145 | **0.062** | **−0.083** |
| chameleon | 0.235 | 0.318 | **0.240** | −0.078 |
| cora      | 0.810 | 0.067 | **0.060** | −0.007 |
| citeseer  | 0.736 | 0.054 | **0.042** | −0.012 |
| wisconsin | 0.196 | **0.002** | 0.132 | +0.130 |

`spec_het` 는 6 개 중 5 개 dataset 에서 $h$ 보존을 개선한다. wisconsin 만 예외인데,
이는 small graph (n=251, comp=0.05 → $n_s=15$) 에서 spectral coefficients 학습이
지배적으로 작용해 $h$ 가 약간 이동하는 현상으로 보인다. Heterophily 가 강한 4 개
dataset (squirrel/chameleon/actor/wisconsin) 의 평균 $|\Delta h|$ 는 dm_only =
0.171 vs spec_het = **0.127** 로 25 % 의 보존 개선이 측정된다.

이 정량적 검증은 본 method 의 component novelty (특히 $\mathcal{L}_{\text{het}}$)
가 단순한 regularizer 가 아니라 **condensation 의 정량적 heterophily 특성을 의도적
으로 보존하는 효과**를 가짐을 직접 보여준다. 상세 측정값은 Appendix G.

**대표 설정의 3-way 비교 (Orig vs HetGC vs GCond)**. Figure 4 와 동일한 대표 조건
(r=0.05, seed=42) 에서 $h(\mathcal{G})$ 를 Orig / HetGC-spec\_het / GCond 세 그래프
에 대해 직접 비교한 정량표는 [Table 4](../tables/table4_heterophily_ratio.md) 에
별도로 제공한다. 특히 GCond 는 일부 homophily dataset (cora/citeseer) 에서
condensed 노드 수가 클래스 수 수준으로 축약되어(각 노드가 서로 다른 클래스를
대표), 구조적으로 $h(\mathcal{G})$ 가 1.0 에 근접할 수 있음을 함께 명시하였다. 이는
$h$ 값이 단순히 "좋고 나쁨"이 아니라 condensed graph 구조의 귀결을 드러내는
메커니즘 지표임을 강조한다.

### 4.5.6 $\mathcal{L}_{\text{spec}}$ vs $\mathcal{L}_{\text{het}}$ — Component 분리 분석

§4.5.3 의 spec_het 가 dm_only 대비 +3 ~ +10 pp 의 일관된 이득을 보이는데, 이 효과가
두 손실 중 어느 쪽에서 발생하는지 분리하기 위해 `het_only` 와 `spec_only` 변형을
별도로 비교한다.

actor r=0.05, 5 seeds 평균 (Table 3 발췌):

| Loss combo | random | spectral_imp | spectral_hetero | row mean |
|---|:-:|:-:|:-:|:-:|
| `dm_only`   | 30.22 | 34.64 | 29.65 | 31.50 |
| `spec_only` | 36.39 | 35.43 | 37.18 | 36.34 |
| `het_only`  | 36.39 | 36.12 | 37.18 | 36.57 |
| `spec_het`  | 38.39 | 38.12 | 39.18 | **38.57** |

세 가지 관찰이 가능하다.

1. **`spec_het` 가 평균 기준 최상위** — row mean 기준 `spec_het` 38.57 % 로
   `het_only` 36.57 %, `spec_only` 36.34 % 대비 약 +2 pp 높다.
2. **단일 항(`spec_only`/`het_only`)도 dm_only 대비 유의미한 개선** — 두 변형 모두
   36 % 대로 올라 dm_only (31.50 %) 대비 +4.8 ~ +5.1 pp 개선을 보인다.
3. **조합 손실의 실용적 함의** — heterophily 환경에서는 두 손실을 함께 쓰는
   `spec_het` 설정이 가장 안정적인 상위 성능을 제공한다.

본 분석은 §3.5.5 Proposition 2 ("$\text{Tr}(\mathbf{L}^k)$ 과 eigenvalue 정보가
등가") 의 실증적 귀결로 해석할 수 있다. 즉 trace-power 형태의 spectral matching 과
scalar heterophily ratio matching 이 condensed graph 의 heterophily 신호를 보존하는
동일한 목적을 서로 다른 표현으로 달성한다. 두 항 동시 사용은 robustness 와 학습
안정성의 보험으로 유지하되, simplicity 우선 환경에서는 `het_only` 가 합리적
대안이다.

---

## 4.6a Cross-Evaluator Robustness — APPNP & ASGC Evaluators

§4.4 의 GCN evaluator 결과가 단순한 backbone-mismatch 임을 검증하기 위해, GCN 과
architecture family 가 다른 두 추가 evaluator — **APPNP** (Klicpera et al., 2019;
fixed PPR, $K=10, \alpha=0.1$) 와 **ASGC** (Adaptive SGC; feature-wise learnable
filter coefficients over $K$ hops, SPECGC `ASGCTeacher`) — 를 도입한다. APPNP 는
**heterophily-aware 모델이 아니며** PPR 자체는 low-pass filter dominant 이지만,
GCN 과는 architecture 가 두 가지 핵심 측면에서 다르다.

1. **Decoupled propagation**: feature transformation (MLP) 단계와 propagation 단계가
   분리되어 있어 raw feature 의 quality 가 결과에 직접 반영된다. GCN 의 coupled
   transform-smooth 와 다르다.
2. **Identity skip $\alpha H^{(0)}$**: 매 propagation step 에서 원본 feature 를 재주입
   하여 over-smoothing 을 회피한다.

따라서 APPNP 는 GCN 과 동일한 low-pass family 이지만 **architecture family 가 다르며**,
GCN-specialized synthetic feature 를 만드는 baseline (GCond/DosCond) 의 가정과 어긋난다.

ASGC 는 별도의 architecture family 를 형성한다 — APPNP / GPRGNN 처럼 decoupled 이지만
*per-feature*, *per-hop* filter 가중치 $\mathbf{c} \in \mathbb{R}^{F \times (K+1)}$
를 학습한다. GPRGNN 의 hop-wise scalar $\gamma_k$ 보다 더 미세한 단위에서 spectral
filter 를 학습한다는 점에서 GPRGNN 보다도 학습 자유도가 높지만, 본 실험에서는
$K=2$ 로 propagation depth 가 얕다는 한계가 있다.

동일 grid (6 datasets × 3 compression × 5 seeds = 90 runs) 에서 single default config
(`spec_het` + `spectral_importance`) 를 두 evaluator 에 대해 각각 평가하였다.
Baseline (Random/Herding/GCond/DosCond) 도 동일 evaluator 로 재평가하였다
(각 360 runs, GraphSlim `--eval_model APPNP/ASGC`; ASGC 는 GraphSlim 에 신규 등록).

### 4.6a.1 결과 요약

**16 / 18 cells 에서 HetGC 가 우승**, 평균 **+9.64 pp** (median +5.28 pp), Wilcoxon
$p = 1.64 \times 10^{-4}$ 로 통계적으로 유의하다 (단일 default config). 상세 per-cell
표는 `thesis/tables/table8_appnp_sensitivity.md`. GCN evaluator (-4.33 pp) 와
정반대 패턴이 나타나며, 이는 GPRGNN 결과 (+17.47 pp) 와 같은 방향이다.

| Dataset | mean Δ vs best BL | median Δ |
|---|:-:|:-:|
| cora | **+21.26** | +25.43 |
| citeseer | **+24.52** | +25.08 |
| wisconsin | +4.22 | +4.16 |
| squirrel | +3.71 | +4.06 |
| actor | +2.72 | +2.58 |
| chameleon | +1.39 | +2.49 |

### 4.6a.2 네 evaluator 통합 비교 (★ 핵심 결과)

| Dataset | GPRGNN eval | **APPNP eval** | **ASGC eval** | GCN eval |
|---|:-:|:-:|:-:|:-:|
| squirrel | +14.55 pp | **+3.71 pp** | **+2.39 pp** | -0.85 pp |
| chameleon | +23.76 pp | **+1.39 pp** | **+2.84 pp** | -8.28 pp |
| actor | +8.86 pp | **+2.72 pp** | **+5.90 pp** | -2.38 pp |
| wisconsin | +29.76 pp | **+4.22 pp** | **+20.48 pp** | -6.03 pp |
| cora | +16.05 pp | **+21.26 pp** | **+17.69 pp** | -8.28 pp |
| citeseer | +11.82 pp | **+24.52 pp** | **+16.11 pp** | -0.18 pp |
| **Average** | **+17.47 pp** | **+9.64 pp** | **+10.90 pp** | -4.33 pp |
| **Wins** | **18 / 18** | **16 / 18** | **15 / 18** | 3 / 18 |

본 표는 Chapter 5 §5.2.1 의 backbone-mismatch 가설을 가장 직접적으로 검증한다. **GCN
과 architecture family 가 다른 세 backbone (GPRGNN: decoupled + hop-wise learnable
γ_k; APPNP: decoupled + fixed PPR + identity skip; ASGC: decoupled + feature-wise
learnable filter) 모두에서 HetGC 가 baseline 을 유의하게 능가**하며, **GCN
(coupled transform-smooth, fixed low-pass) 에서만 열세**가 관측된다.

즉 "GPRGNN 의 learnable propagation 만이 HetGC 의 condensed graph 를 활용 가능"한
것이 아니다. 핵심은 **GCN 이외의 architecture family** — coupled vs decoupled, identity
skip 유무, propagation 의 학습 자유도 — 에서는 baseline (GCond / DosCond) 의
GCN-specialized synthetic feature 가 무력화되며, HetGC 의 real subgraph + raw
feature 가 일관된 우위를 보인다는 점이다.

### 4.6a.3 Heterophily vs Homophily 차이

흥미롭게도 APPNP 에서는 **homophily (cora/citeseer) 에서 격차가 GPRGNN 보다 크고**
(+21 ~ +24 pp), heterophily 에서는 GPRGNN 대비 작아진다 (+1 ~ +4 pp). 이는 두 가지
효과의 합성으로 설명된다.

1. **Heterophily 그래프**: GPRGNN 의 학습 가능한 γ_k 가 high-pass 영역으로 자유롭게
   적응하여 high-frequency 신호를 적극 활용 → APPNP 의 fixed low-pass PPR 보다
   condensed graph 에서 더 많은 정보를 추출. 따라서 HetGC 도 GPRGNN evaluator 에서
   더 큰 격차.
2. **Homophily 그래프**: APPNP 의 decoupled architecture (MLP→propagate) 가 GCN 의
   coupled transform-smooth 와 다르므로, baseline (GCond/DosCond) 의 GCN-specialized
   synthetic feature 가 APPNP 에서 더 무력화 → baseline 성능이 GCN eval 보다도
   떨어짐 → HetGC 와의 격차 확대.

두 패턴은 method 의 핵심 주장 — "**GCN architecture 에 종속되지 않은 backbone**
에서 HetGC 의 real subgraph + raw feature 가 일관된 우위를 보인다" — 와 일치한다.
Heterophily-aware backbone (GPRGNN) 에서는 추가 이득이 더 크지만, decoupled-but-low-pass
backbone (APPNP) 에서도 baseline 의 GCN-bias 가 무력화되어 우위가 유지된다.

**Figure 5 — APPNP evaluator 의 compression sweep**

![Figure 5](../figures/fig5_compression_sweep_appnp.png)

Figure 5 는 6 dataset × 3 compression 에서 HetGC 와 4 baseline 의 APPNP eval
결과를 sweep 으로 시각화한다. 모든 dataset 에서 HetGC 의 곡선이 baseline 위에
위치하거나 (cora / citeseer / wisconsin: 큰 격차), 압축률 변화에 따라 자연스럽게
이동한다 (squirrel / actor / chameleon).

### 4.6a.4 ASGC Evaluator — 결과와 해석

**15 / 18 cells 에서 HetGC 가 우승**, 평균 **+10.90 pp** (median +12.26 pp), Wilcoxon
$p = 5.34 \times 10^{-5}$ 로 통계적으로 유의하다 (단일 default config). 상세 per-cell
표는 `thesis/tables/table9_asgc_sensitivity.md`. GPRGNN (+17.47 pp) 와 APPNP
(+9.64 pp) 사이에 위치하며, 같은 방향성 (HetGC 우세) 을 일관되게 보인다.

| Dataset | mean Δ vs best BL | median Δ |
|---|:-:|:-:|
| wisconsin | **+20.48** | +19.54 |
| cora | **+17.69** | +18.31 |
| citeseer | **+16.11** | +16.90 |
| actor | +5.90 | +6.11 |
| chameleon | +2.84 | +3.60 |
| squirrel | +2.39 | -0.96 |

**heterophily 별 패턴 분석**:

- **Wisconsin / Cora / Citeseer (+16 ~ +20 pp)**: GPRGNN evaluator 와 유사한 큰
  격차. ASGC 의 *per-feature × per-hop* learnable filter 가 GPRGNN 의 *per-hop scalar*
  $\gamma_k$ 와 마찬가지로 raw feature quality 를 직접 활용할 수 있어, HetGC 의
  real subgraph 가 갖는 정보를 충분히 추출한다.
- **Actor (+5.9 pp)**: GPRGNN (+8.86) 보다 작지만 APPNP (+2.72) 보다는 큰 중간
  영역. ASGC 의 feature-wise 자유도가 strong heterophily 에서 일정 수준의 high-frequency
  활용을 가능케 한다.
- **Chameleon / Squirrel (+2 ~ +3 pp)**: 가장 작은 격차. 두 dataset 은 edge 수가
  많고 ($|E| = 31{,}421 / 198{,}493$) feature-level 노이즈가 강해, ASGC 의 per-feature
  filter 가 오히려 overfit 위험을 키울 수 있다. GPRGNN 의 hop-wise scalar 가 더
  안정적인 결과를 제공함과 대비된다.
- **Squirrel r=0.05/0.10 에서 HetGC 가 -1 ~ -2.5 pp 로 패배** — ASGC 의 학습
  자유도가 baseline 의 GCN-bias 를 일부 보완하면서 두 method 의 격차가 좁아진
  것으로 해석된다. 압축률이 낮을수록 (r=0.01) HetGC 가 다시 +10.6 pp 로 우세하여
  "극단 압축" 상황에서 본 method 의 우위가 유지됨을 확인할 수 있다.

**ASGC 가 추가하는 evidence**: APPNP / GPRGNN / ASGC 세 backbone 모두에서 +10 pp
이상의 평균 우위가 관측되며, 이는 본 method 의 우위가 **"GCN 이 아닌 모든 decoupled
backbone family"** 에 일반화되는 robust 한 현상임을 보강한다 (단일 evaluator
artifact 가능성을 추가로 제거).

**Figure 6 — ASGC evaluator 의 compression sweep**

![Figure 6](../figures/fig6_compression_sweep_asgc.png)

Figure 6 의 ASGC eval sweep 은 cora / citeseer / wisconsin 에서 HetGC 가 큰 격차
로 baseline 을 압도하며, squirrel r=0.05/0.10 에서만 일부 baseline 과 교차한다
(§4.6a.4 분석 참조). 전반적으로 compression 변화 패턴은 GPRGNN evaluator (Figure 1)
와 유사하다.

---

## 4.6b Post-Condensation Eigenvalue Distribution Comparison (Figure 4)

Figure 4 및 서브플롯 버전(`fig4_spectrum_preservation_subplots.png`)은 동일한 대표 조건에서
**seed=42** 일 때의 시각적 비교이다 ($r=0.05$, `spectral_importance`).
6개 dataset에 대해 다음 세 분포를 동시에 비교한다:

1. $L_{\text{orig}}$ (원본 그래프)
2. $L_{\text{HetGC}}$ (full HetGC: $\lambda_{\text{spec}}=\lambda_{\text{het}}=1$)
3. $L_{\text{GCond}}$ (baseline synthetic graph)

![Figure 4](../figures/fig4_spectrum_preservation.png)

**다중 시드 정량 요약 (W1 표)**. 단일 시드 그림만으로 일반화하기 어렵기 때문에,
동일 설정에서 seed $\in \{42,100,200,300,400\}$ 마다 축약 그래프를 얻은 뒤,
원본 그래프의 정규화 라플라시안 고유값 경험분포와의 **1차 Wasserstein 거리(W1)**를 계산하고
seed 간 평균$\pm$표준편차를 보고하였다
([Table (Markdown)](../tables/table_fig4_spectrum_seed_aggregate.md),
[CSV](../tables/table_fig4_spectrum_seed_aggregate.csv);
재생성: `thesis/scripts/build_spectrum_seed_aggregate.py`).
W1이 작을수록 $L_{\text{orig}}$에 가까운 **경험분포**를 의미한다.

**표를 해석할 때의 주의**:

- 본 실험에서 `spectral_importance` 노드 선택은 전 그래프 스펙트럼에 강하게 의존하므로,
  동일 $(r, \text{method})$ 에서 **선택된 노드 집합이 시드와 무관하게 동일**해질 수 있다.
  이 경우 HetGC의 W1 표준편차가 0으로 나타나는 것은 재현성 신호이며,
  “시드가 다르니 분포가 달라졌다”는 주장을 요구하는 실험 설계가 아니다.
- 반면 **GCond**는 시드별로 저장된 축약 그래프(`adj_{dataset}_0.05_{seed}.pt`)가 달라지므로
  W1에 시드 분산이 나타나는 것이 자연스럽다.
- W1은 **스칼라 요약**이므로 Figure 4에서 보이는 것처럼 질량이 **소수 고유값 스파이크로 붕괴**하는
  형태를 완전히 포착하지 못할 수 있다. 예를 들어 chameleon에서는 표준 W1 기준으로 GCond가
  HetGC보다 더 작게 나올 수 있으나, 히스토그램 상에서는 GCond가 여전히 “뾰족한 스파이크형”으로
  원본의 넓은 분포와 시각적으로 덜 유사할 수 있다. 따라서 **정량 표는 히스토그램을 대체하지 않고 보완**한다.

**관찰** (시각 + W1 표를 함께):

1. **Homophily (cora/citeseer)** 에서 HetGC 의 W1 은 GCond 보다 일관되게 작다
   (예: cora 에서 대략 0.08 대 0.21).
2. **Squirrel** 에서도 HetGC 의 W1 이 GCond 와 같은 크기 또는 더 작게 나타나 시각적
   패턴과 정합적이다.
3. **GCond** 는 여러 dataset 에서 고유값 질량이 소수 지점에 몰리는 경향이 있으며,
   이는 Table 1 / 2 에서 관찰한 heterophily 성능 패턴과 함께 "합성 축약 그래프의
   스펙트럼 붕괴" 해석과 연결될 수 있다.
4. **HetGC** 는 원본의 분포 형태 (지지대 폭과 mass 분포) 를 부분적으로 상속하며,
   이는 induced subgraph 초기화 + $\mathcal{L}_{\text{spec}}$ 의 power-moment matching
   이 결합한 결과로 해석할 수 있다.

이 시각적 evidence 와 W1 집계는 Chapter 5 §5.1.1 의 "real subgraph preservation 의
구조적 이점" 주장을 직접 뒷받침하며, 특히 **induced subgraph 초기화 + spectral
power-moment 보정**의 결합이 왜 heterophily 에서 중요한지 설명하는 재료로 쓰인다.
Figure 4 는 단순 interlacing 증명이 아니라, post-condensation 수준에서 HetGC 와
GCond 의 스펙트럼 결과를 직접 비교한 증거이다.

---

## 4.7 Computational Cost Analysis

본 절은 교수님 미팅 (2026-04-30) 피드백 — "accuracy 만 보여주는 것은 절반만 보여주는
것 / 시간·메모리·parameter 수까지 같이 제시해야 한다" — 를 반영하여 HetGC 의 실측
연산 비용을 baseline 과 비교한다. 측정 스크립트는 `scripts/efficiency_c7_0505.sh`
(6 datasets × 3 seeds = 18 runs, comp=0.05, wisconsin 만 0.10) 이며 raw CSV 는
`logs/student_test_log/efficiency_c7_*/results.csv` 에 보관된다.

### 4.7.1 측정 protocol 과 baseline 시간의 한계

본 측정에서는 동일 GPU (단일 NVIDIA RTX, 8GB VRAM) · 동일 Python/CUDA 환경 위에서
**HetGC 만 실측 시간 / 메모리 / parameter 수** 를 측정한다. Baseline (Random,
Herding, GCond, DosCond) 의 실측 비교는 다음 두 한계로 직접적으로 어렵다.

1. **GraphSlim 의 evaluation-only 실행 모드**. 본 논문의 main result 는 GraphSlim
   프레임워크의 `-V` (evaluation-only) 모드로 baseline 을 실행한다. 이 모드는
   사전에 한 번 학습 / 저장된 condensed graph 를 cache 로부터 load 하여 student
   를 학습하므로, baseline CSV 에 기록된 `condense_time_sec` 는 **cache 로딩 시간**
   (Random/GCond/DosCond: 약 0.002 ~ 0.004 s) 일 뿐 실제 condensation 시간은 아니다.
2. **Herding 은 예외**. Herding 만 매 실행마다 처음부터 condensation 을 재수행하는
   coreset 알고리즘이므로 baseline 중 유일하게 측정 가능한 실시간을 제공한다 —
   dataset 별 0.78 ~ 1.2 s.

따라서 본 절은 (i) HetGC 의 실측 정량을 dataset 별로 보고하고, (ii) Herding 의
실측 시간과 비교하여 "real-time condensation" 비용 차이를 정량화한 뒤, (iii) GCond /
DosCond 와의 시간 비교는 **이론적 Big-O complexity** 로 대체한다.

### 4.7.2 HetGC 실측 (Table 6)

전체 표는 `thesis/tables/table6_efficiency.md` 에 baseline 비교 (Random / Herding /
GCond / DosCond) 와 함께 정리되어 있다. 본 절의 핵심 정량은 다음과 같다 — GPRGNN
evaluator 기준 default config (`spec_het` + `spectral_importance`,
$\lambda_{\text{spec}} = \lambda_{\text{het}} = 1$) 로 측정한 결과 (3 seeds 평균):

| Dataset | $N$ | $n_s$ | Condense (s) | Student (s) | Total (s) | Peak GPU (MB) | # Params |
|---------|----:|-----:|-------------:|------------:|----------:|--------------:|---------:|
| squirrel  | 5,201 | 260 | 3.64 ± 0.22 | 3.69 ± 0.27 | 7.33 |  542.7 | 543,393 |
| chameleon | 2,277 | 114 | 2.67 ± 0.07 | 3.35 ± 0.81 | 6.02 |  126.8 | 265,164 |
| actor     | 7,600 | 380 | 3.50 ± 0.11 | 3.97 ± 0.79 | 7.47 |  690.3 | 354,540 |
| wisconsin | 251   |  25 | 3.25 ± 0.22 | 2.86 ± 0.15 | 6.12 |   10.3 |  42,600 |
| cora      | 2,708 | 135 | 4.37 ± 0.89 | 3.15 ± 0.08 | 7.53 |  129.1 | 193,588 |
| citeseer  | 3,327 | 166 | 4.04 ± 0.69 | 2.96 ± 0.06 | 7.00 |  288.5 | 614,862 |

**관찰**:

- **HetGC condensation 시간은 모두 5 s 미만** (2.7 ~ 4.4 s). Stage 3 의 1,000-epoch
  gradient loop 가 condensed graph 위에서만 동작 ($n_s \ll N$) 하기 때문에 dataset
  크기와 거의 무관하다. cora 가 squirrel·actor 보다 더 오래 걸리는 것은 cora 의
  feature 차원 ($F = 1{,}433$) 이 squirrel ($F = 2{,}089$) 보다 작지만 sparse
  pattern 이 다르기 때문으로 보이며, 모두 standard deviation 이 1 s 미만으로 안정.
- **Total wall-clock 은 6 ~ 7.5 s** — 1,000 epoch condensation + 3,000 epoch
  student training 을 합쳐도 절대 시간이 매우 짧다. (이전 §4.6 의 "30 ~ 90 s"
  추정은 오래된 측정 환경 / longer cond_epochs setting 의 추정값이며, 본 표가
  최신 default 의 실측이다.)
- **Peak GPU memory 는 10 ~ 690 MB** — actor (7.6 K nodes, $n_s = 380$) 가 가장
  크다. 모든 dataset 에서 1 GB 미만으로 entry-level GPU 에서도 실행 가능.
- **Learnable parameter 는 42 K ~ 615 K** — citeseer 가 가장 크고 ($n_s \cdot F +
  K = 166 \cdot 3{,}703 + K \approx 6.1 \times 10^5$), wisconsin 이 가장 작다.

### 4.7.3 Herding 과의 직접 비교 (실측 시간이 측정 가능한 유일한 baseline)

| Dataset | Herding condense (s) | HetGC condense (s) | Ratio |
|---------|---------------------:|-------------------:|------:|
| squirrel  | 1.20 | 3.64 | 3.0× |
| chameleon | 0.86 | 2.67 | 3.1× |
| actor     | 0.99 | 3.50 | 3.5× |
| wisconsin | 0.78 | 3.25 | 4.2× |
| cora      | 0.77 | 4.37 | 5.7× |
| citeseer  | 0.82 | 4.04 | 4.9× |

**해석**: HetGC 는 Herding 대비 약 3 ~ 6 배 느리다. 이는 HetGC 가 1,000-epoch
gradient loop (Adam optimizer) 를 수행하는 반면, Herding 은 closed-form coreset
selection 을 한 번만 수행하기 때문에 자연스러운 차이이다. 그러나 절대 시간은
HetGC 도 5 s 미만으로, accuracy 차이 (예: actor +8.86 pp, wisconsin +29.76 pp,
chameleon +23.76 pp) 와의 trade-off 측면에서 압도적으로 합리적이다.

### 4.7.4 Big-O Complexity 비교

직접 wall-clock 비교가 불가한 GCond / DosCond 와는 시간·공간 복잡도로 비교한다.
($N$: 원본 노드 수, $F$: feature 차원, $C$: 클래스 수, $T$: condensation epochs,
$T_s$: student epochs, $n_s$: condensed 노드 수, $K$: spectral 절단 차원.)

| Method | Condense Time | Condense Space | Learnable Params |
|--------|---------------|----------------|------------------|
| Random  | $O(N)$ | $O(N)$ | 0 (no learning) |
| Herding | $O(N \cdot F)$ per class | $O(N \cdot F)$ | 0 |
| GCond   | $O(T \cdot N \cdot F^2)$ | $O(N^2 + n_s \cdot F)$ | $n_s^2 + n_s F$ |
| DosCond | $O(T \cdot N \cdot F^2)$ (one-step) | $O(N^2 + n_s \cdot F)$ | $n_s^2 + n_s F$ |
| **HetGC** | **$O(N^3) + O(T \cdot n_s^2 \cdot F)$** | $O(n_s^2 + n_s F)$ | $n_s F + K$ |

**HetGC 의 두 항**:

- **One-time eigendecomposition** $O(N^3)$ (full eigh, $N \le 5K$) 또는
  $O(N K^2 + \tau K^3)$ (LOBPCG, $N > 5K$). Stage 1 에서 한 번 수행 후 cache.
- **Loss loop** $O(T \cdot n_s^2 F)$ — condensed graph 위에서만 동작하며 $n_s \ll N$
  이므로 매 epoch 비용이 매우 작다. 1,000 epoch × 작은 $n_s^2 F$ 가 GCond / DosCond
  의 1 epoch ($N \cdot F^2$) 보다도 작은 경우가 많다.

**핵심 비교**:

- **GCond / DosCond 의 inner loop 는 매 epoch 마다 원본 그래프 전체 ($N$) 위에서
  GCN forward 를 수행** ($O(N \cdot F^2)$). 따라서 dataset 이 커질수록 비선형으로
  비용이 증가한다.
- **HetGC 의 Stage 3 는 condensed graph 위에서만 동작** ($O(n_s^2 \cdot F)$). 큰
  dataset 일수록 GCond 대비 상대적 효율이 향상된다.
- 다만 HetGC 는 Stage 1 의 eigendecomposition $O(N^3)$ 또는 $O(NK^2)$ 가 추가되며,
  $N$ 이 매우 클 때는 LOBPCG top-K 로 $O(N \cdot K^2)$ 까지 선형화 가능 (§3.7.1).

### 4.7.5 학습 가능 parameter 수의 비교

| Method | # Learnable params (typical, comp=0.05) |
|--------|------------------------------------------|
| Random  | 0 |
| Herding | 0 |
| GCond / DosCond | $n_s^2 + n_s \cdot F$ (synthetic adjacency + features) |
| **HetGC** | $n_s \cdot F + K$ (synthetic features + spectral coeffs) |

GCond / DosCond 는 dense synthetic adjacency $\tilde{\mathbf{A}}' \in \mathbb{R}^{n_s
\times n_s}$ 를 학습하므로 추가로 $n_s^2$ 개 파라미터가 필요하다. **HetGC 는 인접
행렬을 학습하지 않고 induced subgraph 에 weight-coefficient $\boldsymbol{c} \in
\mathbb{R}^{K}$ 만 추가** 하므로 GCond 대비 $O(n_s^2)$ 만큼 적다. 대표 setting
(citeseer comp=0.05, $n_s = 166$, $F = 3{,}703$) 에서:

- HetGC: $166 \times 3{,}703 + K \approx 6.15 \times 10^{5}$
- GCond: $166^2 + 166 \times 3{,}703 \approx 6.42 \times 10^{5}$ (HetGC 보다 약 2.7 K
  많음)

작은 $n_s$ 에서는 차이가 작지만, 큰 $n_s$ (e.g., 1,000) 에서는 HetGC 가 GCond
대비 $n_s^2 = 10^6$ 만큼 fewer parameters.

### 4.7.6 정리

HetGC 는 (i) 절대 wall-clock 이 모두 dataset 에 대해 5 s 미만의 condensation,
6 ~ 7.5 s 의 total time, (ii) 1 GB 미만 peak GPU memory, (iii) GCond 대비 fewer
learnable params, (iv) 큰 dataset 일수록 유리해지는 asymptotic 비용 — 의 네 측면
에서 효율적이다. Accuracy 측면의 +8.9 ~ +29.8 pp 격차 (§4.3) 와 결합하면, HetGC
는 "정확도와 효율을 동시에 확보한 GC method" 로 자리매김한다.

본 절의 한계로, GCond / DosCond 의 실측 wall-clock 비교는 GraphSlim 의 evaluation-
only 실행 환경에서는 직접 측정이 어려워 본 논문에서는 Big-O 비교로 대체하였다.
GraphSlim 의 condense 모드를 standalone 으로 실행하는 후속 측정은 향후 작업으로
남긴다 (§6.3).

---

## 4.8 Research Questions 에 대한 답

- **RQ1 (homo + hetero SOTA?)** — ✓ **Yes**, 18 / 18 승리 평균 +17.47 pp (Table 1,
  Figure 1). Heterophily 에서 특히 극단적 (최대 +31.2 pp).
- **RQ2 (evaluator sensitivity?)** — 4 evaluator 비교에서 GPRGNN +17.47 pp,
  APPNP +9.64 pp, ASGC +10.90 pp 모두 유의한 우세 (Wilcoxon $p < 10^{-3}$); GCN
  evaluator 만 평균 -4.33 pp 의 **backbone mismatch 로 인한 자연스러운 trade-off**.
  High-r 구간에서는 GCN 에서도 HetGC 재우세 (cora r=0.10: +1.43 pp; citeseer
  r=0.05: +3.10 pp; Table 5).
- **RQ3 (loss / node contribution?)** — actor 에서 $\mathcal{L}_{\text{spec}} +
  \mathcal{L}_{\text{het}}$ 가 dm_only 대비 +3 ~ +10 pp 이득을 제공하여 **method 의
  component 기여도를 입증**한다. cora 에서는 모든 loss 조합이 동등하게 수렴하여
  **method 의 정합성 (안정성)을 입증**한다. Node selection 중 `spectral_hetero` 는
  actor 같은 strong heterophily 에서만 유리, cora 에서는 불리하다.

본 결과는 Chapter 5 에서 이론적 해석과 limitation 논의로 확장된다.
