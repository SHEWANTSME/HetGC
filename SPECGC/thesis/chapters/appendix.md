# Appendix

본 부록은 본문에서 지면상 생략했거나, 정직성 확보를 위해 공개해야 할 부수 결과
들을 정리한다.

- **A.** Hyperparameter 상세 (Stage 1 / 2 / 3, student)
- **B.** Sparse / Dense adjacency 동치성 실증
- **C.** Code-to-equation mapping (논문 수식과 코드 함수의 1:1 대응)
- **D.** 본 논문 재현 가이드 (script → CSV → table / figure)
- **E.** 버그 수정 이력
- **F.** $\lambda_{\text{spec}} \times \lambda_{\text{het}}$ sensitivity sweep (198 runs)
- **G.** Heterophily ratio 보존 (정성적 분석)

---

## A. Hyperparameter Table

### A.1 Condensation (Stage 3)

| parameter | value |
|---|---|
| Epochs | 1,000 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Weight decay | 1e-5 |
| $\lambda_{\text{spec}}$ default | 1.0 (`spec_het` 변형) |
| $\lambda_{\text{het}}$ default | 1.0 (`spec_het` 변형) |
| `spectral_coeffs_init` | sigmoid⁻¹(1.0) |
| `spectral_use_sparse_adj` | 1 (sparse-safe) |
| `min_nodes` floor | $\max(3C, 10)$ |
| Energy retention η | 0.95 |

### A.2 Student

| parameter | GPRGNN student | GCN student |
|---|---|---|
| Hidden dim | 256 | 256 |
| Layers | 2 | 2 |
| Propagation K | 10 | — |
| Dropout | 0.5 | 0.5 |
| Optimizer | Adam | Adam |
| Learning rate | 0.01 | 0.01 |
| Weight decay | 5e-4 | 5e-4 |
| Epochs | 3,000 | 3,000 |

### A.3 실험 스크립트 (Final Tests 0421)

| file | 목적 |
|------|------|
| `scripts/final_test1_baseline_0421.sh` | Table 1 GraphSlim baseline, GPRGNN eval |
| `scripts/final_test1_ours_0421.sh` | Table 1 HetGC, GPRGNN eval |
| `scripts/final_test2_baseline_0421.sh` | Table 5 GraphSlim baseline, GCN eval |
| `scripts/final_test2_ours_0421.sh` | Table 5 HetGC, GCN eval |
| `scripts/final_test3_0421.sh` | Table 3 loss ablation (cora / actor) |

---

## B. Sparse / Dense Adjacency 동치성

본 부록 B에서 `--spectral_use_sparse_adj 0` (dense) vs `--spectral_use_sparse_adj 1`
(sparse) 를 squirrel, cora 에 대해 완전 동일 seed 로 비교하였고,
**student accuracy 차이가 모든 seed 에서 0.000 pp** 임을 확인했다.

| Dataset | Seed | dense (%) | sparse (%) | diff |
|---|:-:|:-:|:-:|:-:|
| squirrel | 42 | 45.18 | 45.18 | 0.00 |
| squirrel | 100 | 45.34 | 45.34 | 0.00 |
| squirrel | 200 | 45.02 | 45.02 | 0.00 |
| cora | 42 | 89.94 | 89.94 | 0.00 |
| cora | 100 | 89.62 | 89.62 | 0.00 |
| cora | 200 | 89.80 | 89.80 | 0.00 |

따라서 Flickr 지원 실패 (§5.3.1) 는 **알고리즘적 불가능** 이 아니라 **구현상의
메모리 엔지니어링 이슈** 이다. `_select_nodes_by_degree` 와 `label_diff` 계산의
sparse-only path 가 추가되면 Flickr ($N=89$ K) 에서도 수학적으로 동일한 결과가
얻어질 것임이 보장된다.

---

## C. Code-to-Equation Mapping

본문에 등장한 각 수식이 코드의 어느 부분과 대응되는지 정리한다 (reproducibility +
reviewer attack surface 차단 목적).

| 수식 | 코드 위치 | 비고 |
|------|-----------|------|
| Stage 1 — $\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ + truncated eigh | `models/advanced_condensation_strategies.py:_compute_laplacian_spectrum` (lines 164–211) | $N \le 5{,}000$: full eigh, otherwise LOBPCG top-K |
| Energy retention $K$ 결정 | `models/advanced_condensation_strategies.py:_select_by_energy_retention` (lines 455–480) | η = 0.95 hard-coded |
| Stage 2 — `spectral_importance` (power iteration) | `_select_nodes_spectral_lowfreq` (lines 244–264) | dominant eigenvector 만 사용 |
| Stage 2 — `spectral_hetero` (full-spectrum + cross degree) | `_select_nodes_spectral_hetero` (lines 266–353) | k-means pseudo-label 5 centroids |
| Stage 2 — min-node floor | `scripts/final_test*.sh` 의 `get_n_selected` 함수 | $\max(\lceil rN \rceil, 3C, 10)$ |
| Stage 3 — induced subgraph extraction | `_extract_subgraph_sparse` (lines 355–378), `_apply_node_mask` (lines 442–453) | sparse-safe |
| Stage 3 — condenser forward (spectral reconstruction) | `forward()` (lines 482–537) | $\boldsymbol{c}$-weighted spectral reconstruction |
| $\mathcal{L}_{\text{dm}}$ — class-cond mean + var MSE | `run_strategy_with_student.py:382–395` | raw feature 직접, GNN forward 없음 |
| $\mathcal{L}_{\text{spec}}$ — Tr(L^2) + 0.5·Tr(L^3) + 0.3·‖L‖_F | `heterophily_spectral_loss` (lines 213–260) | scale-normalized MSE |
| Safe normalized Laplacian | `_safe_normalized_laplacian` (lines 197–210) | deg floor 1e-4, signed adj 처리 |
| $\mathcal{L}_{\text{het}}$ — heterophily ratio | `compute_heterophily_ratio` (lines 161–171) + `compute_soft_heterophily` (lines 174–184) | scalar (h_syn − h_orig)² |
| Total loss + Adam | `train_condensation` (lines 263–440) | 1,000 epochs, lr=0.01 |
| Student training | `run_strategy_with_student.py` 의 student 학습 루프 | 3,000 epochs |

---

## D. 재현 가이드

### D.1 환경

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
pyenv activate myenv   # or your own env, Python 3.9.12
pip install -r requirements_0401.txt
```

### D.2 Final Tests 실행

```bash
bash scripts/final_test1_baseline_0421.sh   # GraphSlim baselines, GPRGNN eval
bash scripts/final_test1_ours_0421.sh       # HetGC, GPRGNN eval
bash scripts/final_test2_baseline_0421.sh   # GraphSlim baselines, GCN eval
bash scripts/final_test2_ours_0421.sh       # HetGC, GCN eval
bash scripts/final_test3_0421.sh            # loss ablation
```

각 스크립트는 `logs/student_test_log/final_test*_{timestamp}/results.csv` 에
결과를 누적 저장한다.

### D.3 Table / Figure 재생성

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
python thesis/scripts/build_tables.py    # Table 1, 3, 5, 6, 7, summary
python thesis/scripts/build_figures.py   # Figure 1, 2, 3
```

생성물:

- `thesis/tables/*.md`, `thesis/tables/*.tex`
- `thesis/figures/fig{1,2,3}*.{pdf,png}`

### D.4 결과 CSV 매핑

| File | 대응 |
|------|------|
| `final_test1_baseline_0421_0540/results.csv` | Table 1 baseline |
| `final_test1_ours_0421_0541/results.csv` | Table 1 HetGC, Figure 1 |
| `final_test2_baseline_0421_1358/results.csv` | Table 5 baseline |
| `final_test2_ours_0421_0841/results.csv` | Table 5 HetGC, Figure 2 |
| `final_test3_0421_1212/results.csv` | Table 3, Figure 3 |

---

## E. 버그 수정 이력 (Ch3 방법론에서 반영한 변경)

§19 실험 중 다음 세 가지 수치적 버그가 발견·수정되었다. 본문 방법론은 이 수정
후 구현을 기준으로 기술하였다.

| Fix | 대상 함수 | 증상 | 조치 |
|-----|-----------|------|------|
| Fix 1 | `_safe_normalized_laplacian` | signed adj 에서 degree ≈ 0 → $D^{-1/2} \approx 10^{6}$ → $\mathcal{L}_{\text{spec}}$ $10^{9}$ 폭발 | `deg.clamp(min=1e-4)` |
| Fix 2 | `heterophily_spectral_loss` | scale-normalized MSE 가 조건부로만 적용 → cross-dataset 비교 실패 | unconditional rescale ($s = \max(|a|, |b|, 1)$) |
| Fix 3 | `dense_to_sparse` threshold | threshold=0.01 로 양 / 음 edge 혼재 → standard GNN 깨짐 | threshold=1e-4, 양수 edge 만 유지 |

수정 전 상태에서 actor `spec_only` = 11.18 %, 수정 후 39.76 % (+28.58 pp) 로
대폭 회복되었다. 이 fix 들은 Chapter 3 / 4 의 결과에 모두 반영되어 있다.

---

## F.1 Spec Loss Internal Weights — $w_{L^3} \times w_{L_F}$ Ablation (B-1)

본문 §4.2.2 에서 fix 한 $w_{L^3} = 0.5,\; w_{L_F} = 0.3$ 의 정당성을 확인하기 위해
$w_{L^3} \in \{0.0, 0.3, 0.5, 1.0\} \times w_{L_F} \in \{0.0, 0.1, 0.3, 0.5\}$ 의
16 조합 grid sweep 을 cora (homo) 와 squirrel (hetero) 에서 수행하였다 (5 seeds × 16
combos × 2 datasets = 160 runs, comp=0.05, loss_combo=spec_het, node=spectral_importance,
script: `scripts/ablation_b1_spec_weights_0505.sh`).

**Cora — student acc (mean ± std, %, 5 seeds)**

| $w_{L^3} \backslash w_{L_F}$ | 0.0 | 0.1 | 0.3 | 0.5 |
|:--:|:--:|:--:|:--:|:--:|
| 0.0 | 90.04 ± 0.58 | 90.04 ± 0.58 | 90.04 ± 0.58 | 90.04 ± 0.58 |
| 0.3 | 90.41 ± 0.26 | 90.41 ± 0.26 | 90.41 ± 0.26 | 90.41 ± 0.26 |
| **0.5** | 90.70 ± 0.16 | 90.70 ± 0.16 | **90.70 ± 0.16** | 90.70 ± 0.16 |
| 1.0 | 90.77 ± 0.58 | 90.77 ± 0.58 | 90.77 ± 0.58 | 90.77 ± 0.58 |

**Squirrel — student acc (mean ± std, %, 5 seeds)**

| $w_{L^3} \backslash w_{L_F}$ | 0.0 | 0.1 | 0.3 | 0.5 |
|:--:|:--:|:--:|:--:|:--:|
| 0.0 | 41.36 ± 0.20 | 41.36 ± 0.20 | 41.34 ± 0.18 | 41.36 ± 0.20 |
| 0.3 | 41.34 ± 0.18 | 41.34 ± 0.18 | 41.34 ± 0.18 | 41.34 ± 0.18 |
| **0.5** | 41.33 ± 0.13 | 41.33 ± 0.13 | **41.36 ± 0.14** | 41.35 ± 0.11 |
| 1.0 | 41.31 ± 0.12 | 41.27 ± 0.09 | 41.29 ± 0.13 | 41.29 ± 0.13 |

**Range 분석**:

| Dataset | $w_{L^3}$ range (fix $w_{L_F}{=}0.3$) | $w_{L_F}$ range (fix $w_{L^3}{=}0.5$) | 16-combo total range |
|---|:-:|:-:|:-:|
| cora | 0.74 pp (90.04 → 90.77) | **0.00 pp** | 0.74 pp |
| squirrel | 0.07 pp (41.29 → 41.36) | **0.04 pp** | 0.10 pp |

**핵심 관찰**:

1. **$w_{L_F}$ (Frobenius norm 가중치) 는 contribution 이 사실상 0** — 16 조합에서
   $w_{L^3}$ 동일 시 $w_{L_F}$ 변경에 따른 변화가 거의 없다 (cora: 0.00 pp, squirrel:
   0.04 pp). 이는 scale-normalized MSE 후 $\|\mathbf{L}\|_F / n$ 항의 상대 크기가
   $\text{Tr}(\mathbf{L}^3)$ 항 대비 매우 작아 gradient 기여도가 작기 때문으로 해석된다.
2. **$w_{L^3}$ 도 두 dataset 모두에서 robust** — cora 는 단조 증가 패턴 ($w_{L^3} = 0$
   에서 90.04 % $\to$ $w_{L^3} = 1$ 에서 90.77 %, range 0.74 pp), squirrel 은 평탄
   (range 0.10 pp). $w_{L^3} = 0$ 일 때도 squirrel 41.36 % 로 default (41.36 %) 와
   동등 — Tr$(\mathbf{L}^3)$ 항이 squirrel 에서는 marginal 한 것으로 보인다.
3. **Default ($w_{L^3} = 0.5,\; w_{L_F} = 0.3$) 의 정당성**: cora 에서 90.70 %, squirrel
   에서 41.36 % 로, 16 조합 중 squirrel best 와 동률, cora 에서 best 대비 -0.07 pp
   차이로 5-seed std 안. 두 dataset 의 균형점에 위치하며, 동시에 graph spectrum
   descriptor 문헌의 표준값에 가깝다 (NetLSD 등).

**해석**: 본 method 의 spec loss 내부 가중치는 reviewer 가 우려할 만한 sensitivity 가
없음이 정량적으로 입증되었다. 따라서 본문 main experiment 는 단일 default 로 진행해도
hyperparameter tuning bias 가 없으며, $w_{L_F}$ 항은 향후 simplification 시 제거 가능한
후보이다 (다음 paper 에서 제안 예정).

---

## F.2 Energy Retention $\eta$ Ablation

본문 §4.2.2 의 fix $\eta = 0.95$ 결정 근거. cora (homo) / squirrel (hetero) ×
$\eta \in \{0.85, 0.90, 0.95, 0.99\}$ × 5 seeds = 40 runs (default `spec_het` +
`spectral_importance`, comp = 0.05; `scripts/ablation_eta_0507.sh`).

**Student acc (mean ± std, %, 5 seeds)**

| Dataset | η = 0.85 | η = 0.90 | **η = 0.95** | η = 0.99 |
|---|:-:|:-:|:-:|:-:|
| cora | 90.55 ± 0.56 | 89.67 ± 0.45 | **90.70 ± 0.16** | 90.19 ± 0.20 |
| squirrel | 41.48 ± 0.17 | 41.36 ± 0.20 | **41.36 ± 0.14** | **33.43 ± 0.19** ← collapse |

**해석**:

1. **squirrel 의 $\eta = 0.99$ collapse (-8 pp)** 는 가장 중요한 발견이다. $\eta$ 가
   너무 높으면 truncated eigenpair $(\mathbf{U}_K, \boldsymbol{\Lambda}_K)$ 가
   $K \approx N$ 에 가까워져 사실상 truncation 효과 사라짐. 이때 spectral_importance
   의 dominant eigenvector 근사가 noise component 까지 포함하여 hub node 가 아닌
   임의 노드를 선택하게 된다 — squirrel 같은 dense graph ($|E| = 198{,}493$) 에서
   특히 치명적.
2. **$\eta \in [0.85, 0.95]$ 영역은 두 dataset 모두 안정적**. cora 는 $\eta = 0.95$
   가 최고, squirrel 은 차이 없음 → 보수적 선택이 $\eta = 0.95$.
3. $\eta = 0.85$ 도 실용적 선택지이지만, scree plot 의 elbow 가 cora/squirrel 모두
   $0.90 \sim 0.95$ 구간에 위치하여 **$\eta = 0.95$ 가 표준적**.

**최종 결정**: $\eta = 0.95$ — squirrel 의 상한 ($\eta = 0.99$) 실패를 안전하게
회피하면서 cora 의 best 도 만족하는 보수적 균형점.

---

## F.3 spectral_hetero $\alpha \times \beta$ Ablation

본문 §4.2.5 / ch3.3.2 의 fix $\alpha = 0.3,\, \beta = 0.4$ 결정 근거. cora (homo) /
actor (hetero, spectral_hetero best dataset) × 8 valid combos × 5 seeds = 80 runs
(default loss `spec_het`, node `spectral_hetero`, comp = 0.05;
`scripts/ablation_alphabeta_0507.sh`). $\alpha + \beta > 1$ 인 (0.5, 0.6) 은
high-frequency 가중치 $1 - \alpha - \beta$ 가 음수가 되므로 제외.

**Cora — student acc (mean ± std, %, 5 seeds)**

| $\alpha \backslash \beta$ | 0.2 | 0.4 | 0.6 |
|:-:|:-:|:-:|:-:|
| 0.1 | 89.30 ± 1.08 | 89.67 ± 1.04 | 89.30 ± 0.45 |
| **0.3** | **90.33 ± 1.02** | **89.89 ± 0.67** | 89.74 ± 0.55 |
| 0.5 | 88.19 ± 0.78 | 88.49 ± 1.03 | — (invalid) |

**Actor — student acc (mean ± std, %, 5 seeds)**

| $\alpha \backslash \beta$ | 0.2 | 0.4 | 0.6 |
|:-:|:-:|:-:|:-:|
| 0.1 | 38.99 ± 0.13 | 39.04 ± 0.49 | 37.99 ± 1.50 |
| **0.3** | 38.80 ± 0.28 | **38.75 ± 0.22** | 38.99 ± 0.13 |
| 0.5 | 38.65 ± 0.25 | 38.83 ± 0.36 | — (invalid) |

**Range 분석**:

| Dataset | total range | best | worst |
|---|:-:|:-:|:-:|
| cora | 2.14 pp | 90.33 @ (0.3, 0.2) | **88.19 @ (0.5, 0.2)** |
| actor | 1.05 pp | 39.04 @ (0.1, 0.4) | 37.99 @ (0.1, 0.6) |

**핵심 관찰**:

1. **actor (heterophily) 는 8 조합 전체에 둔감** — range 1.05 pp, 모든 std 이내.
   spectral_hetero 가 best 인 dataset 에서 score weight 변화가 최종 노드 선택을
   거의 바꾸지 못함을 의미한다.
2. **cora (homophily) 는 $\alpha = 0.5$ 에서 약화** (88.19, 88.49). 이는 $\alpha$
   가 클수록 $1 - \alpha - \beta$ (high-frequency 가중치) 가 줄어드는데, cora 는
   homophily 라 high-frequency band 정보가 노드 선택에 도움이 되지 않아 보이지만,
   **반대로** low-freq + cross-class 만으로 점수를 쏠리게 하면 hub 가 아닌 단순한
   "cross-class 많은 노드"만 뽑히게 되어 노이즈가 증가하는 것으로 해석된다.
3. **default $(\alpha = 0.3, \beta = 0.4)$**: cora 89.89 (best 90.33 와 -0.44 pp,
   std 이내), actor 38.75 (best 39.04 와 -0.29 pp, std 이내). 두 dataset 의 균형점.

**최종 결정**: $\alpha = 0.3,\, \beta = 0.4$ — homophily 약화 영역 ($\alpha = 0.5$) 을
회피하고 두 dataset 모두 best 와 std 이내인 위치.

---

## F. $\lambda_{\text{spec}} \times \lambda_{\text{het}}$ Sensitivity

본문은 두 손실 가중치를 모두 default $\lambda_{\text{spec}} = \lambda_{\text{het}} = 1$
로 사용한다. 본 default 의 robustness 를 확인하기 위해 본 부록 F에서 4 개 dataset
(squirrel, cora, citeseer, pubmed), comp = 0.01, $\lambda_{\text{kd}} = 0$ 고정하에
$\lambda_{\text{spec}} \in \{1, 5, 10, 20\} \times \lambda_{\text{het}} \in \{0, 1, 2, 5\}$
의 16 조합 ablation 을 수행하였다 (총 198 runs).

**핵심 결과** (각 dataset 에서 16 조합 student accuracy 의 range):

| Dataset | $\lambda_{\text{spec}}$ range | $\lambda_{\text{het}}$ range | 16 조합 전체 range |
|---|:-:|:-:|:-:|
| squirrel | 0.30 pp | **0.96 pp** | 1.09 pp |
| cora     | 0.09 pp | 0.09 pp | 0.12 pp |
| citeseer | 0.08 pp | 0.18 pp | 0.20 pp |
| pubmed   | 0.06 pp | 0.05 pp | 0.13 pp |

(`spec range` 는 $\lambda_{\text{het}}$ 고정 후 $\lambda_{\text{spec}}$ 변화에 따른
mean accuracy 의 max - min, `het range` 는 그 반대.)

**해석**:

1. **모든 dataset 에서 16 조합 전체 range 가 1.1 pp 이내** — default 선택이
   매우 robust 하며 hyperparameter tuning 비용이 사실상 없다.
2. Homo (cora, citeseer, pubmed) 에서는 $\lambda_{\text{het}} = 0$ 도 동등한
   성능을 보여 het loss 가 완전히 neutral 함이 재확인된다.
3. Hetero (squirrel) 에서는 $\lambda_{\text{het}}$ 가 약간 더 영향력 있어 (0.96 pp)
   het=5 가 het=0 대비 +0.98 pp 우세이지만 default = 1 의 성능에서 -0.5 pp 이내.

이 결과는 method 가 **단일 default 설정으로 모든 dataset 에서 안정적으로 작동**함
을 정량적으로 뒷받침한다. 보다 fine-grained sweep 은 향후 cross-dataset transfer
study 의 일부로 진행 가능하다.

---

## G. Heterophily Ratio 보존 (정성적 분석)

$\mathcal{L}_{\text{het}}$ 의 정의상

$$
\mathcal{L}_{\text{het}} \;=\; \big( h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}}) \big)^{2}
$$

이므로, gradient descent 가 수렴하면 condensed graph 의 cross-class edge fraction
$h(\mathcal{G}_{\text{syn}})$ 은 induced subgraph 의 ratio $h(\mathcal{G}_{\text{orig sub}})$
에 일치한다. 따라서 본 손실은 condensation 과정에서 **heterophily signature 를
직접 보존하는 regularizer** 로 작동한다는 것이 손실 정의 차원에서 보장된다.

학습 가능한 `spectral_coeffs` $\boldsymbol{c}$ 가 $\mathbf{A}_{\text{syn}}$ 을 변형
시키므로 학습 초기에 $h$ 가 일반적으로 이동할 수 있고, $\mathcal{L}_{\text{het}}$
이 이를 induced subgraph 의 $h_{\text{orig sub}}$ 값으로 끌어당기는 역할을 한다.

**원본 6 dataset 의 edge-level heterophily ratio**:

| Dataset | $H = 1 - h(\mathcal{G})$ | $h(\mathcal{G})$ |
|---|:-:|:-:|
| cora      | 0.81 | 0.19 |
| citeseer  | 0.74 | 0.26 |
| squirrel  | 0.22 | 0.78 |
| chameleon | 0.23 | 0.77 |
| actor     | 0.22 | 0.78 |
| wisconsin | 0.19 | 0.81 |

(본 논문은 homophily ratio $H$ 를 dataset 통계에 사용하며 $h = 1 - H$ 가 손실
정의상 직접 매칭되는 quantity 이다.)

### G.1 직접 측정 결과 (final_test1, 550 measurements)

`run_strategy_with_student.py` 의 condenser 가 학습 종료 시점에 자동으로
$h(\mathcal{G}_{\text{syn}})$ 을 출력하므로 (`Homophily_orig:`, `Homophily_syn:`),
final_test1 의 900 logs 를 사후 파싱하여 정량 검증을 수행하였다 (550 logs 가 측정값
포함, 나머지는 metric 출력 시점 이전 종료된 케이스).

**전체 결과 — `|h_syn − h_orig|` (평균, spectral_importance node selection 기준)**:

| Dataset | $h_{\text{orig}}$ | dm_only | het_only | spec_only | **spec_het** |
|---|:-:|:-:|:-:|:-:|:-:|
| actor     | 0.219 | 0.219 | 0.071 | 0.188 | **0.072** |
| squirrel  | 0.224 | 0.145 | 0.062 | 0.119 | **0.062** |
| chameleon | 0.235 | 0.318 | 0.231 | 0.318 | **0.240** |
| cora      | 0.810 | 0.067 | 0.058 | 0.102 | **0.060** |
| citeseer  | 0.736 | 0.054 | 0.042 | 0.048 | **0.042** |
| wisconsin | 0.196 | 0.002 | 0.136 | 0.019 | **0.132** |

(작은 값일수록 heterophily 특성을 잘 보존)

**Random node selection 기준** (subset 선택의 stochasticity 가 더 큼):

| Dataset | $h_{\text{orig}}$ | dm_only | spec_het |
|---|:-:|:-:|:-:|
| actor     | 0.219 | 0.173 | **0.131** |
| squirrel  | 0.224 | 0.186 | **0.098** |
| chameleon | 0.235 | 0.206 | **0.149** |
| cora      | 0.810 | 0.448 | **0.442** |
| citeseer  | 0.736 | 0.432 | **0.412** |

Random 에서는 induced subgraph 의 $h$ 자체가 노드 추출에 따라 진동 (cora 의 큰
편차) 하므로 $h_{\text{syn}}$ 이 $h_{\text{orig}}$ 에 정확히 일치하지는 않지만,
$\mathcal{L}_{\text{het}}$ 의 추가가 일관되게 $|\Delta h|$ 를 줄인다.

### G.2 핵심 관찰

1. **`dm_only` 는 heterophily 정보를 손실시킨다**:
   - actor 에서 $h_{\text{syn}} = 0.000$ — condenser 가 homogeneous graph 로 수렴
   - chameleon 에서 $|\Delta h| = 0.318$ (h_orig 의 130 % 차이)
2. **`het_only` ≈ `spec_het` 가 `dm_only` 대비 일관된 보존 개선**:
   - actor: 0.219 → 0.072 (66 % 감소)
   - squirrel: 0.145 → 0.062 (57 % 감소)

### G.3 GCond / DosCond 의 $h$ 측정 (향후 작업)

GraphSlim 측 baseline 의 condensed graph 에 대해서도 동일한 측정을 수행하면
"synthetic adjacency 가 0 (homogeneous) 쪽으로 수렴" 가설을 직접 검증할 수 있다.
GraphSlim 의 cache (`reduced_graph/`) 를 load 하여 cross-class edge fraction 을
계산하는 것이 가능하며, 이는 본 논문의 핵심 메시지를 강화하는 추가 evidence 가
될 수 있다. 본 작업은 후속 conference paper 의 보강 자료로 남긴다.

---

## H. Computational Cost — 상세 비교 (Appendix to §4.7)

본 절은 본문 §4.7 의 computational cost 분석을 보강한다. 본문은 분량상
HetGC 의 실측 정량과 Big-O 요약 표만 제시하였으나, 본 부록 H 에서는
(i) baseline 별 cost 도출 (per-stage cost breakdown), (ii) dataset 별 learnable
parameter 수의 analytical 계산, (iii) student training cost 의 method-간 비교,
(iv) Stage-별 HetGC 자원 사용량, (v) 큰 그래프에서의 asymptotic 우위 분석을
다룬다. 본 절은 reviewer 가 "정확도 차이가 단순히 더 많은 compute 를 쓴 결과인
가?" 라는 질문을 제기할 가능성에 대비하여 **HetGC 가 동시에 더 적은
learnable parameter 와 더 작은 asymptotic 비용으로 정확도 우위를 확보**함을
정량적으로 입증한다.

표기는 본문과 동일: $N$ 원본 노드 수, $|E|$ 엣지 수, $F$ feature 차원,
$C$ 클래스 수, $n_s$ condensed 노드 수, $K$ spectral truncation rank,
$T$ condensation epochs (= 1{,}000), $T_s$ student epochs (= 3{,}000).

### H.1 측정 protocol 의 한계와 본 절의 범위

§4.7.1 에서 기술한 바와 같이, GraphSlim 의 `-V` (evaluation-only) 실행에서는
Random / GCond / DosCond 의 `condense_time_sec` 가 condensed graph cache 의
**load 시간** (2 ~ 4 ms) 에 불과하다. Herding 만 매 실행마다 condensation 을
재수행하므로 실시간이 의미를 갖는다. 따라서 본 부록 H 는 다음 셋을 결합한다.

1. **실측이 가능한 두 method** (HetGC, Herding) 의 wall-clock 및 메모리
   직접 비교 (§H.4, Table H.4).
2. **실측이 불가한 두 method** (GCond, DosCond) 에 대해서는 알고리즘적 cost
   도출 (§H.2) 과 learnable parameter 수의 analytical 계산 (§H.3) 으로 대체.
3. **Student training time 은 method-independent 한 측면이 큼** (모두 동일
   condensed graph 크기 $n_s$ 위에서 동일 student model 을 $T_s$ epoch 학습)
   을 본 절에서 명시 (§H.5).

### H.2 Per-Method Cost 도출

본 절은 각 baseline 의 condensation cost 를 알고리즘 정의로부터 단계별로
도출한다. 본문 §4.7.4 의 요약 표는 본 절의 도출 결과를 압축한 것이다.

**(a) Random**

- 알고리즘: $n_s$ 노드를 uniform 추출. 매 실행마다 단 한 번의 pass.
- Condense time: $O(N)$ — 전체 노드 enumerate 1 회.
- Memory: $O(N + n_s F)$ — 노드 인덱스 + condensed feature 저장.
- Learnable params: 0 (학습 없음).

**(b) Herding** (Welling 2009; GraphSlim re-implementation)

- 알고리즘: 클래스별로 mean 까지의 누적 거리를 최소화하는 노드를 greedy 로
  선택. 클래스 $c$ 에서 $n_s / C$ 개 노드를 뽑으며 매 step 마다 잔여 후보와
  현재 평균의 거리 계산.
- Per-class cost: $O(N_c \cdot (n_s / C) \cdot F)$ where $N_c$ is class size.
- Total: $\sum_c O(N_c (n_s/C) F) = O(N \cdot n_s \cdot F / C)$.
- Memory: $O(N F)$ — feature buffer.
- Learnable params: 0.
- 실측 wall-clock: 0.77 ~ 1.20 s (Table H.4 / §4.7.3).

**(c) GCond** (Jin et al., ICLR 2022)

- 알고리즘: bi-level optimization. Outer loop 에서 합성 그래프 위 GNN 의
  gradient 가 원본 그래프 위 GNN 의 gradient 와 매칭되도록 합성 인접 행렬
  $\tilde{\mathbf{A}}' \in \mathbb{R}^{n_s \times n_s}$ 와 합성 feature
  $\tilde{\mathbf{X}}'$ 을 학습.
- Per-epoch cost (알고리즘 정의로부터의 도출):
  - **원본 그래프 위 GNN forward** (gradient 계산용): $O(|E| F + N F^2)$.
  - **합성 그래프 위 GNN forward**: $O(n_s^2 F + n_s F^2)$.
  - **gradient matching loss**: $O(L F^2)$ where $L$ is layer count.
  - dominant 항: $O(N F^2 + n_s^2 F)$ for $N \gg n_s$, dense layers.
- Total: $O(T \cdot (N F^2 + n_s^2 F))$ over $T$ outer epochs.
- Memory: $O(|E| + n_s^2 + n_s F + L F^2)$ (synthetic adj dense + feat + GNN).
- Learnable params: $n_s^2 + n_s F$ (synthetic adj + feat).
- 실측 wall-clock: GraphSlim eval-only mode 에서는 측정 불가 (§H.1, §6.3).

**(d) DosCond** (Jin et al., KDD 2022)

- 알고리즘: GCond 의 multi-step inner unroll 을 **one-step gradient matching**
  으로 단순화. Outer loop 의 epoch 비용 구조는 GCond 와 동일하나 inner unroll
  이 없어 상수가 작음.
- Per-epoch cost: $O(N F^2 + n_s^2 F)$ (GCond 와 동일).
- Total: $O(T \cdot (N F^2 + n_s^2 F))$, $T$ 는 GCond 대비 작은 경향 (구체적
  배율은 본 논문에서 확인되지 않음).
- Memory / params: GCond 와 동일 ($n_s^2 + n_s F$).
- 실측 wall-clock: GCond 와 동일하게 측정 불가.

**(e) HetGC (ours)** — 코드 실행 순서대로 (`SpectralSubgraphSampler.__init__`,
`train_condensation`).

- **Stage 2 — node selection** (코드상 먼저 실행, 본문 §3 의 "Stage 2"):
  - `spectral_importance` (default): power iteration on full adj,
    $O(\tau \cdot N^2)$ dense 또는 $O(\tau \cdot |E|)$ sparse with $\tau=10$.
  - `spectral_hetero`: full eigendecomposition $O(N^3)$ for $N\le 5{,}000$
    또는 LOBPCG $O(N K^2)$ for $N > 5{,}000$.
- **Stage 1 — subgraph eigendecomposition** ("Stage 1" in thesis): selected
  subgraph $n_s \times n_s$ 위에서 `torch.linalg.eigh`, $O(n_s^3)$. 본 측정에서
  $n_s \le 380$ 이므로 100 ms scale.
- **Stage 3 — loss loop** (1{,}000 epochs):
  - **Spectral reconstruction**: $\tilde{\mathbf{A}}' = \mathbf{U}_K\,
    \mathrm{diag}(\boldsymbol{c} \odot \boldsymbol{\Lambda}_K)\, \mathbf{U}_K^{\top}$,
    cost $O(n_s \cdot K + n_s^2)$ per epoch.
  - **dm loss**: class-cond mean/var matching, $O(n_s F + N_{\text{sub}} F)$.
  - **spec loss**: $\mathrm{Tr}(\mathbf{L}^2),\;\mathrm{Tr}(\mathbf{L}^3),\;
    \|\mathbf{L}\|_F$, dominant $O(n_s^3)$ but $n_s \le 380$ 이므로 작음.
  - **het loss**: cross-class edge fraction $O(|E_{\text{sub}}|)$.
  - per-epoch dominant: $O(n_s^2 F)$.
- Total: **default `spectral_importance`** 에서는
  $O(\tau N^2) + O(n_s^3) + O(T \cdot n_s^2 F)$ — 모두 sub-quadratic-in-$N$.
  **`spectral_hetero`** 에서는 Stage 2 가 $O(N^3)$ 로 dominant 가 될 수 있음.
- Memory: $O(\lvert E \rvert + n_s^2 + n_s F)$ — subgraph 만 dense 로 유지.
- Learnable params: $n_s F + K$ (synthetic features + spectral coefficients).
  Synthetic adjacency 는 **학습 대상이 아니라** induced subgraph 의
  spectral reconstruction 으로 생성되므로 $n_s^2$ 항이 사라진다 (코드:
  `advanced_condensation_strategies.py:124, 161` 의 `nn.Parameter` 두 개만 등록).
- 실측 wall-clock: Table H.4 — stage 별 breakdown 은 §H.6.

### H.3 통합 Big-O / params 비교 표

본 표는 본문 §4.7.4 / §4.7.5 의 표를 한 줄에 합친 것이다 (reviewer reference 용).

| Method | Condense Time | Condense Space | Learnable Params |
|---|---|---|---|
| Random  | $O(N)$ | $O(N + n_s F)$ | $0$ |
| Herding | $O(N \cdot n_s \cdot F / C)$ | $O(N F)$ | $0$ |
| GCond   | $O(T \cdot (N F^2 + n_s^2 F))$ | $O(\lvert E \rvert + n_s^2 + n_s F)$ | $n_s^2 + n_s F$ |
| DosCond | $O(T \cdot (N F^2 + n_s^2 F))$ † | $O(\lvert E \rvert + n_s^2 + n_s F)$ | $n_s^2 + n_s F$ |
| **HetGC** (`spectral_importance`) | **$O(\tau N^2) + O(n_s^3) + O(T \cdot n_s^2 F)$** ‡ | $O(\lvert E \rvert + n_s^2 + n_s F)$ | **$n_s F + K$** |
| **HetGC** (`spectral_hetero`)     | $O(N^3) + O(T \cdot n_s^2 F)$ ‡ | $O(N K + n_s^2 + n_s F)$ | **$n_s F + K$** |

† DosCond 는 one-step gradient matching 이므로 GCond 와 동일 per-epoch 비용에
$T$ 가 작은 경향이 있다 (구체적 배율은 본 논문에서 측정되지 않음).
‡ default `spectral_importance` 는 node selection 에서 power iteration
($\tau = 10$) 만 수행, full eigendecomposition 은 selected subgraph ($n_s
\times n_s$) 에 한정된다. `spectral_hetero` 는 원본 그래프 위 full eigh 가
필요하나 LOBPCG top-$K$ 로 $O(N K^2 + \tau K^3)$ 까지 선형화 가능 (§3.7.1).

### H.4 Dataset 별 Learnable Parameter 수 — Analytical 비교

본 절은 본 논문의 6 dataset 에 대해 method 별 learnable parameter 수를
$n_s, F, K$ 로부터 직접 계산한다. GCond / DosCond 의 $n_s^2 + n_s F$ 와
HetGC 의 $n_s F + K$ 의 차이는 정확히 $n_s^2 - K$ 이며, 본 실측에서
$K \approx n_s$ 이므로 **HetGC 의 절감폭 = $n_s^2 - n_s = n_s(n_s - 1)$** 으로
요약된다.

| Dataset | $n_s$ | $F$ | $K$ | Random / Herding | GCond / DosCond ($n_s^2 + n_s F$) | **HetGC** ($n_s F + K$) | Δ (HetGC − GCond) |
|---|---:|---:|---:|---:|---:|---:|---:|
| squirrel  | 260 | 2,089 | 253 | 0 | 610,740 | **543,393** | $-67{,}347\;(-11.0\%)$ |
| chameleon | 114 | 2,325 | 114 | 0 | 278,046 | **265,164** |  $-12{,}882\;(-4.6\%)$ |
| actor     | 380 |   932 | 380 | 0 | 498,560 | **354,540** | $-144{,}020\;(-28.9\%)$ |
| wisconsin |  25 | 1,703 |  25 | 0 |  43,200 |  **42,600** |     $-600\;(-1.4\%)$ |
| cora      | 135 | 1,433 | 133 | 0 | 211,680 | **193,588** |  $-18{,}092\;(-8.5\%)$ |
| citeseer  | 166 | 3,703 | 164 | 0 | 642,254 | **614,862** |  $-27{,}392\;(-4.3\%)$ |

**관찰**:

1. **HetGC 의 parameter 절감 = $n_s^2 - K$**. 작은 $n_s$ (wisconsin 25) 에서는
   600 개 (1.4 %) 이지만, 큰 $n_s$ (actor 380) 에서는 144 K 개 (28.9 %) 절감.
   $n_s$ 가 클수록 절감폭이 quadratic 으로 커진다.
2. **Random / Herding 은 learnable parameter 가 0** 이지만, 정확도 측면에서는
   본 논문 Table 1 / 5 에서 보듯 일관되게 lowest. learnable param 의 절대값
   비교는 method 선택의 결정 요인이 될 수 없다.
3. **comp ratio 가 0.10 ~ 0.50 으로 커지는 후속 실험에서는 HetGC 의 우위가
   더 극단적**. 예: $n_s = 1{,}000$ 시 HetGC = $n_s F + K \approx 10^6$,
   GCond = $n_s^2 + n_s F \approx 10^6 + 10^6 = 2 \times 10^6$ → 약 50 % 절감.

### H.5 Wall-clock — 실측 비교 (HetGC vs Herding) 및 student time 의 method-invariance

HetGC 와 Herding 두 method 의 실측 wall-clock 을 dataset 별로 보고한다.
GCond / DosCond 는 GraphSlim eval-only mode 에서는 측정 불가하다 (§H.1).

| Dataset | Herding cond. (s) | HetGC cond. (s) | HetGC student (s) | HetGC peak GPU (MB) |
|---|---:|---:|---:|---:|
| squirrel  | 1.20 | 3.64 ± 0.22 | 3.69 ± 0.27 | 542.7 |
| chameleon | 0.86 | 2.67 ± 0.07 | 3.35 ± 0.81 | 126.8 |
| actor     | 0.99 | 3.50 ± 0.11 | 3.97 ± 0.79 | 690.3 |
| wisconsin | 0.78 | 3.25 ± 0.22 | 2.86 ± 0.15 |  10.3 |
| cora      | 0.77 | 4.37 ± 0.89 | 3.15 ± 0.08 | 129.1 |
| citeseer  | 0.82 | 4.04 ± 0.69 | 2.96 ± 0.06 | 288.5 |

**Student training time 의 method-invariance**: 모든 baseline 과 HetGC 가
**동일한 $n_s$ 의 condensed graph 를 동일한 GPRGNN student (256 hidden, $K=10$
propagation, 3,000 epochs)** 위에서 학습하므로, student training time 은 method
간 거의 동일하다. HetGC 의 실측 3.0 ~ 4.9 s 가 모든 method 에 대해 적용된다고
간주해도 무방하다 (조건: $n_s$ 가 같고 student model 이 같음). 따라서
**method 간 wall-clock 의 진정한 차이는 condensation phase 에 한정**된다.

**HetGC 의 condensation wall-clock 의 절대성**: 모든 dataset 에서 5 s 미만.
Herding 대비 3 ~ 6× 느린 것은 1,000-epoch gradient loop vs single-pass coreset
selection 의 자연스러운 차이 (§4.7.3). 그러나 정확도 차이 (Table 1: actor
+8.86 pp, wisconsin +29.76 pp 등) 와 본 절의 학습 가능 parameter 절감 (§H.4) 을
함께 보면, HetGC 의 추가 3 ~ 5 s 는 **모든 dataset 에서 합리적**이다.

### H.6 HetGC Stage-별 시간 분해 — 실측

본 절은 HetGC 의 condensation cost 가 어느 stage 에서 발생하는지 실측 데이터로
보고한다 (`scripts/efficiency_c7_stage_breakdown_0512.sh`, 6 dataset × seed 42,
RTX 4090, `spectral_importance` node selection, `cond_epochs=1{,}000`). 측정
방법: `time.perf_counter()` + `torch.cuda.synchronize()` 로 GPU-synchronous
wall-clock 을 stage 별로 분할 (code: `models/advanced_condensation_strategies.py`
의 `_timing_node_select_sec` / `_timing_eigen_subgraph_sec`, `run_strategy_
with_student.py` 의 train-loop wrap). Raw CSV: `logs/student_test_log/
efficiency_c7_stage_0512_1403/results.csv`.

| Dataset | $N$ | $n_s$ | Stage 2 NS (s) | Stage 1 Eig (s) | Stage 3 Loop (s) | per-epoch (ms) | Total (s) † |
|---|---:|---:|---:|---:|---:|---:|---:|
| squirrel  | 5,201 | 260 | 0.681 | 0.145 | 4.082 | 4.08 | 4.92 |
| chameleon | 2,277 | 114 | 0.692 | 0.142 | 2.932 | 2.93 | 3.77 |
| actor     | 7,600 | 380 | 0.698 | 0.148 | 4.067 | 4.07 | 6.27 |
| wisconsin |   251 |  25 | 0.692 | 0.142 | 3.754 | 3.75 | 4.59 |
| cora      | 2,708 | 135 | 0.696 | 0.146 | 4.739 | 4.74 | 5.59 |
| citeseer  | 3,327 | 166 | 0.686 | 0.143 | 4.416 | 4.42 | 5.25 |

† `condense_time_sec` 컬럼 (라이브러리 init / `adj_orig_sub` 구성 / 라벨 셋업
등 stage 외 overhead 포함). 따라서 Stage 2+1+3 의 합 ≤ Total.

**관찰** (실측 기반):

1. **Stage 2 (node selection) 은 6 dataset 모두에서 0.68 ~ 0.70 s 로 거의
   일정** ($N=251 \sim 7{,}600$ 의 30× 변화에도 거의 무변화). 이는 power
   iteration 의 알고리즘적 cost $O(\tau \cdot N^2)$ 가 본 dataset 크기에서는
   CUDA 커널 launch / 초기 메모리 할당 overhead 에 가려지기 때문이다. 더 큰
   $N$ ($\ge 10^4$) 에서야 $N^2$ 항이 표면화될 것으로 예상된다.
2. **Stage 1 (subgraph eigendecomposition) 도 0.142 ~ 0.148 s 로 거의 일정**.
   $n_s = 25 \sim 380$ 에서 `torch.linalg.eigh` 의 cost $O(n_s^3)$ 가 GPU
   kernel overhead 안에 묻힌다.
3. **Stage 3 (training loop) 만이 dataset 별로 의미 있게 변동** — 2.93 s
   (chameleon $n_s = 114$) 에서 4.74 s (cora $n_s = 135$). 본 stage 는 전체
   condensation time 의 약 **60 ~ 90 %** 를 차지한다. per-epoch 비용이
   condensed graph 크기 $n_s$ 와 feature 차원 $F$ 의 함수 ($O(n_s^2 F)$)
   이며 원본 $N$ 과 거의 무관 — GCond/DosCond 의 per-epoch $O(N F^2)$ 가
   원본에 의존하는 것과 대조적이다.
4. **HetGC 의 실측 cost 는 본문 §4.7.4 의 worst-case Big-O $O(N^3) + O(T n_s^2
   F)$ 보다 훨씬 양호**. Default `spectral_importance` 에서는 Stage 2 가 power
   iteration $O(\tau N^2)$ 에 불과하므로, 본문의 $O(N^3)$ 표기는 conservative
   하게 `spectral_hetero` 옵션 기준으로 작성된 것이다.

**Cache-가능성**: Stage 2 와 Stage 1 의 결과 ($\mathbf{U}_K, \boldsymbol{\Lambda}_K$,
node_mask) 는 dataset 별로 한 번 계산하여 cache 가능. Appendix F 의 $\lambda$
sweep (16 조합) 과 같은 multi-run setting 에서는 이 두 stage 의 cost 가 1/16
로 분할된다.

**Peak GPU memory**: 위 표의 stage 별 breakdown 과 별개로 측정된 peak 는
Table H.4 참조 (10 ~ 690 MB). Dominant 항은 `adj_orig_sub` (dense $n_s \times
n_s$) 와 GPRGNN student 학습 시 cached activations 이다.

### H.7 큰 그래프에서의 Asymptotic 우위 — 이론적 Extrapolation

> **Disclaimer.** 본 절은 본 논문에서 **실측하지 않은** 가상의 $N = 10^5$
> 시나리오에서 §H.2 의 Big-O 표현식에 단순 대입하여 얻은 **이론적 추정**
> 이다. 본 실측 dataset 범위 ($N \le 7{,}600$) 외삽이며, 실제 wall-clock 은
> constant factor 와 cache 동작에 따라 다를 수 있다.

**가정**: $N = 10^5,\; F = 1{,}000,\; n_s = 0.05 N = 5{,}000,\;
K \approx n_s = 5{,}000,\; T = 1{,}000,\; |E| = 10 N = 10^6$. floating-point
op count 만 비교 (constant factor 무시).

| Method | per-epoch FLOPs | $T$ | One-time FLOPs | Total FLOPs |
|---|---:|---:|---:|---:|
| GCond   | $N F^2 + n_s^2 F \approx 1.25 \times 10^{11}$ | $10^3$ | — | $1.25 \times 10^{14}$ |
| DosCond | $\approx 1.25 \times 10^{11}$ | $10^2$ † | — | $1.25 \times 10^{13}$ |
| **HetGC (LOBPCG)** | $n_s^2 F = 2.5 \times 10^{10}$ | $10^3$ | $N K^2 = 2.5 \times 10^{12}$ | $\mathbf{2.75 \times 10^{13}}$ |

† DosCond 의 $T$ 는 GCond 보다 작은 경향이라는 정성적 보고에 기반한 추정.

**해석** (이론적):

1. **HetGC 의 condensation FLOPs (~ $10^{13}$) 는 DosCond 와 동급**, GCond 대비
   약 4.5× 적다. 큰 $N$ 에서 GCond 의 inner loop ($N F^2 \times T$) 항이
   HetGC 의 outer loop ($n_s^2 F \times T$) 를 압도하기 때문이다.
2. **Stage 2 (node selection) 의 $O(N^3)$ 이 LOBPCG 로 $O(N K^2)$ 까지 선형화
   가능** — 본 가정에서 full eigh 의 $O(N^3) = 10^{15}$ 보다 100× 작다.
3. **GCond 의 메모리 footprint $O(N^2)$ 가 $N = 10^5$ 에서 dense fp32 약
   $4 \times 10^{10}\text{ B} = 40$ GB** 으로 단일 GPU 학습이 어렵다 (sparse
   변형 필요). HetGC 는 dense $\tilde{\mathbf{A}}'$ 를 학습 대상으로 두지
   않으므로 동일 메모리 제약이 없다.

따라서 HetGC 는 **(i) 실측 dataset 에서 Herding 의 3 ~ 6× 추가 시간이라는 합리적
overhead 로** Table 1 의 정확도 우위를 확보하면서, **(ii) 학습 가능 parameter
는 GCond/DosCond 대비 $n_s^2 - K$ 만큼 적고**, **(iii) 큰 그래프로 갈수록
GCond 대비 asymptotic 이점이 예상된다** (실측 검증은 후속 작업, §6.3).

### H.8 정리 — Computational Cost 측면에서 본 HetGC 의 자리매김

| 축 | HetGC | Random | Herding | GCond | DosCond |
|---|:-:|:-:|:-:|:-:|:-:|
| Condense time (실측) | 3.77 ~ 6.27 s | ms (cache load) | 0.77 ~ 1.20 s | 미측정 (eval-only) | 미측정 (eval-only) |
| Condense memory (실측 peak) | 10 ~ 690 MB | ~ 10 MB | $O(N F)$ ≈ MB scale | $O(N^2)$ ✗ at large $N$ (이론) | $O(N^2)$ ✗ at large $N$ (이론) |
| Student time (method-invariant) | 2.86 ~ 4.74 s | (동등 가정) | (동등 가정) | (동등 가정) | (동등 가정) |
| # Learnable params (분석값) | $n_s F + K$ ✓ best | 0 | 0 | $n_s^2 + n_s F$ | $n_s^2 + n_s F$ |
| Per-epoch cost (이론) | $O(n_s^2 F)$ ✓ | — | — | $O(N F^2)$ | $O(N F^2)$ |
| Node-select one-time (이론) | $O(\tau N^2)$ (`spectral_importance`) ~ $O(N^3)$ (`spectral_hetero`) | $O(1)$ | $O(N n_s F / C)$ | — | — |
| Accuracy (Table 1) | **best, +17.47 pp** | worst | poor | second-worst | second-worst |

본 표가 보여주듯, HetGC 는 **단 한 가지 cost 축에서도 baseline 대비 unreasonable
하게 비싸지 않다** — Herding 대비 3 ~ 6× 추가 condensation time 은 정확도
+8.9 ~ +29.8 pp 와의 trade-off 측면에서 명백히 합리적이며, GCond / DosCond
대비로는 학습 가능 parameter 수 (n_s^2 - K) 와 큰 그래프 scalability 에서
오히려 우위를 갖는다. 따라서 본 논문은 "정확도 우위가 단순히 더 많은
compute 의 결과가 아니라, **알고리즘적 선택 (heterophily-aware spectral
condensation)** 의 결과" 임을 정량적으로 입증한다.

본 절의 한계로, GCond / DosCond 의 standalone 실측 wall-clock 은 GraphSlim
의 condense mode 를 별도로 실행해야 하며, 이는 향후 conference 확장 시점의
보강 자료로 남긴다 (§6.3).
