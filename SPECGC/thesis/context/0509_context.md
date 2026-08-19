# HetGC — 0509 작업 Context

**작성일**: 2026-05-09
**선행 자료**: `0427_context.md`, `0428_context.md`, `meeting_file_0501/meeting_0501.md`
**참조 PDF**: `claude_dialogue_0502.pdf`

본 세션은 2026-04-30 교수님 미팅 피드백 (`meeting_0501.md`) 을 기반으로
1. raw_subgraph 언급 완전 제거,
2. unsupported claim 메우기 위한 ablation 실험 신규 실행,
3. Cross-evaluator robustness 확장 (APPNP + ASGC) 을 모두 마무리했다.

---

## 0. 결정된 핵심 제약 (재확인)

1. **raw_subgraph 변형은 논문 본문 / 표 / 부록 어디에도 등장 X** (디펜스 까다로움)
   → ch3.5.4 의 loss combos 표를 4-row 로 (`dm_only`, `het_only`, `spec_only`, `spec_het`),
   ch3.7 algorithm 의 `if mode == 'raw_subgraph'` 분기 제거,
   `build_tables.py` / `build_figures.py` 에 `EXCLUDE_LOSS = {"raw_subgraph"}` 필터.
2. **모든 unsupported claim 은 실측 ablation 으로 backing** (η, α/β, $w_{L^3} \times w_{L_F}$).
3. **4 evaluator (GPRGNN / APPNP / ASGC / GCN) 모두에서 fair-comparison 표 보유**
   — Table 1 / 5 / 8 / 9.

---

## 1. 0509 작업 산출물 정리 (Phase 1 ~ Phase 5)

### Phase 1. raw_subgraph 완전 제거 + Notation 보강 (ch3 / ch4 / ch5 / ch6 / abstract / appendix / en/)

**ch3 notation 보강** (meeting_0501 의 A 항목들):
- A-1: synthetic graph 정의 박아두기 (ch3.1 도입)
- A-2: 노드 = (index, feature, label) triple 명시 (ch3.1.1)
- A-4: $\mathbf{A}[V_s, V_s]$ fancy indexing + boolean mask 풀어쓰기 (ch3.4)
- A-5: $K$ truncation 명시 + $\eta = 0.95$ 의미 (ch3.3.1)
- A-6: $\alpha = 0.3, \beta = 0.4$ fixed constants 명시 (ch3.3.2)
- A-7: $\mathcal{L}_{\text{dm}}$ 직관 한 줄 (ch3.5.1)

**ch3 인용 + 메모리 핑계 삭제** (B 항목):
- B-2: NetLSD / FREDE / Cohen-Steiner / Donnat 인용 (ch3.5.2)
- B-3: 4차 이상 moment 제외 사유 → 메모리 → 선행 연구로 재작성

**raw_subgraph 제거 영향 (numerical re-aggregation)**:

build_tables.py / build_figures.py 에 EXCLUDE_LOSS 필터 추가 후 재실행.

| 지표 | 기존 (raw 포함) | 갱신 (raw 제외) |
|---|:-:|:-:|
| GPRGNN eval mean Δ | +18.61 pp | **+17.47 pp** |
| GPRGNN eval max Δ | +33.53 pp (wisconsin r=0.05) | **+31.18 pp** (동일 cell) |
| GPRGNN eval median Δ | +16.46 pp | +15.73 pp |
| GCN eval mean Δ | -2.95 pp | **-4.33 pp** |
| Wins (GPRGNN / GCN) | 18/18, 4/18 | **18/18, 3/18** |
| Wilcoxon p (GPRGNN) | $3.81 \times 10^{-6}$ | **변화 없음** ($3.81 \times 10^{-6}$) |

→ ch1 / ch4 / ch5 / ch6 / abstract / en/ 의 모든 헤드라인 숫자 일괄 갱신.

### Phase 2. C-7 Computational Cost (§4.7 신설)

기존 §4.6 Efficiency Analysis 가 GraphSlim cache-load time 만 보고 → 정직한
실측으로 전면 재작성.

**코드 변경 (`run_strategy_with_student.py`)**:
- `torch.cuda.reset_peak_memory_stats(args.device)` at run start
- `Peak_GPU_Memory_MB:` + `Condenser_Params:` print at end of summary

**측정 스크립트 + 결과**:

- `scripts/efficiency_c7_0505.sh` — 6 datasets × 3 seeds = 18 runs
- HetGC condense 2.7 ~ 4.4 s, total 6 ~ 7.5 s, peak GPU 10 ~ 690 MB, params 42 K ~ 615 K

**§4.7 6 subsection 작성**:
- 4.7.1 측정 protocol + GraphSlim eval-only 한계 정직 framing
- 4.7.2 HetGC 실측 표
- 4.7.3 Herding (유일한 fair baseline) 비교 — 3.0 ~ 5.7× ratio
- 4.7.4 Big-O complexity (GCond / DosCond 와 분석적 비교)
- 4.7.5 학습 가능 parameter 수 비교 (GCond 대비 $n_s^2$ 적음)
- 4.7.6 정리

**`build_tables.py` table6 갱신**: HetGC 실측 + Herding 만 fair 비교라고 caption.

### Phase 3. C-2 ASGC Evaluator (4번째 evaluator)

**GraphSlim 측 신규 등록**:

- `GraphSlim/graphslim/models/asgc.py` 신규 (BaseGNN 서브클래스, feature-wise filter)
- `GraphSlim/graphslim/models/__init__.py` import 추가
- `GraphSlim/graphslim/config.py` — `eval_model` choice 에 `'ASGC'` 추가

**HetGC 측**: `student_model_type='asgc'` 이미 지원 (sanity check OK, cora 88.93%).

**실험**: `final_test5_*_0506.sh` 작성 → 90 + 360 = 450 runs

**결과 (4-evaluator 통합 비교)**:

| Evaluator | Wins | Mean Δ | $p$-value |
|---|:-:|:-:|:-:|
| GPRGNN | 18/18 | **+17.47 pp** | $3.81 \times 10^{-6}$ |
| APPNP | 16/18 | +9.64 pp | $1.64 \times 10^{-4}$ |
| **ASGC** | **15/18** | **+10.90 pp** | $5.34 \times 10^{-5}$ |
| GCN | 3/18 | -4.33 pp | (열위) |

→ "GCN 이외의 모든 decoupled backbone family 에서 일관된 우위" claim 강화.
→ ch4 §4.6a.4 신설, §4.6a.2 통합 비교 표 4-column 으로 확장.

### Phase 4. Hyperparameter Determination Ablations (§4.2)

교수님 미팅 피드백: "5 parameter 중 3개는 fix, 2개는 sweep 결과 보여줘야".

**B-1: Spec loss 내부 가중치 $w_{L^3} \times w_{L_F}$ ablation** (160 runs):
- argparse `--w_tr3`, `--w_frob` 노출
- `scripts/ablation_b1_spec_weights_0505.sh`
- 16 combos × cora/squirrel × 5 seeds
- **결과: 두 weights 모두 매우 둔감** — cora range 0.74 pp, squirrel 0.10 pp,
  $w_{L_F}$ 변화 contribution 0 (scale-normalization 후)
- §4.2.2 + 부록 §F.1 갱신

**η energy retention ablation** (40 runs):
- argparse `--spectral_energy_retention` 노출 (line 791 hardcode 제거)
- `scripts/ablation_eta_0507.sh`
- η ∈ {0.85, 0.90, 0.95, 0.99} × cora/squirrel × 5 seeds
- **🔴 핵심 발견: squirrel η = 0.99 에서 -8 pp 급락** (33.43% vs 41.4%) — 기존 텍스트의
  "0.85–0.99 전 구간 std 이내" claim 이 잘못이었음. η = 0.99 는 noise 까지 retain →
  spectral compression 효과 무너짐.
- §4.2.2 정직한 결과 + collapse 메커니즘 분석으로 재작성, 부록 §F.2 신설

**spectral_hetero α/β ablation** (80 runs):
- argparse `--spectral_hetero_alpha/beta` 노출, `models/advanced_condensation_strategies.py`
  line 341 hardcode 제거
- `scripts/ablation_alphabeta_0507.sh`
- α ∈ {0.1, 0.3, 0.5} × β ∈ {0.2, 0.4, 0.6} = 8 valid combos × cora/actor × 5 seeds
  (α=0.5, β=0.6 invalid — high-frequency 가중치 음수)
- **결과**: actor 둔감 (range 1.05 pp), cora **α = 0.5 에서 -2 pp 약화** —
  homophily 에서 high-frequency 가중치 부족 → 노이즈 증가
- §4.2.5 신설 + 부록 §F.3 신설, ch3.3.2 단락에 cora/actor sweep 명시

### Phase 5. Tables / Figures 외부화 + summary 4-evaluator 확장

**신규 파일**:
- `thesis/tables/table8_appnp_sensitivity.{md,tex}` (APPNP per-cell, 18 cells)
- `thesis/tables/table9_asgc_sensitivity.{md,tex}` (ASGC per-cell, 동일 구조)
- `thesis/figures/fig5_compression_sweep_appnp.{pdf,png}` (build_figures.py 에 sweep_plot 추가)
- `thesis/figures/fig6_compression_sweep_asgc.{pdf,png}` (동일)

**갱신**:
- `summary_stats.md` — 4 evaluator 통계 + per-dataset 4-column 비교
- `build_tables.py` — `_eval_sensitivity_table()` helper 추출 (table5/8/9 공유),
  `_eval_summary()` + `_section()` helper 로 summary_stats() 4-evaluator 자동화

---

## 2. 본 세션의 코드 변경 요약

### 2.1 `run_strategy_with_student.py`

| 변경 | 위치 | 이유 |
|---|---|---|
| `--w_tr3`, `--w_frob` argparse 추가 | line 781-785 | B-1 ablation |
| `heterophily_spectral_loss(adj_syn, adj_orig_sub, w_tr3=0.5, w_frob=0.3)` 시그니처 수정 | line 213 | 동일 |
| 호출부 `getattr(args, 'w_tr3', 0.5)` 등으로 전달 | line 398 | 동일 |
| `--spectral_energy_retention` argparse + line 791 hardcode 제거 | line 786-789 | η ablation |
| `--spectral_hetero_alpha/beta` argparse | line 790-793 | α/β ablation |
| `torch.cuda.reset_peak_memory_stats()` at run start | line 815 | C-7 |
| `Peak_GPU_Memory_MB:` + `Condenser_Params:` print 추가 | line 991-1009 | C-7 |

### 2.2 `models/advanced_condensation_strategies.py`

- line 341: `alpha = 0.3; beta = 0.4` → `getattr(self.args, 'spectral_hetero_alpha', 0.3)` (α/β ablation)

### 2.3 `GraphSlim/graphslim/`

- `models/asgc.py` 신규 (BaseGNN 서브클래스)
- `models/__init__.py` — `from .asgc import ASGC`
- `config.py` — `eval_model` choice 에 `'ASGC'` 추가

### 2.4 `thesis/scripts/`

| 파일 | 변경 |
|---|---|
| `build_tables.py` | `EXCLUDE_LOSS = {"raw_subgraph"}` 추가, `_eval_sensitivity_table` / `_eval_summary` / `_section` helper 추출, `table5/8/9` + summary 4-eval 확장 |
| `build_figures.py` | EXCLUDE_LOSS 필터, fig5(APPNP) / fig6(ASGC) sweep_plot 호출 추가, fig3 loss_order 4-row 로 |

### 2.5 신규 sh 스크립트 (모두 pyenv myenv 자동 활성화 포함)

- `scripts/ablation_b1_spec_weights_0505.sh` (160 runs)
- `scripts/efficiency_c7_0505.sh` (18 runs)
- `scripts/final_test5_ours_0506.sh` (90 runs)
- `scripts/final_test5_baseline_0506.sh` (360 runs)
- `scripts/ablation_eta_0507.sh` (40 runs)
- `scripts/ablation_alphabeta_0507.sh` (80 runs)

---

## 3. 본 세션의 chapter 갱신 요약

### 3.1 ch3_methodology.md
- §3.1 도입에 synthetic graph 정의 + real subgraph 패러다임 전환 명시
- §3.1.1 노드 triple 정의
- §3.3.1 K truncation 식 + $\eta = 0.95$ 의미
- §3.3.2 α/β fixed constants + sweep 인용 (cora/actor)
- §3.4 fancy indexing / boolean mask 풀어쓰기
- §3.5.1 $\mathcal{L}_{\text{dm}}$ 직관 한 줄
- §3.5.2 spec loss + λ 범위 (Chung 1997) + NetLSD/FREDE/Cohen-Steiner 인용 + 4차 이상 제외 사유 재작성
- §3.5.4 loss combos 4-row (raw_subgraph 제거)
- §3.5 intro 의 raw_subgraph 모드 parenthetical 제거
- §3.7 algorithm 의 bypass branch 제거
- §3.7.1 wall-clock 추정값 → 실측 (2.7~4.4s, total 6~7.5s)

### 3.2 ch4_experiments.md
- §4.1.5 학습 schedule 항목 §4.2 로 이동
- §4.2 Hyperparameter Determination 신설 (4.2.1 ~ 4.2.6)
  - 4.2.2 η + $w_{L^3}, w_{L_F}$ 정직한 ablation 결과
  - 4.2.5 spectral_hetero α/β subsection 신설
  - 4.2.6 전체 실험 규모 표에 ablation 3종 추가
- §4.3.1 / §4.3.6 헤드라인 숫자 (+18.61 → +17.47, max +33.53 → +31.18) 갱신
- §4.4.1 GCN eval (-2.95 → -4.33 pp), §4.4.2 figure 설명 갱신
- §4.5.4 best config 표 갱신 (raw_subgraph row → spec_het/dm_only 등)
- §4.5.5 Heterophily ratio 표에서 raw_subgraph row 제거
- §4.6a 제목 → "APPNP & ASGC Evaluators"
- §4.6a.2 4-evaluator 통합 비교 표
- §4.6a.3 Figure 5 (APPNP sweep) 추가
- §4.6a.4 ASGC subsection 신설 + Figure 6 추가
- §4.6b 4-way → 3-way 비교 (HetGC-raw 제거)
- §4.7 Computational Cost Analysis 신설 (4.7.1 ~ 4.7.6)
- §4.8 Research Questions 답에 4-evaluator 통계 통합

### 3.3 ch5_analysis_discussion.md
- §5.2 evaluator 비교 표 4-row (GPRGNN/APPNP/**ASGC**/GCN)
- 평균 -2.95 → -4.33 pp 일괄 갱신

### 3.4 ch6_conclusion.md
- §6.1.2 cross-evaluator 표 4-row + 총 runs 4,050 으로 갱신
- §6.3 limitation 항목 6 (parameter sensitivity) + 7 (강한 heterophily roman/amazon 한계) 추가
- §6.4.7 strong-hetero adaptive 변형 future work 신설
- §6.4.8 selected node interpretability future work 신설

### 3.5 ch1_introduction.md / en/ch1_introduction_en.md
- §1.4-4 광범위한 실험 → 4 evaluators × 4,050 runs 로 갱신, ASGC 통계 추가
- 헤드라인 숫자 (+17.47 pp, ASGC 15/18) 반영

### 3.6 abstract.md / en/abstract_en.md
- 평균 +17.5 pp, max +31.2 pp 로 갱신

### 3.7 appendix.md
- §F.1 신규 (B-1 표) — $w_{L^3} \times w_{L_F}$ 16-combo grid
- §F.2 신규 (η 표) — squirrel η=0.99 collapse 정직 분석
- §F.3 신규 (α/β 표) — cora α=0.5 약화 정직 분석
- §G.1 raw_subgraph row 제거

---

## 4. 본 세션의 핵심 발견 (논문 방어 강화점)

### 4.1 η 가 너무 높으면 (η ≥ 0.99) collapse — squirrel -8 pp

기존 §4.2.2 의 "0.85–0.99 전 구간 std 이내" claim 이 잘못이었음. squirrel
처럼 dense graph 에서 η = 0.99 는 noise component 까지 retain → spectral_importance
의 dominant eigenvector 근사가 hub 가 아닌 임의 노드 선택 → 학습 신호 손상.

**→ 본 결과는 "η = 0.95 채택" 의 정당성을 강화** (단순한 default 가 아닌 **predictable
failure 회피** 의 결과로 framing). 부록 §F.2 에 정량.

### 4.2 spec loss 내부 가중치 ($w_{L^3}, w_{L_F}$) 매우 둔감

160-run grid 에서 cora range 0.74 pp, squirrel 0.10 pp, $w_{L_F}$ 변화 contribution
사실상 0. → reviewer 가 "왜 $0.5, 0.3$?" 물으면 "어떤 값이든 본질적 차이 없음" 으로
답변 가능. $w_{L_F}$ 항은 향후 simplification 시 제거 가능 후보.

### 4.3 spectral_hetero α/β: actor 둔감, cora 에서 α=0.5 약화

- actor (heterophily): 8 조합 모두 38~39 % 범위 (std 이내)
- cora (homophily): α = 0.5 에서 -2 pp 약화 (high-frequency 가중치 부족)
- **default $(0.3, 0.4)$ 의 정당성**: 두 dataset 모두에서 best 와 std 이내, α=0.5
  cora 약화 영역 회피.

### 4.4 ASGC eval 의 새 evidence

- **15 / 18 wins, +10.90 pp** (Wilcoxon $p = 5.34 \times 10^{-5}$)
- GPRGNN(+17.47) 와 APPNP(+9.64) 사이에 위치 — 같은 방향성
- **squirrel r=0.05/0.10 에서 -1~-2.5 pp 패배** — ASGC 의 학습 자유도가 baseline 의
  GCN-bias 를 일부 보완하면서 격차 감소. 그러나 **r=0.01 에서는 다시 +10.6 pp 우세**
  → 극단 압축에서 본 method 우위 유지.
- "GCN 이외의 모든 decoupled backbone family 에서 일관된 우위" claim 의 robust evidence.

### 4.5 Computational Cost 정직 framing

- HetGC 측정: condense 2.7~4.4 s, total 6~7.5 s, peak GPU 10~690 MB
- Herding 만 실측 비교 가능 (3~6× 느리지만 절대 시간 5 s 미만)
- GCond/DosCond 는 GraphSlim eval-only mode 한계로 wall-clock 비교 불가 → Big-O 로 대체
- HetGC 의 학습 가능 parameter ($n_s F + K$) 가 GCond ($n_s^2 + n_s F$) 대비 $n_s^2$ 적음

---

## 5. 향후 작업으로 남긴 항목

1. **Hetero-large benchmark 측정** — roman-empire, amazon-ratings 같은 strong
   heterophily ($H \le 0.1$) dataset 에서의 실패 패턴 (§6.3-7 limitation 으로만 명시).
2. **Flickr scalability** — Stage 2 의 dense fallback path 제거하여 89 K 노드 그래프
   지원 (§6.4.1 future work).
3. **GCRD 직접 비교** — code 공개 후 동일 setting 에서 실험 (§6.4.3).
4. **Selected node interpretability** — GNNExplainer / SubgraphX 사후 검증 (§6.4.8).
5. **Standalone GraphSlim condense-mode wall-clock** — eval-only 한계 회피 (§4.7.6).

---

## 6. 본 세션의 핵심 메시지 (변경 없음, 단지 강화됨)

> **"기존 GC 는 GCN 이 학습하기 좋은 인공 그래프를 합성하지만, HetGC 는 원본 구조
> 를 그대로 살린 부분 그래프 위에서 heterophily-aware 손실을 최적화한다. 이는 합성
> 단계에서 잃는 heterophily 신호를 보존하여, heterophily 그래프 — 즉 기존 GC 가
> 가장 약한 영역 — 에서 일관된 SOTA 성능을 달성한다."**

본 세션은 이 메시지를 두 가지 차원에서 강화:
1. **Robustness 차원**: 4 evaluator (GPRGNN/APPNP/ASGC/GCN) 모두에서 검증 — 단일
   evaluator artifact 가능성 제거.
2. **Defensibility 차원**: 모든 hyperparameter 의 unsupported claim 을 실측으로 backing
   (B-1, η, α/β ablation), reviewer 의 "왜 그 값?" 질문에 정량 답변 가능.
