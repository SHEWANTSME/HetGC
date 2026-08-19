# Session 21 — Strategy 21 분석 & Strategy 22 설계 (2026-04-13/14)

> Session 19(L_het 디버깅 + dm_only 발견) → Session 20(strong hetero deep-dive, 480 실험) → **Session 21(Strategy 21 3,100 실험 분석 + 22 설계)** 로 이어지는 세션.
> 목표: Strategy 21 결과 해석, 가설 검증, 코드 구조 감사, Strategy 22 설계.

---

## 0. TL;DR (3줄)

1. **가설 21 "극단 압축에서 L_spec/L_het가 유의미" → 기각.** 3,100 실험 중 어느 (dataset, node_method) 조합에서도 `spec_het - dm_only > +3pp @ comp=0.001` 일관 관측 안 됨.
2. **새 관찰**: `actor`, `squirrel`에서 **중간대 압축 (comp=0.03~0.05)** 에서 `spec_het`가 `dm_only` 대비 +5~+8pp 이득. 즉 "극단 압축"이 아니라 "중간대"가 신호 구간.
3. **코드 감사에서 구조적 문제 10개 발견** (P1~P10). 특히 P2(`adj_syn = I - L` 수학 불일치), P4(dm_only가 진짜 baseline 아님), P5(spectral_coeffs 초기값 σ(1)≈0.731 문제)가 논문 서사 재정비와 직결.

---

## 1. Strategy 21 실험 결과 분석

### 1-1. 기본 정보

- CSV: `logs/student_test_log/ablation21_XXXX_XXXX/results.csv` (3,100 rows, 100% SUCCESS status)
- Grid: 8 datasets × 4 loss combos × 4 node methods × 5 comp × 5 seeds (flickr만 3 methods)
- Loss combos: `dm_only`, `het_only`, `spec_only`, `spec_het` (λ_kd=0 고정)
- Node methods: `random`, `degree`, `spectral_importance`, `spectral_hetero`

### 1-2. Collapse 문제 발견 (가장 먼저 처리해야 했던 것)

Session 19에서 고쳤던 majority-class collapse가 **cornell/wisconsin에서 재발**:

| dataset | collapse (<5%) | 전체 | 비율 |
|---|---|---|---|
| **cornell** | **91** | 400 | **22.8%** |
| wisconsin | 6 | 400 | 1.5% |
| 나머지 | 0 | - | 0% |

- Cornell collapse 91건 중 **49건이 `dm_only`**, 33건이 `het_only`. `spec_het`/`spec_only`는 거의 없음.
- Comp가 클수록 (0.2~0.5) 더 자주 발생.
- **원인 추정**: `n < 260`인 데이터셋 + 큰 comp + L_het의 `.abs()` 공간 불일치 (P8 참고). 확실한 진단은 아직 못 함.

**조치**: cornell/wisconsin은 variance가 과도해서 22번에서 **제외**.

### 1-3. Collapse 제거 후 진짜 패턴 (핵심 발견)

Collapse 제거(2852 rows)하고 `gap = spec_het - dm_only` 를 (dataset, node_method) × comp로 찍으니 패턴이 명확해짐:

**actor**:
```
comp                 0.001  0.005  0.010  0.030  0.050
degree               -0.87  -1.31  -0.39   2.29   6.08
random                0.00  -0.45  -0.16   1.42   7.00
spectral_hetero      -1.05   0.47   0.05   1.58   7.90
spectral_importance  -0.87   0.08   4.10   0.29   2.81
```

**squirrel**:
```
comp                 0.001  0.005  0.010  0.030  0.050
degree                0.00  -0.04  -0.12   8.02   5.30
random                0.11  -0.15   0.96   5.99   8.56
spectral_hetero       0.04   0.50   1.23   5.41   5.84
spectral_importance   0.00  -0.04  -0.12   7.56   7.83
```

→ **극단 압축(0.001~0.010)에서는 gap ≈ 0, 중간 압축(0.03~0.05)에서 +5~+8pp**. Session 21 가설과 정반대 방향.

**amazon-ratings** (반대 방향):
```
comp                 0.001  0.005  0.010  0.030  0.050
degree               -0.01  -0.02   0.07  -1.28  -3.47
random                0.00   0.03  -0.46  -2.32  -2.89
spectral_hetero      -0.99   0.06  -0.27  -3.19  -6.20
spectral_importance  -0.03  -0.04  -0.02  -2.52  -2.29
```

→ 느슨할수록 `spec_het`가 **오히려 해로움**. 이것도 신호. "Feature-dominant hetero graph"의 사례로 논문에 쓸 가치 있음.

**나머지 전부 무반응** — chameleon, roman-empire, flickr는 ±1pp 안쪽에서 flat.

### 1-4. Variance Decomposition — 어느 dataset이 "쓸모 있는가"

각 축 간 std를 비교해서 loss effect가 method effect보다 큰지 판단:

| dataset | mean_acc | loss_std | method_std | comp_std | ratio=loss/method |
|---|---|---|---|---|---|
| wisconsin | 85.7 | 2.21 | 2.48 | 3.18 | 0.89 (variance 과다) |
| **squirrel** | **40.3** | **1.50** | 5.19 | 7.43 | **0.29 ✓** |
| **actor** | **37.8** | **1.00** | 0.58 | 1.12 | **1.73 ✓✓** |
| **amazon-ratings** | **37.3** | **0.69** | 0.66 | 0.93 | **1.04 ✓** |
| cornell | 87.7 | 0.58 | 6.14 | 10.05 | 0.10 (collapse) |
| roman-empire | 28.5 | 0.28 | 12.28 | 6.63 | 0.02 ✗ |
| chameleon | 46.1 | 0.27 | 11.30 | 4.65 | 0.02 ✗ |
| flickr | 38.6 | 0.12 | 2.01 | 2.85 | 0.06 ✗ |

→ 유지: **actor, squirrel, amazon-ratings** (3개).
→ 제외: roman-empire, chameleon, flickr (loss flat), cornell/wisconsin (collapse/variance).

### 1-5. Teacher Checkpoint 문제 (부가)

모든 dataset에서 shared_v2 `GPRGNN_original` teacher가 **near-random** 상태:
- actor 19.40%, chameleon 20.61%, squirrel 19.65%, cornell 19.15%, amazon-ratings 20.97%, flickr 19.13%
- wisconsin 13.87%, roman-empire 4.52% (18 classes, random baseline 5.6%)

→ λ_kd=0이라 학습엔 영향 없지만, teacher forward/KD classifier 생성이 여전히 실행됨 → 시간 낭비 (P6).
→ teacher 재학습은 필요 없음 (지금 실험 서사가 teacher-free로 수렴 중).

---

## 2. 코드 구조 감사 — 발견한 10가지 문제 (세션 21 후반부)

분석한 파일:
- `run_strategy_with_student.py`
- `models/advanced_condensation_strategies.py` (`SpectralSubgraphSampler` 클래스, L36~526)
- `advanced_condensation_config.py` (`get_condensation_model` 팩토리)
- `SimGC_new_student_spectral_1024.py` (`build_student_model`)
- `utilss/efficient_spectral_loss.py`

### 2-1. P1 (🔴 high): `efficient_spectral_loss.py`가 **dead import**

- `run_strategy_with_student.py` L29~32에서 `proxy_spectral_loss`, `compute_normalized_laplacian` 을 import하지만 **파일 전체에서 한 번도 호출 안 됨.**
- 실제 사용 함수: `run_strategy_with_student.py` L213의 `heterophily_spectral_loss` (직접 정의).
- 두 함수는 수학적으로 **다름**:
    - `proxy_spectral_loss`: `trace(L²) + 0.5·frob + 0.3·degree_histogram`
    - `heterophily_spectral_loss`: `tr2 + 0.5·tr3 + 0.3·frob` (rescaled), `|A|`로 degree 계산 (signed adj 대응)
- Session 19 Bug 1 fix (`deg.clamp(min=1e-4)` + unconditional rescale)가 **`efficient_spectral_loss.py`에는 적용 안 됨**. 누가 나중에 "정식 API 쓰자"고 교체하면 버그 부활.
- **조치**: import 삭제 + `heterophily_spectral_loss` 를 `utilss/`로 옮겨서 단일 진입점 만들기.

### 2-2. P2 (🔴 critical): `forward()`의 `adj_syn = I - L` 수학이 엄밀히 틀림

`advanced_condensation_strategies.py` L444~451:
```python
lambda_weighted = lambda_selected * torch.sigmoid(self.spectral_coeffs)
L_sparse = U_selected @ torch.diag(lambda_weighted) @ U_selected.t()
adj_sparse = torch.eye(n_selected) - L_sparse
# 주석: "A ≈ I - L (not exact, but preserves spectral properties)"
```

- 정확한 관계: `L_norm = I - D^{-1/2} A D^{-1/2}` → `I - L_norm = D^{-1/2} A D^{-1/2}` (= normalized adjacency)
- 즉 `adj_sparse`는 **normalized adjacency 공간의 양**이지 raw adjacency가 아님.
- 그런데 `heterophily_spectral_loss`는 양쪽 adj를 **다시 `_safe_normalized_laplacian`으로** 처리:
    - `adj_syn`: 이미 "normalized-ish" → 두 번째 normalize
    - `adj_orig_sub`: raw → 한 번만 normalize
    - → 비교 대상이 **동일 공간이 아님**
- `compute_soft_heterophily`에서도 `adj_syn.abs().sum()`으로 total edges 계산하는데, 이 양과 `het_orig` 계산에 쓴 `adj_orig_sub.sum()`이 **단위 다른 양**.

**실험이 잘 돌아가는 이유**: target이 detach돼 있고 MSE 매칭이니까 "어떤 공간이든 그 공간 내에서 가까워지면" loss가 줄어듦. 수치적으론 동작, 의미적으론 구멍.

**조치 (논문 정직성 차원)**: forward에서 `L_syn = I - adj_syn`으로 L을 직접 뽑아서 `_safe_normalized_laplacian` 호출 안 하는 쪽으로 수정. 수식은 일관되고 결과는 거의 안 바뀜 (이미 그 공간에서 최적화되고 있으니까).

### 2-3. P3 (🟠 medium): L_spec의 크기 정규화가 불필요한 trick

- `heterophily_spectral_loss`에서 `tr2_syn / n_syn` 과 `tr2_orig / n_orig`로 나누는데, **`n_syn == n_orig` 항상 같음** (`adj_orig_sub`이 이미 node_mask로 뽑힌 subgraph).
- 양쪽에 같은 상수 곱하는 셈이라 MSE에 영향은 없지만, **의도와 구현이 어긋난 흔적.**
- 더 큰 시사점: L_spec/L_het는 **"원본 전체 그래프"가 아니라 "선택된 subgraph 내부 구조"** 를 복원하는 loss. 원본 G와는 학습 루프 안에서 비교 안 됨.

→ 논문 서사: "Structure-Preserving Graph Reduction"이 정직한 용어. Node selection이 정보 상한을 결정 (PDF 질문 10의 결론과 정합).

### 2-4. P4 (🔴 critical): dm_only는 **진짜 baseline이 아님**

- dm_only 조건에서도:
    1. Node selection 돌아가 n'개 노드 확정
    2. `SpectralSubgraphSampler.__init__`에서 subgraph eigendecomposition
    3. `forward()`가 `A' = I - U diag(λ·σ(1)) U^T` 반환
    4. **이 `A'`는 원본 subgraph adjacency가 아님!** sigmoid(1) ≈ 0.731로 모든 eigenvalue 균일 축소된 "low-rank reconstruction with attenuated eigenvalues".
- 즉 dm_only 실험이 측정하는 건 **"feat-tuned + spectrally-reconstructed (σ(1) coeffs 고정) subgraph"** 의 성능.
- 진짜 raw subgraph baseline ≠ dm_only.

**조치**: Strategy 22에 `raw_subgraph` 조건 추가. `forward()`에 `--bypass_spectral_reconstruction` flag로 `adj_syn = self.adj_orig_sub` 그대로 반환하는 분기 신설. 그러면:
- `raw_subgraph` vs `dm_only`: spectral reconstruction **초기값(σ(1) coeff)** 의 순수 기여
- `dm_only` vs `spec_het`: spectral_coeffs **학습**의 순수 기여
- `raw_subgraph` vs `spec_het`: 전체 파이프라인 기여

### 2-5. P5 (🟠 medium): `spectral_coeffs` 초기값이 1 (→ σ(1)≈0.731)

- `advanced_condensation_strategies.py` L118: `nn.Parameter(torch.ones(...))`
- 초기 상태에서 모든 eigenvalue가 0.731 배 축소 → 이미 "attenuated"
- `sigmoid(c)` 는 c→∞일 때만 1에 접근 → **raw subgraph 복구 수학적으로 불가능**
- Dynamic range: coeff를 1→2로 바꾸면 λ 배율 0.731→0.881 (매우 좁음)

**조치 (22번 이후)**:
- `spectral_coeffs` 초기값을 5.0 같이 큰 값으로 → σ(5) ≈ 0.993, raw 근처에서 시작
- 또는 `torch.sigmoid` 대신 다른 gate 함수 검토

### 2-6. P6 (🟡 low-medium): λ_kd=0에서도 teacher 로드/forward/kd_classifier 생성 실행

- `train_condensation` L332~343: teacher forward는 **학습 루프 바깥 1회** (그나마 다행)
- L345~348: `kd_classifier = nn.Linear(...)` 매번 새로 생성
- `optimizer`에 `kd_classifier.parameters()` 포함, lr=cond_lr*5로 **의미 없이 업데이트**
- 최종 loss에 0이 곱해져도 backward 그래프는 돌아감

**조치 (22번 실행 전)**: main에서 `if args.lambda_kd == 0.0: teacher_model = None` 가드. `train_condensation`에서 `teacher_model is None`이면 kd_classifier 생성/optimizer 등록 모두 생략. flickr 같은 큰 그래프에서 의미 있는 속도 절감.

### 2-7. P7 (🟡 low): 하드코딩된 하이퍼파라미터 5개

- `heterophily_spectral_loss` L260: `1·loss_tr2 + 0.5·loss_tr3 + 0.3·loss_frob`
- `train_condensation` L392: `loss_dm + 0.1·var_mse`
- `_select_nodes_spectral_hetero` L331~332: `alpha=0.3, beta=0.4`

→ argparse 노출 안 됨. Appendix ablation 여지. 22번엔 건드리지 않음.

### 2-8. P8 (🟠 medium): `compute_soft_heterophily`의 `.abs()`가 L_het를 "부호 무관"으로 만듦

`run_strategy_with_student.py` L180:
```python
adj_abs = adj_syn.abs()
```
- `adj_reconstruction='raw'`에서 음수 edge 나옴, `.abs()`가 음수도 "연결"로 셈
- 그런데 `dense_to_sparse` (L43)는 **양수만** 살려서 student에 전달 (Session 19 fix)
- 결과: **L_het가 최소화하는 h와 student가 실제로 보는 그래프의 h가 다른 공간**
- `het_orig`은 `compute_heterophily_ratio`로 원본 subgraph(음수 없음)에서 계산 → target은 "양수-only 공간", `het_syn`은 "|A|-공간"

**조치**: `adj_abs = F.relu(adj_syn)` 로 변경 고려. 단 **gradient 흐름이 바뀌므로** 22번에서는 건드리지 말고 별도 ablation.

### 2-9. P9 (🟡 low): `_extract_subgraph_sparse` edge 중복 가능성

- `advanced_condensation_strategies.py` L366: `torch.sparse_coo_tensor(new_ei, ev[valid], ...)` 는 duplicate indices 자동 병합 안 함
- L354에서 `coalesce()` 호출하므로 실제로는 안전할 가능성 높지만, flickr에서 `SpectralEnergy_syn`이 기대보다 크게 나오면 여기 의심
- **조치**: L367 직전 `sub_sparse = sub_sparse.coalesce()` 한 줄 추가 (안전판)

### 2-10. P10 (🟢 trivial): Naming — "TGSC", "spectral_subgraph"

- 코드 전체가 "Teacher-Guided Spectral Condensation"이라는 이름이지만 teacher-free로 전환 중
- `strategy='spectral_subgraph'` 도 단순 sampling으로 오해 가능
- **조치**: 논문 작성 시 리네이밍. 현재 논문 제목 "Beyond Homophily: Robust Graph Condensation for Heterophilous Graphs"에 맞춰 `HSC` 또는 `SGR` 등. 코드는 당장 안 바꿔도 됨.

---

## 3. Gradient 흐름 완전 확정 (P4/P5 분석의 기반)

`SpectralSubgraphSampler.forward()`의 구조를 분석해보면 `adj_syn`과 `feat_syn`이 **forward에서 서로 독립적**. 즉 `adj_syn`은 오직 `spectral_coeffs`를 통해서만 미분 가능, `feat_syn`은 그 자체로 learnable parameter.

| Loss | adj_syn 경유 gradient | feat_syn 경유 gradient |
|---|---|---|
| L_dm | ❌ (adj 안 씀) | ✅ |
| L_spec | ✅ | ❌ |
| L_het | ✅ | ❌ |
| L_kd | ✅ (`A_syn_norm @ feat_syn`) | ✅ |

**즉각적 함의**: `dm_only` 조건에서 `spectral_coeffs`는 **초기값 1 그대로 고정**. adj_syn은 `I - U diag(λ·σ(1)) U^T` (σ(1)≈0.731) 에서 움직이지 않음. L_dm은 feature optimization만 수행.

→ P4의 "dm_only는 진짜 baseline이 아님"의 코드 레벨 증명.
→ Session 20 "dm_only가 대부분 데이터셋에서 충분"의 재해석: **"고정된 attenuated subgraph + feature tuning"만으로도 student가 잘 학습된다** 는 뜻.

---

## 4. Strategy 22 설계

### 4-1. 원칙

"**줄이고, 조밀하게, 축 바꿈**"

- **줄이고**: 3100 → 1050 (또는 raw_subgraph 제외 시 840)
- **조밀하게**: comp 축을 21번이 놓친 중간대에 집중
- **축 바꿈**: dataset 8→3, node method 4→2, loss 4→5 (raw_subgraph 추가)

### 4-2. 최종 Grid

```
Datasets (3):      actor, squirrel, amazon-ratings
Comp levels (7):   0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15
Loss combos (5):   raw_subgraph, dm_only, het_only, spec_only, spec_het
Node methods (2):  random, spectral_importance
Seeds (5):         42, 100, 200, 300, 400

Total = 3 × 7 × 5 × 2 × 5 = 1050 experiments
```

### 4-3. 축별 결정 근거

**Dataset (3개)**: 1-4절 variance decomposition 결과. ratio > 1.0 또는 loss 경향이 명확한 것만.

**Comp (7점, 중간대 조밀)**: 21번에서 0.001/0.005가 loss에 flat, 0.03~0.05에서 신호가 나왔으므로 **(0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15)** 로 재배치. 0.001 완전 제거.

**Loss (5개)**: 기존 4 + **`raw_subgraph`**.
- `raw_subgraph`는 `--bypass_spectral_reconstruction 1` flag로 `adj_syn = adj_orig_sub` 그대로 내보냄. P4의 "진짜 baseline".
- 목적: "spectral reconstruction(σ(1) 초기값)의 순수 기여" 와 "spectral_coeffs 학습의 순수 기여"를 분리 측정.

**Node method (2개)**: `random` (stochastic baseline) + `spectral_importance` (deterministic baseline).
- `degree`: 21번에서 일관된 이득 없음
- `spectral_hetero`: O(n²) 메모리 + 21번에서 일관된 이득 없음 (chameleon 1개만 best)
- 2개면 "node selection이 loss에 영향을 주는가"는 답할 수 있음

**λ_kd = 0 고정, teacher 불필요**.

**Student lr/wd**: 0.01 / 0.0005 (21번과 동일).

**cond_epochs**: 1000 유지 (fair comparison). 시간 급하면 500으로 줄여도 무방.

### 4-4. Pre-flight 코드 수정 (22번 실행 전 필수)

#### (A) raw_subgraph bypass 분기 — **필수**

`models/advanced_condensation_strategies.py` `SpectralSubgraphSampler.forward()` 수정:

```python
def forward(self, return_dict: bool = False):
    # Select eigenvectors (항상)
    U_selected = self.eigenvectors[:, self.selected_indices]
    lambda_selected = self.eigenvalues[self.selected_indices]
    lambda_weighted = lambda_selected * torch.sigmoid(self.spectral_coeffs)

    # ---- NEW: bypass flag ----
    bypass = getattr(self.args, 'bypass_spectral_reconstruction', 0) if self.args else 0
    if bypass:
        # raw_subgraph mode: use original subgraph adjacency as-is
        adj_sparse = self.adj_orig_sub.clone()
    else:
        # Original spectral reconstruction
        L_sparse = U_selected @ torch.diag(lambda_weighted) @ U_selected.t()
        n_selected = self.n_selected_nodes if self.node_mask is not None else self.n_nodes
        adj_sparse = torch.eye(n_selected, device=self.device) - L_sparse

        # adj_reconstruction mode
        if self.adj_reconstruction == 'clamp':
            adj_sparse = torch.clamp(adj_sparse, min=0.0)
        elif self.adj_reconstruction == 'sigmoid':
            adj_sparse = torch.sigmoid(adj_sparse * 5.0)
        # raw: keep as-is

        adj_sparse = (adj_sparse + adj_sparse.t()) / 2
        adj_sparse = adj_sparse - torch.diag(torch.diag(adj_sparse))

    # ... (sparsify_knn, feat output 처리는 그대로)
```

`run_strategy_with_student.py`에 argparse 추가:
```python
parser.add_argument('--bypass_spectral_reconstruction', type=int, default=0,
                    help="If 1, use raw subgraph adj instead of spectral reconstruction (raw_subgraph baseline)")
```

bypass=1일 때 주의:
- `spectral_coeffs`는 여전히 존재하지만 adj에 반영 안 됨
- L_spec/L_het도 계산되긴 함(bypass 조건과 별개)
- raw_subgraph 조건은 `λ_spec=λ_het=0` + `bypass=1` 조합 → loss는 L_dm만, adj는 원본 subgraph 그대로

#### (B) Teacher 생략 가드 — **권장**

`run_strategy_with_student.py` main() 맨 앞:
```python
if args.lambda_kd == 0.0:
    # λ_kd=0이면 teacher 완전 생략 (21번 P6 fix)
    args._skip_teacher = True
else:
    args._skip_teacher = False
```

`load_data_and_teacher`, `train_condensation`, main()의 teacher 관련 블록 전부 `if not args._skip_teacher:` 로 감싸기. `kd_classifier`도 생성 안 되도록.

주의: 이 수정은 실험 결과에 영향 없어야 함 (λ_kd=0에서 KD loss는 0 기여). 하지만 Adam이 `kd_classifier`를 업데이트하던 것을 안 하게 되므로, **21번 결과와 numerically 100% 동일하지 않을 수 있음.** 22번은 신규 실험이라 문제 없지만 검증 목적이면 주의.

#### (C) Collapse status 표기 — **shell에서 이미 반영**

`compare_advanced_strategies22.sh`에서 `student_acc < 5.0` 이면 `FAILED_COLLAPSE` 로 status 표기. 평균에 섞여서 결과가 더러워지는 것 방지.

#### (D) P8 (`.abs()` → ReLU) — **건드리지 말 것**

Gradient 흐름 바뀌므로 22번에서 건드리지 않음. 별도 ablation 대상.

### 4-5. 분석 기준 (22번 성공/실패 판정)

**Primary Question**: actor/squirrel에서 comp=0.03~0.10 구간에 `spec_het - dm_only > +3pp` 이 5 seeds mean 기준 일관적으로 관측되는가? (mean - std > 0 도 요구)

**Secondary Questions**:
1. **`raw_subgraph` vs `dm_only` (new)**: spectral reconstruction 초기값(σ(1) coeff)의 순수 기여. 0에 가까우면 논문에서 dm_only를 `subgraph_only`로 리네이밍 + spectral warm-start 의미 기각.
2. **`raw_subgraph` vs `spec_het` (new)**: 전체 파이프라인의 기여. 이게 크면 논문의 "Spectral Refinement" 프레이밍 성립.
3. **amazon-ratings 역방향 현상**: 느슨할수록 `spec_het`가 왜 해로운가? 가설 — feature-dominant 데이터에서 구조 매칭이 오히려 noise 주입. `EdgeDensity_syn`, `SpectralEnergy_diff` 메트릭과 correlation 확인.

### 4-6. 판단 트리 (22번 종료 후)

- **Primary 만족** (actor/squirrel에서 comp=0.03~0.10 gap > +3pp 일관) → **"compression-rate dependent L_spec/L_het gain in structural heterophilic graphs"** 서사 채택 → 논문 작성 시작 + baseline 비교 (SimGC/GCond/SGDD) 별도 실험
- **Primary 미달 + `raw_subgraph ≈ dm_only`** → spectral reconstruction이 학습 전/후 모두 무의미 → **"Teacher-free Graph Condensation"** (framing 2) 단독 서사 → 핵심 컨트리뷰션을 teacher-free + simplicity로 이동
- **Primary 미달 + `raw_subgraph < dm_only`** (즉 dm_only가 raw보다 좋음) → "feature tuning이 구조보다 중요" 서사 → 논문 pivot이 더 크게 필요

---

## 5. Claude Code에게 시킬 작업 — Checklist

다음 세션에서 claude code에게 맡길 수 있는 atomic 작업 순서:

### Phase A: Pre-flight (코드 수정, 22번 실행 전)

- [ ] **A1**. `models/advanced_condensation_strategies.py` `SpectralSubgraphSampler.forward()` 에 `bypass_spectral_reconstruction` 분기 추가 (4-4 (A) 참고). `self.args`에서 flag 읽기.
- [ ] **A2**. `run_strategy_with_student.py` argparse에 `--bypass_spectral_reconstruction` 추가 (default=0). `main()`에서 `args`가 condenser까지 흘러가는지 확인 (`get_condensation_model` kwargs).
- [ ] **A3** (선택). λ_kd=0 가드: teacher 로드/forward/kd_classifier 생성을 `if args.lambda_kd > 0:` 로 감싸기 (4-4 (B) 참고).
- [ ] **A4**. `_extract_subgraph_sparse` 의 반환 전 `sub_sparse.coalesce()` 한 줄 추가 (P9 안전판).
- [ ] **A5**. 간단한 sanity check: `scripts/compare_advanced_strategies22.sh` 를 actor × comp=0.05 × dm_only,raw_subgraph × spectral_importance × seed=42만 돌려서 A1~A4 동작 확인.

### Phase B: 22번 실행

- [ ] **B1**. Full run: `bash scripts/compare_advanced_strategies22.sh` (1050 실험 예상)
- [ ] **B2**. 중간 모니터링: `tail -f logs/student_test_log/ablation22_*/results.csv` 로 collapse 발생률 관찰 (예상: 거의 0. 만약 >5% 면 중단하고 원인 조사)

### Phase C: 분석

- [ ] **C1**. 기본 pivot: `(dataset, compression_level, node_method, loss_combo) × student_acc_mean`
- [ ] **C2**. 핵심 gap 4종 계산:
    - `gap_sh = spec_het - dm_only` (주)
    - `gap_raw_dm = dm_only - raw_subgraph` (spectral init 기여)
    - `gap_raw_sh = spec_het - raw_subgraph` (전체 기여)
    - `gap_so = spec_only - dm_only` / `gap_ho = het_only - dm_only` (term별 기여)
- [ ] **C3**. Primary 판정: actor/squirrel × comp∈{0.03, 0.05, 0.08} × gap_sh > +3pp AND (mean - std) > 0 을 만족하는 (dataset, comp, node_method) 조합 수 세기
- [ ] **C4**. Secondary 판정: C2의 각 gap에 대해 signed mean과 sign consistency 확인
- [ ] **C5**. amazon-ratings deep-dive: `EdgeDensity_syn`, `SpectralEnergy_diff` 와 `student_acc` correlation plot (comp별)
- [ ] **C6**. 결과를 `session_22_*.md` 로 저장, 판단 트리 (4-6) 에 따른 결론 명시

### Phase D (22번 후 후속)

판단 트리 결과에 따라 분기:
- **Path 1** (Primary 만족): Baseline head-to-head (SimGC/GCond/SGDD) 실험 설계
- **Path 2** (Teacher-free framing): P2 수식 정리 + P8 `.abs()→ReLU` ablation + P5 `spectral_coeffs` init ablation
- **Path 3** (Feature-dominant framing): L_dm 자체의 ablation (mean only vs mean+var, `0.1` 계수 sweep)

---

## 6. 파일/경로 포인터

### 읽을 문서
- `About_my_model.pdf` — 모델 구조/수식/질문들
- `session_19_debug_Lhet_0412.md` — Bug 1/2 수정 히스토리
- `session_20_about_my_model_0413.md` — Strategy 20 결과, dm_only 발견
- `session_21_strategy21_results_and_22_design.md` — 이 문서

### 수정할 코드 (Phase A)
- `run_strategy_with_student.py` (argparse, teacher 가드)
- `models/advanced_condensation_strategies.py` (`forward()` bypass 분기, coalesce 안전판)

### 실행 script
- `scripts/compare_advanced_strategies22.sh` (Session 21 outputs에 초안 존재)

### 결과
- `logs/student_test_log/ablation21_*/results.csv` — 21번 3,100 rows (분석 완료)
- `logs/student_test_log/ablation22_*/results.csv` — 22번 예정, 1,050 rows
- `logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt/` — 기존 cache (teacher near-random, 참고만)

---

## 7. 미해결 / Carry-over

- **Cornell collapse 근본 원인**: 22.8% 비율인데 정확한 원인 미규명. 22번은 cornell 제외로 회피. 논문 limitation 또는 appendix에 기록 필요.
- **spectral_hetero 계수 (0.3/0.3/0.4)의 정당화**: PDF 질문 9 답변에서 이미 heuristic이라 인정. Appendix ablation 필요성 낮음.
- **flickr inverse pattern** (Session 19 Part 4): comp=0.001에서 best. Session 20/21에서 완전히 다루지 않음. 만약 "Teacher-free" 서사로 가면 appendix case study.
- **`_safe_normalized_laplacian` floor (1e-4)** 의 sensitivity: Session 19 fix지만 1e-3, 1e-5 등 변형에서 안정성 미검증.
- **P2 수식 재정의**: 22번에선 건드리지 않지만 논문 작성 시 필수. forward에서 `L_syn = I - adj_syn` 으로 L을 직접 뽑는 방향 권장.

---

## 8. Strategy 22 실험 결과 분석 (2026-04-14)

### 8-0. 기본 정보

- CSV: `logs/student_test_log/ablation22_0414_0216/results.csv` (1,050 rows)
- **100% SUCCESS, 0 FAILED, 0 FAILED_COLLAPSE**
- Grid: 3 datasets × 7 comps (0.01~0.15) × 5 losses × 2 node methods × 5 seeds
- 코드 수정 적용: bypass_spectral_reconstruction 분기, λ_kd=0 teacher 생략, coalesce 안전판

### 8-1. Phase A 코드 수정 완료 내역

| Task | 내용 | 상태 |
|------|------|------|
| A1 | `forward()` bypass 분기: bypass=1이면 adj_reconstruction/symmetrize/self-loop 모두 스킵, return_dict energy_retained None 처리 | ✅ |
| A2 | `--bypass_spectral_reconstruction` argparse 이미 존재, args→condenser 흐름 확인 | ✅ |
| A3 | `load_data_and_teacher`에서 λ_kd=0이면 teacher 로딩 완전 스킵, `--teacher_ckpt` required→optional | ✅ |
| A4 | `_extract_subgraph_sparse` 반환 전 `sub_sparse.coalesce()` 추가 | ✅ |
| A5 | actor × dm_only/raw_subgraph × spectral_importance × seed=42 sanity check 통과 | ✅ |

### 8-2. Primary 판정: `spec_het - dm_only > +3pp` (comp=0.03~0.15)

#### squirrel — **강력 통과** (9/10)

| comp | random | spectral_imp | 비고 |
|------|--------|-------------|------|
| 0.03 | **+5.99** (std=1.15) | **+7.33** (std=0.48) | ✓✓ |
| 0.05 | **+7.87** (std=2.16) | **+7.83** (std=0.47) | ✓✓ |
| 0.08 | **+7.25** (std=0.76) | +2.30 (std=0.50) | ✓✗ |
| 0.10 | **+8.06** (std=0.99) | **+4.80** (std=0.91) | ✓✓ |
| 0.15 | **+6.34** (std=0.74) | **+7.11** (std=1.02) | ✓✓ |

#### actor — **부분 통과** (3/10)

| comp | random | spectral_imp | 비고 |
|------|--------|-------------|------|
| 0.03 | +1.37 | +0.16 | ✗✗ |
| 0.05 | **+6.94** (std=3.32) | +3.00 (std=0.15) | ✓✗ |
| 0.08 | +2.69 | +1.26 | ✗✗ |
| 0.10 | +2.92 | **+3.63** (std=0.35) | ✗✓ |
| 0.15 | +2.95 | **+7.02** (std=0.49) | ✗✓ |

→ squirrel 강력 통과, actor 방향은 맞지만 불안정. **부분적 Primary 만족.**

### 8-3. 🔴 핵심 발견: `raw_subgraph`가 모든 해석을 뒤집다

#### raw_subgraph vs dm_only (`gap_raw_dm = dm_only - raw_subgraph`)

| dataset | gap_raw_dm 전체 평균 | 방향 일관성 | 해석 |
|---------|---------------------|-----------|------|
| **squirrel** | **-5.34pp** | **14/14 (100%)** dm_only < raw | σ(1) attenuation이 sparse subgraph 구조를 파괴 |
| actor | -0.03pp | 8/14 혼재 | spectral reconstruction 중립 |
| amazon-ratings | -0.06pp | 5/14 혼재 | spectral reconstruction 중립 |

**squirrel 상세** — dm_only가 raw보다 일관되게 **나쁜** 이유:

```
comp    random(pp)  spectral_imp(pp)
0.01      -1.72         -4.45
0.02      -1.88         -5.80
0.03      -2.77         -5.68
0.05      -7.25         -2.38
0.08      -8.56         -4.18
0.10      -8.98         -7.22
0.15      -8.29         -5.57
```

→ comp가 커질수록(노드 많아질수록) 손상 심화. `A' = I - U diag(λ·σ(1)) U^T`에서 σ(1)≈0.731로 eigenvalue가 균일 축소되면, sparse subgraph의 대부분 0인 엔트리가 비영(non-zero) 값으로 채워져 dense-ish adjacency가 됨. 노드가 많을수록 이 효과가 커짐.

#### spec_het vs raw_subgraph (`gap_raw_sh = spec_het - raw_subgraph`)

| dataset | gap_raw_sh 전체 평균 | 방향 일관성 | 해석 |
|---------|---------------------|-----------|------|
| actor | **+2.78pp** | **12/14 positive** | L_spec/L_het가 진짜 구조 학습 기여 |
| **squirrel** | **+0.02pp** | 6/14 혼재 | L_spec/L_het = **reconstruction 손상 복구일 뿐** |
| amazon-ratings | -6.41pp | 0/14 (100% 음) | L_spec/L_het가 극심하게 해로움 |

### 8-4. P4 가설 완전 검증 — "dm_only는 진짜 baseline이 아니다"

Session 21 §2-4에서 제기한 P4 가설이 **squirrel 데이터로 정량적으로 확인**됨:

```
                        squirrel 전체 평균
raw_subgraph (진짜 baseline)    45.18%
dm_only (σ(1) reconstruction)   39.85%   → raw 대비 -5.34pp
spec_het (학습된 spectral)      45.20%   → raw 대비 +0.02pp
```

**해석**: spec_het가 dm_only보다 +5.35pp 우수한 것은 사실이지만, 이 gap의 거의 전부(99.6%)는 **σ(1) attenuation이 만든 손상을 L_spec/L_het가 복구하는 것**이지, raw subgraph 대비 추가 구조 정보를 학습하는 것이 아님.

actor에서만 spec_het > raw_subgraph (+2.78pp)로 "진짜 구조 학습" 존재.

### 8-5. amazon-ratings 역방향 패턴 심화

comp가 커질수록 L_spec/L_het 손해가 **비선형적으로 증가**:

| comp | gap_sh (pp) | gap_ho (pp) |
|------|-----------|-----------|
| 0.01 | -0.20 | -0.19 |
| 0.02 | -1.96 | -2.02 |
| 0.03 | -2.98 | -2.25 |
| 0.05 | -5.50 | -2.31 |
| 0.08 | -9.17 | -8.92 |
| 0.10 | -10.93 | -9.80 |
| **0.15** | **-13.69** | -4.47 |

comp=0.15에서 spec_het가 raw_subgraph 대비 **-14pp**. term별 분석:
- L_spec alone: -10.97pp (구조 매칭이 주범)
- L_het alone: -4.47pp (이하)
- synergy(spec+het 합산 시 개별 합보다 나은 양): +1.75~+8.76pp (두 loss가 서로의 피해를 부분 상쇄)

→ amazon-ratings는 feature-dominant 데이터셋. 구조 매칭 loss가 condensation을 suboptimal 방향으로 유도.

### 8-6. Dataset별 Best config & 전체 순위

#### Best single config (5 seeds mean)

| dataset | best acc | comp | node_method | loss_combo |
|---------|---------|------|-------------|------------|
| actor | **41.29%** | 0.15 | spectral_importance | spec_het |
| squirrel | **53.59%** | 0.01 | spectral_importance | **raw_subgraph** |
| amazon-ratings | **40.70%** | 0.15 | random | **raw_subgraph** |

→ squirrel과 amazon-ratings의 best는 **raw_subgraph**. spec_het가 아님.

#### 전체 평균 순위 (comp & method 통합)

| 순위 | actor | squirrel | amazon-ratings |
|------|-------|----------|---------------|
| 1 | spec_het (38.43%) | spec_het (45.20%) | raw_subgraph (39.34%) |
| 2 | spec_only (38.07%) | **raw_subgraph** (45.18%) | dm_only (39.28%) |
| 3 | het_only (37.76%) | het_only (44.39%) | het_only (35.00%) |
| 4 | raw_subgraph (35.65%) | spec_only (43.59%) | spec_only (33.87%) |
| 5 | dm_only (35.62%) | dm_only (39.85%) | spec_het (32.93%) |

→ squirrel에서 spec_het ≈ raw_subgraph (차이 0.02pp). **spectral loss가 raw를 이기지 못함.**

### 8-7. Loss term별 기여 분리 (spec_only, het_only, synergy)

| dataset | comp=0.05 기준 | L_spec alone | L_het alone | L_spec+het | synergy |
|---------|---------------|-------------|------------|-----------|---------|
| actor | | +4.62pp | +4.63pp | +4.97pp | -4.28pp |
| squirrel | | +3.99pp | +8.01pp | +7.85pp | -4.15pp |
| amazon-ratings | | -4.84pp | -2.31pp | -5.50pp | +1.65pp |

- actor/squirrel: 개별 term은 양(+), synergy는 음(−) → 두 loss가 겹치는 방향으로 최적화하여 효과 중복
- amazon-ratings: 개별 term이 음(−), synergy 양(+) → 두 loss가 각각 다른 방향으로 해를 끼치다가 합치면 서로 상쇄

### 8-8. 판단 트리 결론

Session 21 §4-6 판단 트리 대입:

- **Primary 부분 만족** (squirrel 강력, actor 부분)
- 하지만 **raw_subgraph 분석이 해석을 근본적으로 바꿈**

기존 세 경로 어디에도 정확히 안 맞고, **새로운 경로가 필요**:

> **Path 4 (Reconstruction Damage)**: spectral reconstruction 자체가 sparse graph에서 해로우며, L_spec/L_het는 이 손상을 복구하는 regularizer 역할. 진짜 구조 학습 기여는 actor에서만 modest (+2.78pp).

#### 논문 서사 옵션 재정비

| 옵션 | 내용 | 강도 |
|------|------|------|
| ❌ ~~"compression-dependent gain"~~ | squirrel gap은 reconstruction damage 복구 | 기각 |
| ❌ ~~"heterophily-robust"~~ | amazon-ratings에서 -14pp 역효과 | 기각 |
| ⚠️ "Spectral regularization" | actor 한정 +2.78pp genuine gain | 약한 claim |
| ✅ **"Raw subgraph + feature tuning"** | 가장 단순하고 squirrel/amazon best | **strongest baseline** |
| ✅ **"Spectral reconstruction은 해로울 수 있다"** | σ(1) attenuation → P5 fix 필요 | **negative result, 가치 있음** |

#### 권장 다음 스텝

1. **P5 fix 실험**: `spectral_coeffs` 초기값 5.0 또는 sigmoid→identity gate → σ(1) attenuation 제거 후 dm_only vs raw_subgraph 격차 해소 여부 확인
2. **raw_subgraph baseline 비교**: SimGC/GCond/SGDD와 squirrel/actor에서 raw_subgraph + feature tuning 대조
3. **논문 프레이밍 확정**: negative result(reconstruction harm)을 contribution으로 제시하려면 P5 fix 전후 비교가 핵심 evidence

---

## 9. 파일/경로 포인터 (업데이트)

### 결과
- `logs/student_test_log/ablation22_0414_0216/results.csv` — 22번 1,050 rows (100% SUCCESS)
- `logs/student_test_log/ablation21_*/results.csv` — 21번 3,100 rows

### 수정된 코드 (Phase A)
- `models/advanced_condensation_strategies.py`: forward() bypass 분기, coalesce 안전판
- `run_strategy_with_student.py`: teacher 생략 가드, --bypass_spectral_reconstruction, --teacher_ckpt optional화