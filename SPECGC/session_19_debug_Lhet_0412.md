# Session 19 — L_het 무력화 디버깅 & 19번 재실행 (2026-04-12)

> 다음 세션에서 참고용. CLAUDE.md에는 간단히 요약만 추가하고, 세부사항은 여기에 보존.

## 1. 발견된 버그 2건

### Bug 1 — L_spec 크기 폭발 (magnitude ~10⁹)
- **증상**: wisconsin에서 L_spec ≈ 1.33×10⁹, L_het ≈ 10⁻³ → gradient가 L_spec에 완전 지배됨
- **근본 원인**: `_safe_normalized_laplacian`에서 `deg_inv_sqrt = (deg + 1e-12)^(-0.5)`가 deg가 near-zero일 때 ~10⁶으로 튐 → L에 포함 → Tr(L²) MSE 제곱으로 10⁹까지 증폭
- **조건부 guard (`> 1e6`)**의 한계: trigger되지 않는 경계값에서는 여전히 폭발

### Bug 2 — L_het gradient가 student에 전달 안됨
- **증상**: L_het 값은 변화하지만 student accuracy는 spec_only와 거의 동일 → het loss 작동 안하는 것처럼 보임
- **근본 원인**: `dense_to_sparse` threshold=0.01이
  1. L_het이 만드는 작은 weight 변화 (|w| < 0.01) 를 모두 drop
  2. 음수 edge 전부 drop (het graph는 음수 weight 가짐)
- 결과: adj_syn에 het 정보가 보존 안됨

## 2. 적용한 3가지 수정 (`run_strategy_with_student.py`)

### Fix 1 — `_safe_normalized_laplacian` (line ~196)
```python
def _safe_normalized_laplacian(adj):
    n = adj.size(0)
    device = adj.device
    deg = adj.abs().sum(dim=1).clamp(min=1e-4)   # floor로 deg_inv_sqrt 폭발 차단
    deg_inv_sqrt = torch.pow(deg, -0.5)
    L = torch.eye(n, device=device) - deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    return L
```

### Fix 2 — `heterophily_spectral_loss` unconditional rescale (line ~228)
```python
scale_tr2 = max(tr2_syn.abs().item(), tr2_orig.abs().item(), 1.0)
loss_tr2 = F.mse_loss(tr2_syn.unsqueeze(0) / scale_tr2,
                      tr2_orig.unsqueeze(0) / scale_tr2)
# tr3, frob도 동일 패턴으로 무조건 rescale (조건부 가드 제거)
```

### Fix 3 — `dense_to_sparse` threshold 완화 (line 43, 부분 revert 버전)
```python
def dense_to_sparse(adj_dense, threshold=1e-4):
    # 양수 edge만 유지, 음수는 drop (student GNN safety)
    mask = adj_dense > threshold
    row, col = torch.where(mask)
    edge_weight = adj_dense[row, col]
    edge_index = torch.stack([row, col], dim=0).long()
    return edge_index, edge_weight
```
- 최초엔 `adj_dense.abs() > 1e-4`로 음수도 살렸으나 → actor/cornell 11.18% majority-class collapse
- 이유: 표준 GNN message passing이 signed graph에서 깨짐
- 최종: 양수만, threshold 0.01 → 1e-4 완화 (het 소규모 weight 보존)
- `ensure_sparse_format` 기본 threshold도 1e-4로 (line 83)
- line 647 explicit call도 업데이트

## 3. Script 수정 (`scripts/compare_advanced_strategies19.sh`)

### LOSS_CONFIGS 확장 (line 281)
```bash
LOSS_CONFIGS=(
    "0.0 0.0 0.0 dm_only"       # NEW: 순수 L_dm baseline
    "1.0 0.0 0.0 spec_only"
    "0.0 1.0 0.0 het_only"
    "0.0 0.0 1.0 kd_only"
    "1.0 1.0 0.0 spec_het"
    "1.0 0.0 1.0 spec_kd"
    "0.0 1.0 1.0 het_kd"
    "1.0 1.0 1.0 all_three"
)
```
- 8 combos × 9 datasets × 5 seeds = 360 실험 (Phase A)
- 총 800 실험 (Phase A+B+C)

## 4. 19번 최종 결과 (`ablation19_0412_1322/results.csv`, 800 rows, 100% SUCCESS)

### Part 1 — 버그 수정 검증
- **actor spec_only**: 11.18 → **39.76** (+28.58pp) → collapse 완전 해소
- **cornell spec_only**: 15.79 → **78.95** (+63.16pp) → 완전 복구
- **L_het 작동 확인**: spec_only ≠ spec_het (6/9 dataset에서 diff 관측) → het loss gradient가 실제로 student 학습에 영향

### Part 2 — **중요한 발견: dm_only (L_dm만) 성능이 대부분 dataset에서 final과 유사**

| dataset | dm_only | all_three | gap (all_three − dm_only) |
|---|---|---|---|
| squirrel | ~44 | ~45 | +1pp |
| chameleon | ~40 | ~40 | ~0 |
| **actor** | ~28 | ~40 | **+11.79pp** ← 유일하게 크게 이득 |
| cora | ~89 | ~89 | ~0 |
| citeseer | ~81 | ~81 | ~0 |
| pubmed | ~78 | ~78 | ~0 |
| wisconsin | ~baseline | -3~-4.6pp (KD 포함시) | **KD가 오히려 해로움** |
| cornell | ~78 | ~78 | ~0 |
| texas | ~유사 | ~유사 | ~0 |

**Implication**: "Teacher-Guided Spectral Condensation" 이름과 달리 9 dataset 중 **actor 1개만 spec/het/kd의 유의미한 기여**. 나머지 7개는 L_dm만으로 충분. 논문 내러티브 재검토 필요.

### Part 3 — Phase B (node selection seed 민감도)
- **deterministic** (std 0.17–2.88): spectral_importance, degree
- **seed-dependent** (std 1.26–6.45): random, spectral_hetero
- **chameleon**: random(55.44) vs spectral_importance(33.15) → **22pp 차이** (의외의 결과)

### Part 4 — Phase C (압축률 스위프)
| dataset | best comp | best acc |
|---|---|---|
| cora | 0.05 | 90.48% |
| cornell | 0.3 | 94.74% |
| **flickr** | **0.001** | 42.96% ← **inverse pattern** (노드 적을수록 좋음, 미해결) |

## 5. Seed가 node selection에 미치는 영향 (정리)

| method | seed 영향 | 이유 |
|---|---|---|
| `random` | **YES** | `torch.randperm(n)` 사용 |
| `spectral_hetero` | **YES** | k-means centroid 초기화에서 `torch.randperm(n)[:n_pseudo]` (line 316) |
| `spectral_importance` | NO | `v = ones(n)/n` 에서 시작하는 deterministic power iteration |
| `degree` | NO | top-k degree 선택, 완전 결정적 |

Pipeline 전체로 보면 seed는 다음에도 영향:
- teacher checkpoint 로딩 (seed마다 다른 checkpoint)
- spectral_coeffs 초기화
- student 가중치 + dropout

→ deterministic node selection을 써도 전체 결과는 seed-dependent

## 6. 다음 세션 제안 (20번 시리즈 후보)

1. **dm_only 심층 분석**: dm_only가 충분한 dataset과 부족한 dataset(actor) 특성 차이 분석
2. **L_dm 내부 ablation**: L_dm이 실제로 어떤 정보를 매칭하는지, 어떤 feature가 중요한지
3. **actor deep-dive**: 왜 actor만 L_spec/L_het 추가 이득이 크나? heterophily 특성과 연관?
4. **flickr inverse pattern**: 왜 압축률 0.001 (최소 노드)가 best? sparse-to-sparse matching 문제?
5. **teacher swap ablation**: teacher 교체가 L_dm에 주는 영향 확인 (16a에서 GPRorig가 student 1위였던 이유)
6. **wisconsin KD 해악 재현**: wisconsin에서 KD 추가가 -3~-4.6pp인 현상 원인 규명

## 7. 관련 파일 포인터

- `logs/student_test_log/ablation19_0412_1322/results.csv` — 최종 800 row 결과 (분석 대상)
- `logs/student_test_log/ablation19_0410_0601/results.csv` — Fix3 full-abs 중간 단계 (actor collapse 보인 버전)
- `logs/student_test_log/ablation19_0409_0439/results.csv` — pre-fix baseline
- `run_strategy_with_student.py` — Fix 1/2/3 적용된 main script
- `scripts/compare_advanced_strategies19.sh` — dm_only 추가된 8-combo script
- `models/advanced_condensation_strategies.py` — node selection 구현 (line 234-343 확인)
