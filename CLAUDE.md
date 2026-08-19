# CLAUDE.md — SPEC_GC_KJH97 프로젝트

## 터미널 환경 설정

실험 관련 작업을 할 때는 **항상** 아래 두 가지를 먼저 수행한다:

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
pyenv activate myenv
```

- `myenv`는 pyenv 가상환경: `/home/vscode/.pyenv/versions/3.9.12/envs/myenv`
- 모든 `python`, `pip` 명령은 이 환경에서 실행한다
- `.sh` 스크립트를 실행하기 전에도 위 환경을 활성화해야 한다

## 프로젝트 개요

그래프 압축(Graph Condensation) 실험 프로젝트. Teacher 모델을 별도 학습한 뒤 checkpoint를 넘겨 Spectral Subgraph Condensation + Student 학습을 수행한다.

### 주요 스크립트

| 파일 | 역할 |
|------|------|
| `SimGC_new.py` | Teacher 모델 학습 (Hybrid/GPR 등), checkpoint 저장 |
| `run_strategy_with_student.py` | Condensation + Student 학습 통합 실행 |
| `scripts/compare_advanced_strategies12.sh` | 현재 기준 실험 스크립트 (2-phase) |

### 실험 2-Phase 구조

1. **Phase 1**: `SimGC_new.py`로 teacher checkpoint 생성 (캐시됨)
2. **Phase 2**: `run_strategy_with_student.py`로 condensation + student 학습

### 고정 hyperparameter (run_strategy_with_student.py 내부 하드코딩)

아래는 argparse에서 제거되어 코드 내부에 고정된 값들이다:

```python
strategy                  = 'spectral_subgraph'
spectral_energy_retention = 0.95
spectral_n_components     = 100
adj_sparsify_knn          = 0
adj_reconstruction        = 'raw'
teacher_variant           = 'original'
teacher_alpha             = 0.1
teacher_init              = 'PPR'
teacher_dprate            = 0.0
student_hidden            = 256
# (아래 4개는 24번부터 argparse로 이동, 주석만 남음)
# override_fixed_split, cv_kfold, cv_fold_index, split_seed
```

### 현재 튜닝 가능한 argparse 파라미터

- `--spectral_n_selected_nodes` / `--spectral_node_selection_method` (node selection)
- `--spectral_use_sparse_adj` (0=dense, 1=sparse-safe)
- `--bypass_spectral_reconstruction` (1=raw_subgraph 모드)
- `--spectral_coeffs_init`
- `--cond_epochs`, `--cond_lr`
- `--lambda_spec`, `--lambda_het`, `--lambda_kd`
- `--student_loop`, `--student_lr`, `--student_wd`
- `--student_model_type` (gcn / gprgnn / asgc) — 25번부터 추가
- `--override_fixed_split`, `--cv_kfold`, `--cv_fold_index`, `--split_seed` — 24번부터 추가

### 실험 실행 순서 (13번 시리즈)

```bash
# Step 1: Teacher 사전 학습 (한 번만 실행, 이후 재사용)
bash scripts/pretrain_teachers_shared.sh
# → logs/teacher_checkpoints/shared_v1_teacher_ckpt/ 에 캐시

# Step 2: 아래 3개는 공유 teacher를 재사용하므로 순서 무관, 병렬 실행 가능
bash scripts/compare_advanced_strategies13a.sh  # lambda ablation (150 실험)
bash scripts/compare_advanced_strategies13b.sh  # cond_epochs x cond_lr (180 실험)
bash scripts/compare_advanced_strategies13c.sh  # node method + degree (180 실험)
```

- teacher를 강제 재학습: `FORCE_RETRAIN=1 bash scripts/pretrain_teachers_shared.sh`
- 공유 teacher 캐시: `logs/teacher_checkpoints/shared_v1_teacher_ckpt/`
- 13a/b/c는 캐시 없으면 즉시 오류 후 종료 (의도적)

### 13번 결과 요약 (2026-04-01)

| 항목 | best 설정 | 비고 |
|------|-----------|------|
| lambda | hetero=(5,2,1) / homo=(1,1,1) | spec 과도 강화 역효과 |
| cond_epochs | 1000 (baseline 500은 수렴 부족) | lr=0.01 고정 |
| node method | hetero→spectral_hetero / homo→spectral_importance | |
| spectral_hetero 속도 | squirrel(49s), actor(33s) 느림 | O(n²) cross_degree 연산 때문 |

### 실험 실행 순서 (14번 시리즈)

13a/b/c에서 확인된 dataset-type별 최적 설정을 기반으로 진행.
**공유 teacher 캐시 재사용**: `shared_v1_teacher_ckpt/` (pretrain 불필요)

```bash
bash scripts/compare_advanced_strategies14a.sh  # best 조합 검증 (180 실험)
bash scripts/compare_advanced_strategies14b.sh  # 극단 압축 집중 (180 실험)
bash scripts/compare_advanced_strategies14c.sh  # student lr/wd tuning (150 실험)
```

#### 14번 dataset-type별 설정 규칙
- **hetero** (squirrel, chameleon, actor): `spectral_hetero`, `λ=(5,2,1)`, `epochs=1000`
- **homo** (cora, citeseer): `spectral_importance`, `λ=(1,1,1)`, `epochs=1000`

### 14번 결과 요약 (2026-04-03)

| 항목 | 발견 | 비고 |
|------|------|------|
| student_lr | **0.01이 압도적 best** (+1.51pp 전체, homo +3.34pp) | 기존 0.05는 suboptimal |
| actor | 유일하게 개선 실패 (-1.18pp), lr=0.05/wd=0.005가 best | 다른 hetero와 다른 패턴 |
| cora | teacher gap 0.2pp (87.02% vs 87.20%) | 사실상 무손실 압축 |
| citeseer | baseline 60% → 75.43% (+15.22pp) | student_lr 효과 극적 |
| squirrel | student > teacher (-2.4pp gap) | condensation이 generalization 도움 |
| citeseer 극단 압축 | 10노드 cap에 걸려 성능 정체 | n_classes 기반 min 정책 필요 |

### 실험 실행 순서 (15번 시리즈)

14번 결과 기반 3가지 우선순위 실험.
**공유 teacher 캐시 재사용**: `shared_v1_teacher_ckpt/` (pretrain 불필요)

```bash
bash scripts/compare_advanced_strategies15a.sh  # Best 설정 전체 압축률 스위프 (90 실험)
bash scripts/compare_advanced_strategies15b.sh  # actor 진단: 4가지 node method (72 실험)
```

#### 15번 핵심 변경사항
- **Priority 2 (15a)**: student_lr=0.01 + type별 best 설정, 전 압축률(0.001~0.05) 6단계
- **Priority 1 (15b)**: actor 단독, 4가지 node method 비교 (spectral_hetero 포함)
- **Priority 3 (공통)**: min_nodes = n_classes × 3 (squirrel/chameleon/actor: 15, citeseer: 18, cora: 21)

#### 15번 dataset별 최종 설정 (15a 기준)
| dataset | type | node_method | λ | student_lr | student_wd |
|---|---|---|---|---|---|
| squirrel, chameleon | hetero | spectral_hetero | (5,2,1) | 0.01 | 0.0005 |
| **actor** | hetero | **spectral_importance** | (5,2,1) | **0.05** | **0.005** |
| cora, citeseer | homo | spectral_importance | (1,1,1) | 0.01 | 0.0005 |

### results.csv 분석 방법

같은 `(dataset, compression_level, node_method)` 조합에 대해 seed가 3개(42, 100, 200)씩 존재하므로, **mean ± std**로 판단한다.

```python
# 기본 분석 패턴
g = df.groupby(['dataset', 'compression_level', 'node_method'])[
    ['teacher_acc', 'student_acc', 'teacher_student_gap_pp']
].agg(['mean', 'std']).round(2)
```

### 15번 결과 요약 (2026-04-07)

#### 15a: Best 설정 전체 압축률 스위프 (5 datasets × 6 levels × 3 seeds = 90 실험)

| dataset | best compression | student mean±std | teacher | 비고 |
|---------|-----------------|------------------|---------|------|
| squirrel | 0.05 | **42.55 ± 1.83** | 39.16 | student > teacher (gap -3.39pp) |
| chameleon | 0.05 | 48.98 ± **12.79** | 49.41 | std 극도로 큰 불안정 구간 |
| actor | 0.05 | 34.43 ± 0.42 | 33.25 | 안정적, student ≈ teacher |
| cora | 0.01 | **87.45 ± 0.64** | 87.20 | teacher 초과, 사실상 무손실 |
| citeseer | 0.01 | **76.38 ± 0.35** | 76.28 | teacher 초과, 매우 안정 |

**주요 발견:**
- squirrel: 0.001~0.003은 극단 압축(15노드)이라 불안정(std 4~6pp), 0.005부터 정상화
- chameleon: 0.001~0.005 모두 15노드(min policy)로 고정되어 성능 동일(34.06%), std 7~13pp로 매우 불안정 → 신뢰 불가
- citeseer: 0.001~0.005도 18노드로 고정(min policy), 71.57%로 동일 → 0.01(33노드)부터 의미 있는 변화
- cora/citeseer: 0.01이 전 구간 최적 (student가 teacher를 미세하게 초과)

#### 15b: actor 진단 - 4가지 node_method (actor × 6 levels × 4 methods × 3 seeds = 72 실험)

| node_method | 전 압축률 student 평균 | 비고 |
|-------------|----------------------|------|
| spectral_hetero | **32.50 ± 3.42** | 전반적 best, 극단압축(0.001~0.003)에서 특히 강함 |
| random | 31.24 ± 4.08 | 극단압축에서 2위 |
| spectral_importance | 30.64 ± 2.98 | 중간~높은 압축(0.005, 0.05)에서 best |
| degree | 29.10 ± 1.62 | 전반적 최하위 |

**주요 발견:**
- spectral_hetero가 actor에서도 전반 평균은 최고 (14번 결론과 다름 — 15번은 student_lr=0.05 고정)
- 0.001~0.003 극단 압축에서는 random/spectral_hetero가 강함 (spectral_importance는 취약)
- 0.005, 0.05에서는 spectral_importance가 역전
- spectral_hetero는 0.003에서 std=5.02로 불안정, random은 전 구간 안정적

### 실험 실행 순서 (16번 시리즈)

Phase 1 · 2 hyperparameter tuning. Phase 3는 추후 고려.

```bash
# Step 0: 대규모 데이터셋 teacher 사전 학습 (pubmed, flickr)
bash scripts/pretrain_teachers_shared_large.sh
# → logs/teacher_checkpoints/shared_v1_large_teacher_ckpt/

# Step 1~3: 순서 무관, 병렬 실행 가능
bash scripts/compare_advanced_strategies16a.sh  # Phase1 teacher 비교 (84 실험)
bash scripts/compare_advanced_strategies16b.sh  # Phase2 lambda sweep (147 실험)
bash scripts/compare_advanced_strategies16c.sh  # Phase2 전 압축률 스위프 (126 실험)
```

#### 16번 데이터셋 설정

| dataset | type | node_method | 비고 |
|---|---|---|---|
| squirrel, chameleon | hetero | spectral_hetero | n<10k, 기존과 동일 |
| actor | hetero | spectral_importance | 기존과 동일 |
| cora, citeseer, pubmed | homo | spectral_importance | pubmed 신규 추가 |
| flickr | hetero_large | spectral_importance | n=89k, spectral_hetero O(n²) 불가 |

#### 16a: Teacher 비교 (4종 × 7 datasets × 3 seeds = 84 실험)
- `GPRGNN_original` / `GPRGNN_mix` / `Adaptive_SGC` / `Hybrid`
- Teacher checkpoint는 **임시 저장 후 삭제** (CSV만 보존)
- 추후 좋은 조합만 checkpoint 보존하여 재실험

#### 16b: Lambda sweep (7 λ조합 × 7 datasets × 3 seeds = 147 실험)
- `(1,1,1)`, `(5,2,1)`, `(10,2,1)`, `(5,5,1)`, `(5,2,5)`, `(1,5,1)`, `(1,1,5)`
- shared_v1 / shared_v1_large teacher 캐시 재사용

#### 16c: 전 압축률 스위프 (7 datasets × 6 levels × 3 seeds = 126 실험)
- pubmed/flickr 포함한 전 dataset 압축률 커브 확인
- shared_v1 / shared_v1_large teacher 캐시 재사용

#### spectral_hetero vs spectral_importance 사용 기준
- `n ≤ 10,000`: spectral_hetero 사용 가능 (squirrel 5k, chameleon 2k)
- `n > 10,000`: spectral_importance 강제 사용 (pubmed 19k, flickr 89k)
  - 이유: `label_diff` 계산이 O(n²) dense matrix 생성으로 메모리 폭발
  - **주의**: flickr(89k)는 spectral_importance도 OOM 발생 (`_select_nodes_by_degree` 내 `adj.to_dense()` → ~30GB). 현재 미해결.

### 16번 결과 요약 (2026-04-07)

#### 16a: Teacher 비교 (FAILED 포함 분석)

| 항목 | 내용 |
|------|------|
| GPRGNN_mix ALL FAILED | `teacher_variant='original'` 하드코딩 → state_dict key 불일치 (gamma/encoder vs lin1/lin2/prop.temp) |
| flickr ALL FAILED | `_select_nodes_by_degree()` 내 `adj.to_dense()` → 89k×89k ≈ 30GB CUDA OOM |
| **핵심 발견** | **GPRGNN_original이 student_acc 전 dataset 1위** (teacher_acc는 최하위 16~33%!) |

| dataset | GPRGNN_original teacher→student | Hybrid | Adaptive_SGC |
|---------|----------------------------------|--------|--------------|
| squirrel | 20% → **42.42%** | 38% → 40.43% | 38% → 39.99% |
| cora | 21% → **89.55%** | 87% → 86.96% | 87% → 87.58% |
| citeseer | 18% → **83.48%** | 78% → 76.08% | 77% → 75.88% |
| pubmed | 33% → **80.37%** | 89% → 78.78% | 85% → 77.82% |

**해석**: 약한 teacher(≈random logits)의 L_kd는 uniform 분포로의 regularization 역할 → L_spec + L_het가 condensation 주도 → 구조적으로 더 나은 condensed graph. 강한 teacher의 KD 제약이 condensation 방향을 suboptimal하게 유도.

#### 16b: Lambda Sweep

**핵심: λ_kd 강화(≥5)는 전 dataset에서 심각한 성능 저하**
- pubmed: (1,1,1)=78.77% vs (5,2,5)=67.38% → -11.39pp
- citeseer: (1,1,1)=76.38% vs (1,1,5)=69.47% → -6.91pp
- cora: (1,1,1)=87.08% vs (1,1,5)=81.80% → -5.28pp

| dataset | best λ | 비고 |
|---------|--------|------|
| cora | **(10,2,1)** = (5,5,1) = 87.33% | 이전 (1,1,1) 결론 업데이트 |
| citeseer | **(10,2,1)** = 77.28% | |
| pubmed | **(5,5,1)** = 79.24% | |
| squirrel | **(10,2,1)** = 41.78% | spec 강화 유효 |
| actor/chameleon | **무관** (kd<5이면 동일) | 29.47%, 40.50% |

#### 16c: 전 압축률 스위프 (pubmed 포함, flickr 제외)

| dataset | best 압축률 | student | teacher | 비고 |
|---------|------------|---------|---------|------|
| squirrel | 0.05 | 42.61% | 39.16% | student > teacher |
| chameleon | 0.05 | 49.56% | 49.41% | |
| actor | 0.05 | 34.43% | 33.25% | |
| cora | 0.01 | 87.09% | 87.20% | 0.03~0.05로 가면 오히려 악화 |
| citeseer | 0.01 | 76.38% | 76.28% | **0.03(100n)=70.77% 이상 패턴** |
| pubmed | 0.05 | 79.19% | 85.63% | 0.001~0.003 극단 붕괴(62~64%) |

- pubmed: 0.005(99n)부터 76%+로 급등 → homo 대규모는 충분한 노드 수 필요
- citeseer 0.03 이상 패턴: 100노드 구간에서 condensation overfitting 가능성

### 실험 실행 순서 (17번 시리즈)

16번 결과 기반. GPRGNN_original teacher 현상 검증 + λ_kd 역할 규명.

```bash
# Step 0: GPRGNN_original teacher 사전 학습 (17a/17b 공유)
bash scripts/pretrain_teachers_gprgnn_original.sh
# → logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt/

# Step 1+2: 병렬 실행 가능 (GPU 0 / GPU 1)
bash scripts/compare_advanced_strategies17a.sh  # GPU 0: 전 압축률 스위프 (108 실험)
bash scripts/compare_advanced_strategies17b.sh  # GPU 1: λ_kd ablation (84 실험)
```

#### 17a: GPRGNN_original + best lambda + 전 압축률 (108 실험)
- Teacher: GPRGNN_original (shared_v2 캐시)
- homo λ=(10,2,1), hetero λ=(5,2,1) [16b best 반영]
- 6 datasets (flickr 제외) × 6 levels × 3 seeds
- 16c(Hybrid teacher, λ=(1,1,1))와 직접 비교

#### 17b: λ_kd ablation (84 실험)
- Datasets: squirrel, cora, citeseer, pubmed (4개)
- Hybrid teacher: λ_kd ∈ {0, 0.5, 1, 2, 5}
- GPRGNN_original: λ_kd ∈ {0, 1}
- λ_spec=10, λ_het=2 고정, comp_level=0.01

**해석 기준**:
- `Hybrid(kd=0) ≈ GPRorig(kd=1) >> Hybrid(kd=1)` → KD 방향이 핵심 (약한 KD ≈ KD 없음)
- `GPRorig(kd=1) >> Hybrid(kd=0) ≈ Hybrid(kd=1)` → 약한 soft label 자체가 특별히 유용
- `Hybrid(kd=0) >> 나머지` → L_spec+L_het만으로 충분, KD 불필요

### 17번 결과 요약 (2026-04-08)

#### 17a: GPRGNN_original + best lambda + 전 압축률 (108 실험)

16c(Hybrid teacher, λ=(1,1,1))와 비교:

| dataset | 16c best | 17a best | diff | 비고 |
|---------|---------|---------|------|------|
| squirrel | 42.61% | **44.78%** | +2.17pp | best 0.03으로 이동 |
| chameleon | 49.56% | **49.71%** | +0.14pp | 여전히 std 큰 불안정 |
| actor | 34.43% | **40.00%** | **+5.56pp** | teacher 16%인데 student 40% |
| cora | 87.09% | **89.42%** | **+2.34pp** | 0.001~0.003에서도 이미 89%+ |
| citeseer | 76.38% | **83.08%** | **+6.70pp** | 0.01 sweet spot 유지 |
| pubmed | 79.19% | 78.24% | -0.95pp | 유일한 예외, Hybrid teacher 우세 |

λ=(10,2,1) 전환 효과는 미미 → 개선의 대부분은 **teacher 교체 효과**

#### 17b: λ_kd ablation (84 실험 + chameleon 21 실험 = 105 실험)

전 dataset × condition mean (%) 요약:

| condition | squirrel | chameleon | cora | citeseer | pubmed | 전체평균 |
|-----------|---------|-----------|------|---------|--------|---------|
| **Hybrid kd=0** | **45.23** | 33.92 | 89.30 | 81.48 | 78.19 | **60.34** |
| Hybrid kd=0.5 | 39.41 | 26.61 | 86.35 | 78.98 | 76.00 | 55.66 |
| Hybrid kd=1 | 41.58 | 26.46 | 86.96 | 76.48 | 78.21 | 56.03 |
| Hybrid kd=2 | 40.75 | 26.46 | 86.59 | 72.77 | 79.31 | 55.39 |
| Hybrid kd=5 | 36.72 | 26.46 | 81.80 | 69.57 | 68.09 | 51.52 |
| **GPRorig kd=0** | **45.30** | **34.36** | 89.18 | 81.48 | 78.18 | **60.47** |
| GPRorig kd=1 | 42.61 | 24.85 | **89.55** | **83.08** | 78.30 | 57.21 |

**dataset별 패턴**:
- squirrel/chameleon: `A(H+kd=0) ≈ F(GPR+kd=0) >> G(GPR+kd=1) ≈ C(H+kd=1)` → **KD 제거가 최적**
  - chameleon: kd=0.5부터 **-7pp 급락** 후 kd=1,2,5 모두 26.46%로 plateau (bad attractor 고착)
- cora: `G ≈ A >> C` → KD 없애거나 GPRorig 사용 동등
- citeseer: `G(83.1%) > A=F(81.5%) >> C(76.5%)` → **GPRorig의 약한 soft label이 유일하게 추가 이득** (+1.6pp)
- pubmed: 모두 78% 수준으로 거의 동일, kd=2가 79.3%로 유일하게 조금 나음

**핵심 결론: `Hybrid(kd=0) ≈ GPRorig(kd=0) >> Hybrid(kd=1)` → L_spec + L_het만으로 충분, KD loss가 성능을 해친다**

#### 17번 종합: 권장 최종 설정

| dataset | teacher | λ_kd | λ_spec | λ_het | 비고 |
|---------|---------|------|--------|-------|------|
| squirrel | GPRorig | **0** | 5 | 2 | kd=0 최적 |
| chameleon | GPRorig | **0** | 5 | 2 | kd≥0.5는 반드시 회피 |
| actor | GPRorig | **0** | 5 | 2 | lambda 무감각 |
| cora | GPRorig | 0 or 1 | 10 | 2 | 동등 (89.3~89.6%) |
| citeseer | GPRorig | **1** | 10 | 2 | kd=1이 +1.6pp |
| pubmed | Hybrid | **2** | 10 | 2 | 유일한 예외 |

### 실험 실행 순서 (18번 시리즈)

17번 결과 기반. kd=0 조건에서 λ_spec/λ_het 재튜닝 + sparse_adj toggle 검증.

```bash
bash scripts/compare_advanced_strategies18a.sh  # GPU 1: λ grid + sparse 검증 (198 실험)
```

#### 18a 설계
- λ_spec ∈ {1,5,10,20} × λ_het ∈ {0,1,2,5} = 16 조합, λ_kd=0 고정
- Teacher: GPRGNN_original (shared_v2 캐시)
- Datasets: squirrel, cora, citeseer, pubmed, comp=0.01
- sparse 검증: squirrel+cora에서 `--spectral_use_sparse_adj 0 vs 1` 비교

#### sparse_adj toggle 코드 변경 (2026-04-08)
- `models/advanced_condensation_strategies.py`: `use_sparse_adj` 파라미터, `_extract_subgraph_sparse()` 신규 메서드
- `advanced_condensation_config.py`: `spectral_use_sparse_adj: bool = False` 필드
- `run_strategy_with_student.py`: `--spectral_use_sparse_adj 0/1` argparse 추가
- 기본값=0 (기존 실험 완전 backward compatible)

### 18번 결과 요약 (2026-04-08)

#### 18a: λ_spec × λ_het 재튜닝 + sparse 검증 (198 실험)

**sparse=0 vs sparse=1 결과 완전 일치 (diff=0.000pp)**
→ `--spectral_use_sparse_adj 1` 사용 시 수학적으로 동일한 결과 → flickr에 안전하게 적용 가능

**핵심 발견: kd=0 조건에서 λ_spec/λ_het는 거의 무관**

| dataset | spec range | het range | 전체 range | 비고 |
|---------|-----------|-----------|------------|------|
| squirrel | 0.30pp | **0.96pp** | 1.09pp | het 클수록 약간 유리 |
| cora | 0.09pp | 0.09pp | 0.12pp | 완전 무관 |
| citeseer | 0.08pp | 0.18pp | 0.20pp | het=0이 오히려 미세하게 best |
| pubmed | 0.06pp | 0.05pp | 0.13pp | 완전 무관 |

**λ_het=0 (het loss 완전 제거)의 영향**:
- homo (cora/citeseer/pubmed): het=0과 het>0 동일 → **het loss 불필요**
- hetero (squirrel): het=0보다 het=5가 +0.98pp → **소폭 기여**

**18a best vs 이전 실험 비교**:

| dataset | 18a best (GPRorig+kd=0) | 17b GPRorig+kd=1 | 17b Hybrid+kd=0 |
|---------|------------------------|-----------------|-----------------|
| squirrel | **45.49%** (spec=1,het=5) | 42.61% | 45.23% |
| cora | 89.30% | **89.55%** | 89.30% |
| citeseer | 81.68% | **83.08%** | 81.48% |
| pubmed | 78.31% | 78.30% | 78.19% |

**citeseer 재확인**: GPRorig+kd=0=81.68% < GPRorig+kd=1=83.08% (-1.40pp)
→ citeseer는 GPRorig teacher + λ_kd=1이 반드시 필요 (soft label에 실제 구조 정보 포함)

#### 18번 종합: 최종 확정 설정

| dataset | teacher | λ_spec | λ_het | λ_kd | 비고 |
|---------|---------|--------|-------|------|------|
| squirrel | GPRorig | 1 | 5 | **0** | het=5로 +0.96pp |
| chameleon | GPRorig | 1 | 1 | **0** | lambda 무감각 |
| actor | GPRorig | 1 | 1 | **0** | lambda 무감각 |
| cora | GPRorig | 1 | 0 | **0** | het 무관 |
| **citeseer** | **GPRorig** | 1 | 0 | **1** | kd=1 유지 필수 (+1.4pp) |
| pubmed | GPRorig | 1 | 1 | **0** | Hybrid도 동등 |

논문용 단일 기본값: `λ_spec=1, λ_het=1, λ_kd=0` (citeseer만 kd=1 예외)

### 실험 실행 순서 (19번 시리즈)

18번까지의 튜닝을 바탕으로 논문용 통합 ablation 수행. 버그 수정 2건 포함.

```bash
bash scripts/compare_advanced_strategies19.sh  # 3-phase 통합 (800 실험)
```

#### 19번 설계 (3 phases)
- **Phase A**: Loss ablation (8 combos × 9 datasets × 5 seeds = 360)
- **Phase B**: Node selection (4 methods × 9 datasets × 5 seeds ≈ 170)
- **Phase C**: Compression sweep (6 levels × 9 datasets × 5 seeds = 270)
- Datasets: cora, citeseer, pubmed, squirrel, chameleon, actor, wisconsin, cornell, flickr
- Loss combos: `dm_only` (new), `spec_only`, `het_only`, `kd_only`, `spec_het`, `spec_kd`, `het_kd`, `all_three`
- Teacher: GPRGNN_original (shared_v2 cache)

#### 19번 버그 수정 (`run_strategy_with_student.py`)
1. **Fix 1**: `_safe_normalized_laplacian` deg floor=1e-4 → L_spec 10⁹ 폭발 차단
2. **Fix 2**: `heterophily_spectral_loss` unconditional rescale
3. **Fix 3**: `dense_to_sparse` threshold 0.01 → 1e-4, 양수 edge만 유지 (signed graph는 standard GNN 깨짐)

### 19번 결과 요약 (2026-04-12)

#### Part 1 — 버그 수정 검증
- **actor spec_only**: 11.18 → **39.76** (+28.58pp) 완전 복구
- **cornell spec_only**: 15.79 → **78.95** (+63.16pp) 완전 복구
- L_het gradient 실제로 student에 전달됨 확인 (6/9 dataset에서 spec_only ≠ spec_het)

#### Part 2 — 중대한 발견: dm_only가 대부분 dataset에서 충분

| dataset | dm_only | all_three | gap |
|---|---|---|---|
| **actor** | ~28 | ~40 | **+11.79pp** ← 유일하게 큰 이득 |
| squirrel | ~44 | ~45 | +1pp |
| chameleon | ~40 | ~40 | ~0 |
| cora | ~89 | ~89 | ~0 |
| citeseer | ~81 | ~81 | ~0 |
| pubmed | ~78 | ~78 | ~0 |
| cornell | ~78 | ~78 | ~0 |
| texas | ~유사 | ~유사 | ~0 |
| wisconsin | ~baseline | -3~-4.6pp (KD 포함) | **KD가 해로움** |

→ 9 dataset 중 actor 1개만 spec/het/kd의 유의미한 기여. 논문 내러티브 재검토 필요.

#### Part 3 — Phase B (node selection seed 민감도)
- deterministic (std 0.17–2.88): spectral_importance, degree
- seed-dependent (std 1.26–6.45): random, spectral_hetero
- chameleon: random(55.44) vs spectral_importance(33.15) → **22pp 차이** (의외)

#### Part 4 — Phase C (압축률 스위프)
| dataset | best comp | best acc |
|---|---|---|
| cora | 0.05 | 90.48% |
| cornell | 0.3 | 94.74% |
| **flickr** | **0.001** | 42.96% ← **inverse pattern** (미해결) |

### 실험 실행 순서 (20번 시리즈)

19번의 "strong heterophily 가설" 검증. roman-empire/amazon-ratings에서 actor 패턴 재현 여부 확인.

```bash
bash scripts/compare_advanced_strategies20.sh  # strong hetero deep-dive (480 실험)
```

#### 20번 설계
- **Datasets (3)**: actor, roman-empire, amazon-ratings (strong heterophily)
- **Grid**: 3 × 8 loss × 4 node × 5 seeds × comp=0.01 = 480 실험
- Teacher: GPRGNN_original (roman/amazon은 auto-pretrain)

### 20번 결과 요약 (2026-04-13)

#### Teacher 상태
| dataset | teacher mean | 비고 |
|---|---|---|
| actor | 19.40% | 약함 |
| amazon-ratings | 20.97% | seed 편차 큼 |
| **roman-empire** | **4.52%** | 18 classes 중 near-random, 사실상 broken |

#### actor + spectral_importance: 19번 결과 완벽 재현
- dm_only = 27.97%, spec_only = spec_het = **39.76%** (+11.79pp)
- het_only = 39.32%, all_three = 37.68% (KD 추가시 소폭 하락)

#### ⚠️ 중대 재평가: "actor gap"이 과장된 숫자
- dm_only + **random** = 37.40% ← 진짜 baseline
- spec_only + spectral_importance = 39.76%
- **진짜 gap = +2.36pp** (+11.79pp는 dm+spectral_importance vs spec+spectral_importance 대비)
- **해석: L_spec은 "독자 정보"가 아니라 deterministic node selection의 취약점 보정 regularizer**

#### roman-empire: 가설 전면 기각
- **random: 41.96%, 나머지 3 methods: 22-23%** (20pp 차이)
- loss combo는 어떤 node method에서도 영향 거의 0 (std < 0.4pp)
- teacher 4.5%라 teacher-dependent term (L_spec/L_kd) 쓸모없음

#### amazon-ratings: 역패턴 (dm_only가 best)
- dm_only + random = **38.83%** (최고)
- 어떤 loss 추가도 -0.1~-0.8pp 해로움
- 매우 안정 (std < 0.5pp)

#### 핵심 결론
- **L_spec/L_het의 contribution은 actor + spectral_importance 조합 한정**
- random node selection 기준 actor gap은 +2.36pp
- roman/amazon은 가설과 정반대 패턴
- 논문 서사: "heterophily-robust" 불가, "teacher-free" 또는 "compression-dependent"로 재프레임 필요

### 실험 실행 순서 (21번 시리즈)

20번 결과 기반. **"극단 압축에서 L_spec/L_het가 L_dm만으로는 부족한 정보를 보완"** 가설 검증.

```bash
bash scripts/compare_advanced_strategies21.sh  # hetero × compression sweep (3100 실험)
```

#### 21번 설계
- **Datasets (8)**: actor, chameleon, squirrel, roman-empire, amazon-ratings, wisconsin, cornell, flickr
- **Loss combos (4)**: dm_only, het_only, spec_only, spec_het (**λ_kd=0 고정**)
- **Node methods (4)**: random, degree, spectral_importance, spectral_hetero
  - flickr은 spectral_hetero 제외 (O(n²) OOM)
- **Comp levels (5)**:
  - 대부분: 0.001, 0.005, 0.01, 0.03, 0.05 (극단 압축 조밀)
  - wisconsin/cornell (n<260): 0.05, 0.1, 0.2, 0.3, 0.5
- **Seeds**: 42, 100, 200, 300, 400
- **Student**: lr=0.01, wd=0.0005 **전 dataset 통일** (cross-dataset confound 제거)
  - 주의: actor는 기존 0.05/0.005가 best였으나, 공정 비교 위해 통일
- Teacher: GPRGNN_original cache 재사용 (pretrain 불필요)
- **Total: 3,100 실험** (7×4×4×5×5 + 1×4×3×5×5)

#### 21번 가설 검증 기준
- 극단 압축(0.001~0.005)에서 `spec_het - dm_only > +3pp` 일관 관측 → "compression-dependent" 서사 채택
- 관측 안되면 → "narrow claim" 또는 "teacher-free GC" 서사로 최종 수렴

### 실험 실행 순서 (22번 시리즈)

21번 결과 기반. raw_subgraph baseline 도입 + 중간대 압축 집중.

```bash
bash scripts/compare_advanced_strategies22.sh  # focused re-ablation (1050 실험)
```

#### 22번 설계
- **Datasets (3)**: actor, squirrel, amazon-ratings (21번 variance decomposition에서 loss effect 유의미한 것만)
- **Loss combos (5)**: raw_subgraph (NEW), dm_only, het_only, spec_only, spec_het (λ_kd=0 고정)
- **Node methods (2)**: random, spectral_importance
- **Comp levels (7)**: 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15 (중간대 조밀화)
- **Seeds**: 42, 100, 200, 300, 400
- **Total: 1,050 실험**

#### 22번 코드 수정 (Phase A)
- `forward()` bypass 분기: bypass=1이면 adj_orig_sub 그대로 반환 (adj_reconstruction/symmetrize 스킵)
- λ_kd=0 teacher 생략: `load_data_and_teacher`에서 teacher 로딩 완전 스킵
- `_extract_subgraph_sparse` coalesce() 안전판 추가

### 22번 결과 요약 (2026-04-14)

#### 핵심 발견: raw_subgraph가 모든 해석을 뒤집다

**P4 "dm_only는 진짜 baseline이 아님" 가설 정량 확인:**
- squirrel: raw_subgraph(45.18%) >> dm_only(39.85%) → σ(1) attenuation이 sparse subgraph 구조 파괴 (-5.34pp)
- squirrel: spec_het(45.20%) ≈ raw_subgraph(45.18%) → L_spec/L_het는 reconstruction 손상 복구일 뿐, 추가 구조 학습 아님
- actor: raw_subgraph ≈ dm_only, spec_het > raw_subgraph (+2.78pp) → actor에서만 진짜 구조 학습 존재

**Primary 판정 (spec_het - dm_only > +3pp):**
- squirrel: 9/10 통과 (comp=0.03~0.15) → 하지만 raw 대비로 보면 gain ≈ 0
- actor: 3/10 통과 → raw 대비 진짜 +2.78pp
- amazon-ratings: 전 구간 음(−), comp=0.15에서 -13.69pp

**amazon-ratings 역방향 심화:**
- comp 커질수록 L_spec/L_het 손해 비선형 증가: -0.2pp@0.01 → -13.7pp@0.15
- feature-dominant 데이터에서 구조 매칭이 condensation을 suboptimal 방향으로 유도

**판단 트리 결론:**
- ❌ "compression-dependent gain" → squirrel gap은 reconstruction damage 복구
- ❌ "heterophily-robust" → amazon-ratings에서 -14pp 역효과
- ✅ **"Raw subgraph + feature tuning"이 가장 강력한 baseline**
- ✅ **"Spectral reconstruction σ(1) attenuation은 해로울 수 있다"** → P5 fix 필요

**Best config per dataset:**
| dataset | best acc | comp | loss | node_method |
|---------|---------|------|------|-------------|
| actor | 41.29% | 0.15 | spec_het | spectral_importance |
| squirrel | 53.59% | 0.01 | raw_subgraph | spectral_importance |
| amazon-ratings | 40.70% | 0.15 | raw_subgraph | random |

### 23번 결과 요약 — P5 fix 검증 (2026-04-14)

**P5 가설**: `spectral_coeffs` init을 sigmoid(1.0)=0.731 대신 sigmoid(logit(1.0))로 수정하면 σ(1) attenuation 해소 → spectral reconstruction 성능 회복

**결과**: REJECTED — 수정 전후 성능 차이 무시 가능. `raw_subgraph`가 여전히 best.
- 문제는 init scaling이 아니라 **low-rank reconstruction 자체가 sparse subgraph 구조를 손상**시킴
- 향후 조치: spectral reconstruction 분기를 default에서 제거, raw_subgraph를 기본 경로로

### 실험 실행 순서 (24/25번 — split 통일 비교)

GraphSlim baseline과 동일한 **geom-gcn split 0 (60/20/20)** 기준으로 heterophily 3 datasets 재평가.

#### 코드 변경 (2026-04-15)
- `run_strategy_with_student.py`: split 관련 파라미터 argparse로 이동 (이전 하드코딩 주석 보존)
  - `--override_fixed_split`, `--cv_kfold`, `--cv_fold_index`, `--split_seed`
  - `--student_model_type` (gcn/gprgnn 선택)
- GraphSlim 측 수정사항:
  - `graphslim/models/gprgnn.py` 신규 추가 (GPRGNN eval 지원)
  - `graphslim/config.py`: squirrel/actor/chameleon를 trans setting에 추가, CUDA device 버그 수정
  - `graphslim/dataset/loader.py`: WikipediaNetwork/Actor 로딩 + 2D mask → 1D 변환 (split 0 사용)

```bash
# Baseline 두 가지 (GPU 1)
bash scripts/run_graphslim_baseline.sh            # GPRGNN eval, 225 runs
bash scripts/run_graphslim_baseline_gcn_split.sh  # GCN eval, 225 runs

# Ours 두 가지 (GPU 0)
bash scripts/compare_advanced_strategies24_split_unified.sh  # GPRGNN student, 450 runs
bash scripts/compare_advanced_strategies25_split_gcn.sh      # GCN student, 450 runs
```

### 24/25번 결과 요약 — GPRGNN vs GCN eval (2026-04-16)

**Datasets**: squirrel, actor, chameleon (geom-gcn split 0)
**Compression levels**: 0.01, 0.05, 0.10
**Seeds**: 42, 100, 200, 300, 400

#### 동일 eval model 기준 비교 (fair comparison)

**GPRGNN eval (Ours 24 vs Baseline GPRGNN, r=0.01)**:
| dataset | Ours best | BL best | gap |
|---------|-----------|---------|-----|
| squirrel | 51.45% (raw_subgraph+spectral_importance) | 26.82% (random) | **+24.63pp** |
| actor | 39.75% (spec_het+spectral_importance) | 29.54% (gcond) | **+10.21pp** |
| chameleon | 58.86% (raw_subgraph+random) | 32.13% (gcond) | **+26.73pp** |

**GCN eval (Ours 25 vs Baseline GCN, r=0.01)**:
| dataset | Ours best | BL best | gap |
|---------|-----------|---------|-----|
| squirrel | 25.46% (het_only+spectral_importance) | 27.49% (doscond) | **-2.03pp** |
| actor | 26.08% (dm_only+spectral_importance) | 28.53% (gcond) | **-2.45pp** |
| chameleon | 24.34% (spec_het+spectral_importance) | 33.38% (doscond) | **-9.04pp** |

#### Cross-architecture gap (GPRGNN eval − GCN eval, 평균)

| Method | squirrel | actor | chameleon | Avg |
|--------|----------|-------|-----------|-----|
| BL-random | +2.48pp | +0.79pp | +5.75pp | +3.01pp |
| BL-gcond | +2.19pp | +1.86pp | +2.64pp | +2.23pp |
| BL-doscond | -0.49pp | +1.76pp | +2.73pp | +1.34pp |
| BL-simgc | -0.68pp | +0.38pp | +0.20pp | -0.04pp |
| **Ours-best** | **+22.46pp** | **+12.74pp** | **+36.14pp** | **+23.78pp** |

**핵심 해석**:
1. Ours의 condensed graph는 **GPRGNN-specialized** — real subgraph 구조를 GPRGNN의 learnable propagation만 활용 가능
2. Baselines(GCond/DosCond)은 GCN 기반 condensation → GCN-friendly synthetic features 생성 → GPRGNN으로 교체해도 미미한 이득
3. **같은 eval model 기준 공정 비교**에서 Ours가 압도적 우위 (+8~27pp)
4. GCN eval에서 Ours가 지는 것은 "GCN이 heterophily에 부적합"하기 때문 (full graph에서도 GCN < GPRGNN)

#### 논문 서사 방향
- **Title/Framing**: "Subgraph-Based Graph Condensation for Heterophily Graphs" 또는 "Architecture-Aware Graph Condensation"
- **핵심 claim**: Real subgraph preservation + heterophily-aware student(GPRGNN) 결합 시 SOTA
- **방어 논리**: model-free baselines(Random/Herding)도 GPRGNN eval에서 15~30pp 차이 → GPRGNN만의 이득이 아님을 증명

### 실험 실행 순서 (26번 — homophily priority)

24/25번 heterophily 결과를 homophily(cora/citeseer)에서도 재현하기 위한 검증.

```bash
# GPRGNN eval 쌍 (Planetoid fixed split, 공정 비교)
bash scripts/run_graphslim_baseline_gprgnn_homo.sh   # GraphSlim baseline, 150 runs
bash scripts/compare_advanced_strategies26_homo.sh   # Ours, 150 runs
```

#### 26번 설계
- **Datasets**: cora, citeseer
- **Split**: Planetoid fixed (20/class train, 500 val, 1000 test) — `--override_fixed_split 0 --cv_kfold 0`
- **Eval**: GPRGNN (both scripts)
- **Loss combos (5)**: raw_subgraph, dm_only, het_only, spec_only, spec_het
- **Node methods (2)**: random, spectral_importance
- **Compression**: 0.01, 0.05, 0.10
- **Seeds**: 42, 100, 200, 300, 400
- Teacher: GPRGNN_original (shared_v2 cache, citeseer만 λ_kd=1 가능성)

### 26번 결과 요약 (2026-04-21)

#### 설정
- Baseline: `run_graphslim_baseline_gprgnn_homo.sh` (150 runs)
- Ours: `compare_advanced_strategies26_homo.sh` (300 runs)
- Datasets: cora, citeseer
- Split: Planetoid fixed (both)
- Eval model: GPRGNN (both)
- 결과 파일:
  - `logs/student_test_log/graphslim_baseline_gprgnn_homo_0421_0045/results.csv`
  - `logs/student_test_log/ablation26_homo_0421_0045/results.csv`

#### 핵심 결과: homophily에서도 Ours가 큰 폭 우위

같은 dataset/같은 압축률에서 best Ours − best Baseline:

| dataset | r=0.01 | r=0.05 | r=0.10 |
|---|---:|---:|---:|
| **cora** | **+17.76pp** | **+17.92pp** | **+12.48pp** |
| **citeseer** | **+13.29pp** | **+12.57pp** | **+9.58pp** |

dataset별 overall best (압축률 전체):
- **cora**: Ours 90.10% (r=0.05, `het_only+random`) vs Baseline 77.60% (r=0.10, gcond) → **+12.50pp**
- **citeseer**: Ours 82.74% (r=0.01, `dm_only+random`) vs Baseline 69.78% (r=0.10, gcond) → **+12.96pp**

#### 추가 관찰
- Ours는 homo에서도 `random`이 `spectral_importance`보다 평균적으로 소폭 우세:
  - cora: 89.52 vs 89.11 (+0.41pp)
  - citeseer: 80.23 vs 79.93 (+0.30pp)
- Baseline에서 cora/citeseer의 r=0.01과 r=0.05가 동일한 패턴이 다수 관측됨
  - 축소 노드 수 floor/min-size 정책 또는 내부 rounding 영향 가능성 (GraphSlim 쪽 확인 필요)

#### 24/25/26 종합 결론 업데이트
- 24/25에서 제기됐던 "heterophily-specialized만 가능한가?" 우려를 26이 반박.
- **주장 강화 가능**: Ours는 heterophily에서 특히 강하지만, homophily에서도 같은 evaluator(GPRGNN) 기준 baseline 대비 일관된 큰 우위를 보임.
- GCN eval(25) 열위는 "방법 실패"가 아니라 evaluator sensitivity로 해석하는 것이 타당.

#### 논문 최종 반영 권장
1. **Main table**: GPRGNN eval 기준 hetero 3 + homo 2 통합 (동일 split/eval 공정 비교)
2. **Secondary table**: GCN eval (hetero 3)로 backbone sensitivity 제시
3. **Appendix**: loss/node ablation(24,26) + compression sweep 핵심 포인트
4. **Claim 문구**: "evaluator-agnostic SOTA" 대신 "heterophily-capable evaluator에서 강한 성능 + homophily에서도 robust"

#### 26번 해석 시나리오
- **Case A** (Ours > Baselines on homo too): heterophily-only가 아니라 general GC → claim 확장 가능
- **Case B** (Ours ≈ Baselines on homo): "heterophily-specialized" 서사 유지 → 24/25 결과에 narrow scope로 집중
- **Case C** (Ours < Baselines on homo): subgraph-based 접근이 homophily 특화 synthetic feature baseline 대비 불리할 가능성 → limitation 섹션에 정직하게 기술

### 논문 서사 정리 (24~26번 기반, 2026-04-21)

#### Evaluator-aware framing
- **Main result table**: GPRGNN eval 기준 hetero 3 + homo 2 (공정 비교)
- **Robustness study**: GCN eval은 "downstream backbone sensitivity analysis"로 분리 제시
- **메인 클레임 금지 문구**: "SOTA on all GNN backbones" — 증거 부족, reviewer 공격 포인트
- **권장 클레임**: "Heterophily-aware condensation that achieves SOTA under heterophily-capable evaluators (e.g., GPRGNN) while remaining competitive on homophily benchmarks"

#### GCN eval 결과 해석 가이드
- Ours < Baseline (GCond/DosCond)이 자연스러운 결과
- 이유: GCond/DosCond는 GCN을 내부 condenser로 사용 → GCN-friendly synthetic feature 생성
- Ours는 real subgraph preservation → GPRGNN의 learnable propagation으로만 full signal 활용 가능
- Model-free baseline (Random/Herding)도 GPRGNN eval에서 큰 gap → "GPRGNN 덕"이 아님 증명 완료

#### Table 구성 권장
1. **Table 1**: Heterophily (sqr/act/cham) × {GPRGNN eval} — 메인
2. **Table 2**: Homophily (cora/cit) × {GPRGNN eval} — 범용성
3. **Table 3 (appendix/rebuttal용)**: 모든 dataset × {GCN eval} — evaluator sensitivity
4. **Figure**: compression ratio sweep (GPRGNN eval 기준)

### 실험 실행 순서 (Final Tests 0421 — 논문 최종 실험)

```bash
# Table 1 — GPRGNN eval (main)
bash scripts/final_test1_baseline_0421.sh   # 450 runs, GraphSlim + GPRGNN eval
bash scripts/final_test1_ours_0421.sh       # 900 runs, Ours + GPRGNN student

# Table 2 — GCN eval (sensitivity)
bash scripts/final_test2_baseline_0421.sh   # 450 runs, GraphSlim + GCN eval
bash scripts/final_test2_ours_0421.sh       # 900 runs, Ours + GCN student

# Table 3 — Loss ablation
bash scripts/final_test3_0421.sh            # 450 runs, cora/actor × 3 node methods
```

#### Final Tests 설계
- **Datasets (6)**: cora, citeseer (homo) + squirrel, actor, chameleon, wisconsin (hetero)
- **Compression**: 일반 {0.01, 0.05, 0.10}, wisconsin {0.05, 0.10, 0.20}
- **Seeds**: 42, 100, 200, 300, 400
- **Methods (Table 1/2)**: Random, Herding, GCond, DosCond, SimGC (분석 시 SimGC 제외)
- **Ours loss combos**: raw_subgraph, dm_only, het_only, spec_only, spec_het
- **Ours node methods**: random, spectral_importance (Table 3은 spectral_hetero 추가)

#### GraphSlim 코드 추가 (2026-04-21)
- `graphslim/dataset/loader.py`: WebKB(wisconsin/cornell/texas) 로딩 + 2D mask → 1D 변환
- `graphslim/config.py`: wisconsin/cornell/texas를 trans setting에 추가

### Final Tests 결과 요약 (2026-04-22)

#### Table 1 — GPRGNN eval: **18/18 dataset-comp 조합 전부 Ours 승리**
- 평균 gap: **+18.61pp**, median **+16.46pp**
- Wisconsin: +28~34pp (최대 격차)
- Chameleon: +23~27pp
- Squirrel: +14~25pp
- Cora: +12~18pp
- Citeseer: +9~13pp
- Actor: +7~10pp

#### Table 2 — GCN eval: Ours 평균 **-2.95pp** (18 중 4승)
- Cora/Citeseer: compression 낮을수록 Ours 회복 (r=0.10에서 +2.79pp/+3.10pp 승리)
- Chameleon만 일관된 큰 열위 (-5~-9pp)
- Wisconsin: ±3pp 동등
- 해석: GCN이 heterophily에 부적합 + baselines은 GCN 기반 condensation → GCN eval에서만 유리 → backbone sensitivity로 공개

#### Table 3 — Loss Ablation
- **Cora**: 모든 loss 조합이 86~90% 수렴 (spec_het − dm_only: -0.28 ~ +0.56pp) → homo에서 loss 무관
- **Actor**: spec_het이 dm_only 대비 **+3~9pp 이득**
  - r=0.05 random: raw=30.21 → spec_het=**38.54** (+8.33pp)
  - r=0.05 spectral_hetero: raw=29.66 → spec_het=**38.75** (+9.09pp)
- **spectral_hetero**: actor에서 best(40.42%), cora에서 worst(86.10%) → heterophily 특화

#### Dataset별 final best (GPRGNN eval)
| dataset | best acc | comp | config |
|---------|----------|------|--------|
| cora | **90.10** | 0.05 | het_only + random |
| citeseer | **82.74** | 0.01 | dm_only + random |
| squirrel | **51.45** | 0.01 | raw_subgraph + spec_importance |
| actor | **39.84** | 0.10 | spec_het + spec_importance |
| chameleon | **65.57** | 0.10 | raw_subgraph + random |
| wisconsin | **92.94** | 0.20 | raw_subgraph + spec_importance |

#### 논문 claim (권장 문구)
> "Our subgraph-based condensation achieves SOTA on both homophily and heterophily benchmarks under heterophily-capable evaluators (GPRGNN), with up to +33pp improvement. Under GCN evaluation, our method remains competitive on homophily and small heterophily datasets, consistent with GCN's known limitations on heterophily."

#### 논문 table 구조 권장
1. **Table 1 (main)**: 6 datasets × 3 comps × {Ours vs 4 baselines} on GPRGNN eval
2. **Table 2 (sensitivity)**: 동일 grid × GCN eval
3. **Table 3 (ablation)**: cora/actor × 5 loss × 3 node methods
4. **Figure**: compression sweep on GPRGNN eval

**SimGC 제외 방침**: 전 dataset 15~24%로 수렴 실패 → 논문 table에서 제거

### 결과 위치

- CSV 요약: `logs/student_test_log/<실험명>/results.csv`
- Teacher checkpoint: `logs/teacher_checkpoints/`
- 분석 노트북: `logs/check_results.ipynb`
- 24/25/26 세션 상세 로그: `SPECGC/session_25.md`
- Final tests 상세 분석: `SPECGC/final_test_0421.md`
