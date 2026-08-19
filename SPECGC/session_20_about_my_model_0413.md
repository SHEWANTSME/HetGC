# Session 20 — about_my_model_0413_questions_kjh (2026-04-13)

> Session 19(L_het 디버깅 + dm_only 발견)에서 이어지는 세션.
> 논문 기여 재검토 및 strong heterophily deep-dive.

## 1. Session 19 → 20 context 인수인계

Session 19에서 발견된 핵심 문제:
- **9 dataset 중 actor 1개만 L_spec/L_het/L_kd의 유의미한 기여 (+11.79pp)**
- 나머지 7개는 L_dm만으로 충분 → "Teacher-Guided Spectral Condensation" 서사 위협

세션 20의 목표: strong heterophily 가설 검증 + 논문 방향 재설정.

## 2. 핵심 질문/논의

### Q1. L_dm만으로 충분하면 contribution이 기각되는 것 아닌가?
- **answer**: 완전 기각은 아니나 "crucial"은 약화. scope 축소 + reframe 필요

### Q2. 현재 구조에서 현실적 pivot은?
- **제안 3가지**:
  - Option A: claim 축소 + 조건 명시 (저위험/저보상)
  - Option B: "Teacher-free Spectral Condensation" 재프레임 (중위험/중보상)
  - Option C: 방법론 피벗 (고위험, 시간상 비추천)

## 3. Strategy 20 실행 및 결과

### 설계
- **Datasets**: actor, roman-empire (22k), amazon-ratings (24k) → strong heterophily 3개
- **Grid**: 8 loss combos × 4 node methods × 5 seeds × comp=0.01 = **480 실험**
- **Teacher**: GPRGNN_original (shared_v2 cache, 누락시 auto-pretrain)

### 결과 (`ablation20_0413_0250/results.csv`, 480/480 SUCCESS)

#### 3-1. Teacher 상태 (모두 약함)
| dataset | teacher mean | seed범위 |
|---|---|---|
| actor | 19.40% | 11–25% |
| amazon-ratings | 20.97% | 9–36% |
| **roman-empire** | **4.52%** | 1–12% (18 classes, near-random) |

#### 3-2. actor + spectral_importance: Session 19 결과 완벽 재현
- dm_only = 27.97%
- spec_only = spec_het = **39.76%** (+11.79pp)
- het_only = 39.32% (+11.35pp)
- all_three = 37.68% (+9.71pp) ← KD 추가는 소폭 해로움

#### 3-3. ⚠️ 중대한 발견: actor "gap"이 과장된 숫자
- dm_only + **random** = 37.40% ← 진짜 baseline
- spec_only + spectral_importance = 39.76%
- **진짜 gap = +2.36pp** (+11.79pp는 weak baseline인 dm+spectral_importance 대비)
- 해석: **L_spec이 "독자적 정보"가 아니라 deterministic node selection의 취약점을 보정하는 regularizer**

#### 3-4. roman-empire: 가설 전면 기각
| node_method | dm_only | spec_het | all_three |
|---|---|---|---|
| **random** | **41.96** | **41.75** | **41.85** |
| degree | 22.89 | 22.99 | 23.71 |
| spectral_hetero | 22.00 | 21.83 | 22.02 |
| spectral_importance | 23.20 | 23.34 | 23.48 |

- random이 20pp 압승, loss combo는 어떤 method에서도 영향 없음 (std < 0.4pp)
- teacher 4.5%라 teacher-dependent 신호 쓸모없음

#### 3-5. amazon-ratings: 역패턴 (dm_only best)
- dm_only + random = **38.83%** (최고)
- 어떤 loss 추가도 -0.1~-0.8pp 해로움
- std < 0.5pp로 매우 안정

### Loss 영향력 지표 (std across 8 loss combos)
| dataset | node_method | loss_std | 해석 |
|---|---|---|---|
| **actor** | spectral_importance | **3.89** | loss가 결정적 |
| actor | random | 0.73 | random이 loss 효과 마스킹 |
| amazon/roman | 전체 | < 0.9 | loss 거의 무의미 |

## 4. Strategy 21 설계 (실행 대기)

### 가설
"좋은 node selection 하에서는 L_dm만으로 충분하지만, **압축률이 커지면 L_spec/L_het가 유의미하게 도움될 수 있다**"

### 설계 (`compare_advanced_strategies21.sh`)
- **Datasets (8)**: actor, chameleon, squirrel, roman-empire, amazon-ratings, wisconsin, cornell, flickr
- **Loss combos (4)**: dm_only, het_only, spec_only, spec_het (**λ_kd=0 고정**)
- **Node methods (4)**: random, degree, spectral_importance, spectral_hetero (flickr은 3개, spectral_hetero 제외)
- **Comp levels (5)**:
  - 대부분: 0.001, 0.005, 0.01, 0.03, 0.05 (극단 압축 집중)
  - wisconsin/cornell: 0.05, 0.1, 0.2, 0.3, 0.5
- **Seeds**: 42, 100, 200, 300, 400 (5개)
- **Student**: lr=0.01, wd=0.0005 **전 dataset 통일** (cross-dataset confound 제거)
- **Teacher**: GPRGNN_original cache 재사용 (λ_kd=0이라 KD 미사용, teacher_acc logging만)
- **Total: 3,100 실험** (7×4×4×5×5 + 1×4×3×5×5 = 2800 + 300)

### 주요 변경 (19/20번 대비)
- actor student_lr을 0.05 → 0.01로 통일 (15b tuning과 어긋나지만 cross-dataset 비교 fair하게)
- teacher pretrain 불필요 (모든 8 dataset 이미 cache 있음)
- flickr spectral_hetero 사전 제외 (OOM 확실)

## 5. 현재 논문 방향성 (세션 종료 시점)

### 가능한 3개 framing
1. **Narrow claim + 조건 명시**: "극단 heterophily + deterministic node selection에서 L_spec이 regularizer 역할"
2. **Teacher-free GC**: "L_kd 제거 시 spectral/het term만으로 condensation 가능" — practical selling point
3. **compression-rate-dependent**: 21번 결과가 가설 지지하면 "극단 압축에서 L_spec/L_het 필요" 서사

### 21번 실행 후 판단 기준
- 극단 압축(0.001)에서 `spec_het - dm_only > +3pp` 일관되게 관측 → framing 3 채택
- 관측 안되면 → framing 1 또는 2로 최종 수렴

## 6. 다음 세션 후보

1. **21번 실행 및 결과 분석** (최우선, 3,100 실험)
2. **21번 후 논문 서사 확정** + baseline 비교 실험 설계 (SimGC, GCond, SGDD 등)
3. **teacher-free 비교**: λ_kd=0 조건에서 타 GC method와 head-to-head

## 7. 관련 파일 포인터

- `logs/student_test_log/ablation19_0412_1322/results.csv` — Session 19 최종 (800 rows)
- `logs/student_test_log/ablation20_0413_0250/results.csv` — Session 20 (480 rows, strong hetero deep-dive)
- `scripts/compare_advanced_strategies20.sh` — strong heterophily 3-dataset 검증
- `scripts/compare_advanced_strategies21.sh` — compression × loss × node_method 3,100 grid
- `logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt/` — 8 heterophily dataset ckpt 모두 존재
- `session_19_debug_Lhet_0412.md` — 이전 세션 context
