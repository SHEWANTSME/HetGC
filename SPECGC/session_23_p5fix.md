# Session 23 — P5 Fix: spectral_coeffs 초기값 실험 (2026-04-14)

> Session 22(raw_subgraph 발견: σ(1) attenuation이 squirrel에서 -5.34pp 손해) → **Session 23(P5 fix 실험)** 로 이어지는 세션.

---

## 0. TL;DR

**가설**: `spectral_coeffs` 초기값 1.0 → σ(1)=0.731이 sparse subgraph를 dense-ish로 변환하여 구조를 파괴함.
초기값을 5.0 (σ≈0.993) 또는 10.0 (σ≈1.0)으로 올리면:
1. dm_only ≈ raw_subgraph (attenuation 손상 해소)
2. spec_het > raw_subgraph (진짜 구조 학습 드러남)

---

## 1. 배경 — 왜 이 실험이 필요한가

### 22번에서 발견된 문제

`SpectralSubgraphSampler.forward()`에서 adjacency를 재구성할 때:

```
A_syn = I − U · diag(λ · σ(spectral_coeffs)) · Uᵀ
```

`spectral_coeffs`는 `nn.Parameter(torch.ones(k))`로 초기화됨.
σ(1.0) = 0.731이므로, 모든 eigenvalue가 **27% 축소**된 상태로 시작.

이 축소 효과:
- 원래 0이었던 adjacency 엔트리가 비영 값으로 채워짐 (low-rank reconstruction의 특성)
- sparse subgraph → dense-ish adjacency로 변환
- squirrel에서 -5.34pp 성능 하락의 원인

### dm_only에서 이 문제가 특히 심각한 이유

| Loss | adj_syn gradient | spectral_coeffs 학습? |
|------|-----------------|---------------------|
| dm_only | ❌ (adj 안 씀) | **아니오 — 초기값 고정** |
| spec_het | ✅ (L_spec, L_het) | **예 — 학습됨** |

dm_only는 feature만 최적화하므로, `spectral_coeffs`는 **영원히 초기값 1.0에 머묾**.
즉 dm_only의 adjacency = σ(1)=0.731로 영구 attenuation된 그래프.

### 초기값별 σ 값

| init | σ(init) | eigenvalue 보존율 | 의미 |
|------|---------|-----------------|------|
| 1.0 | 0.731 | 73.1% | 현재 기본값 (27% 손실) |
| 5.0 | 0.993 | 99.3% | near-raw |
| 10.0 | 0.99995 | ≈100% | 사실상 raw |

---

## 2. 실험 설계

### Grid

```
Datasets (2):      squirrel, actor
Init values (3):   1.0, 5.0, 10.0
Comp levels (4):   0.01, 0.03, 0.05, 0.10
Loss combos (3):   raw_subgraph, dm_only, spec_het
Node methods (2):  random, spectral_importance
Seeds (5):         42, 100, 200, 300, 400
```

### 실험 수

- **raw_subgraph** (init-independent): 2 × 4 × 1 × 2 × 5 = **80**
- **dm_only + spec_het × 3 inits**: 2 × 4 × 2 × 2 × 5 × 3 = **480**
- **Total: 560 실험**

### 코드 수정

`models/advanced_condensation_strategies.py`:
```python
_init_val = getattr(self.args, 'spectral_coeffs_init', 1.0) if self.args else 1.0
self.spectral_coeffs = nn.Parameter(
    torch.full((len(self.selected_indices),), _init_val, device=device)
)
```

`run_strategy_with_student.py`:
```python
parser.add_argument('--spectral_coeffs_init', type=float, default=1.0)
```

---

## 3. 검증 기준 (실험 완료 후 판정)

### Primary Questions (3개)

**Q1**: `dm_only(init=5/10) ≈ raw_subgraph` 인가?
- YES → σ(1) attenuation이 22번 squirrel 손상의 원인 **확정**
- NO → 다른 원인 존재 (low-rank reconstruction 자체의 문제?)

**Q2**: `spec_het(init=5/10) > raw_subgraph` 인가?
- YES → L_spec/L_het의 **진짜 구조 학습 기여 입증** (22번에서 못 본 것)
- NO → spectral loss는 reconstruction damage 복구만 가능, 독자적 가치 없음

**Q3**: `spec_het(init=5/10) > spec_het(init=1)` 인가?
- YES → init 개선만으로도 전체 파이프라인 성능 향상
- NO → init은 dm_only에만 영향, spec_het는 어차피 coeffs를 학습하므로 도달점 동일

### 판단 트리

```
Q1=YES + Q2=YES → 🎉 "Spectral Refinement" 서사 부활
   → init=5.0을 기본값으로 채택
   → 논문: "proper initialization enables genuine spectral structure learning"
   
Q1=YES + Q2=NO  → raw_subgraph가 최강 baseline
   → spectral reconstruction 자체를 제거하는 방향 (simpler model)
   → 논문: "subgraph selection + feature tuning suffices"
   
Q1=NO           → low-rank reconstruction 자체의 한계
   → P2 수식 재정의 (L_syn = I - adj_syn으로 Laplacian 직접 추출) 실험 필요
   → sigmoid gate 자체를 identity로 교체하는 추가 실험
```

---

## 4. 실행

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
pyenv activate myenv
bash scripts/compare_advanced_strategies23.sh
```

- GPU: cuda:1
- 예상 시간: 22번(1050 실험)이 ~X시간이었으므로, 560 실험은 약 절반
- 결과: `logs/student_test_log/ablation23_*/results.csv`

---

## 5. 결과 (2026-04-14)

### 5-1. 기본 정보

- CSV: `logs/student_test_log/ablation23_0414_0720/results.csv` (560 rows)
- **100% SUCCESS, 0 FAILED, 0 COLLAPSE**
- Grid: 2 datasets × 4 comps × 3 losses × 2 methods × 5 seeds + init 3종 = 560

### 5-2. Q1 판정: dm_only(init=5/10) ≈ raw_subgraph? → 🔴 **NO**

**init을 바꿔도 dm_only와 raw_subgraph의 격차가 전혀 줄지 않는다.**

#### squirrel: dm_only - raw_subgraph (pp)

| comp | node_method | init=1 | init=5 | init=10 |
|------|-------------|--------|--------|---------|
| 0.01 | random | -1.72 | -1.72 | -1.69 |
| 0.01 | spectral_imp | -4.45 | -4.49 | -4.45 |
| 0.03 | random | -2.92 | -3.00 | -2.65 |
| 0.03 | spectral_imp | -5.22 | -5.45 | -5.18 |
| 0.05 | random | -7.48 | -7.29 | -7.56 |
| 0.05 | spectral_imp | -2.38 | -2.26 | -2.15 |
| 0.10 | random | -8.76 | -8.56 | -8.41 |
| 0.10 | spectral_imp | -6.91 | -6.64 | -6.72 |

**전체 평균:**
- init=1: -4.98pp
- init=5: -4.93pp (차이 +0.05pp)
- init=10: -4.85pp (차이 +0.13pp)

→ σ(1)=0.731 → σ(10)=0.99995로 바꿔도 gap이 **0.13pp밖에 줄지 않음**. 22번에서 관찰한 -5.34pp 손해는 σ(init) attenuation이 원인이 아니었음.

#### actor: dm_only - raw_subgraph (pp)

- init=1: -0.03pp / init=5: -0.02pp / init=10: -0.04pp → 원래 gap이 없었으므로 init 무관.

### 5-3. Q2 판정: spec_het(init=5/10) > raw_subgraph? → ⚠️ **미미 (squirrel), YES (actor)**

#### spec_het - raw_subgraph (pp)

| dataset | init=1 | init=5 | init=10 |
|---------|--------|--------|---------|
| squirrel | +0.34pp (4/8 positive) | +1.08pp (6/8) | +0.12pp (5/8) |
| actor | +2.72pp (7/8 positive) | +2.17pp (6/8) | +2.15pp (6/8) |

- squirrel: init과 무관하게 spec_het ≈ raw_subgraph (+0~1pp, 방향 불안정)
- actor: init과 무관하게 spec_het > raw_subgraph (+2~3pp, 방향 대체로 일관)

### 5-4. Q3 판정: spec_het(init=5/10) vs spec_het(init=1)? → **NO (무의미)**

#### 전체 평균 요약

| dataset | init | dm_only | spec_het | raw_subgraph |
|---------|------|---------|----------|-------------|
| squirrel | 1.0 | 40.24% | 45.56% | 45.22% |
| squirrel | 5.0 | 40.29% | **46.30%** | (동일) |
| squirrel | 10.0 | 40.36% | 45.33% | (동일) |
| actor | 1.0 | 35.78% | **38.52%** | 35.81% |
| actor | 5.0 | 35.79% | 37.98% | (동일) |
| actor | 10.0 | 35.77% | 37.96% | (동일) |

- squirrel: init=5에서 spec_het가 +0.74pp 소폭 상승, init=10에서는 -0.23pp로 오히려 하락
- actor: init=5/10 모두 spec_het가 -0.54pp 소폭 하락
- **init 변경은 spec_het 성능에 실질적 영향 없음.** coeffs가 어차피 학습되므로 도달점이 비슷.

### 5-5. 판단 트리 결론

```
Q1 = NO → σ(init) attenuation이 원인이 아님
```

**22번에서 발견한 squirrel dm_only << raw_subgraph (-5pp) 현상의 진짜 원인은 σ(1)=0.731 attenuation이 아니라, low-rank spectral reconstruction 자체의 구조적 한계.**

`A' = I - U·diag(λ·σ(c))·Uᵀ`에서 σ(c)를 아무리 1에 가깝게 만들어도:
- 이 식은 **선택된 k개 eigenvector만으로 adjacency를 재구성**하는 것
- k < n이면 **필연적으로 low-rank approximation** → 원래 0이었던 엔트리가 non-zero가 됨
- 이것이 sparse graph를 dense-ish로 변환하는 본질적 원인
- σ(c)의 값은 scale만 조절할 뿐, low-rank 구조 자체를 바꾸지 못함

### 5-6. 추가 발견: dm_only의 init 무반응 현상

dm_only에서 spectral_coeffs는 **학습되지 않는다** (L_dm은 adj 경유 gradient가 없으므로).
그래서 init=1이면 σ(1)=0.731, init=10이면 σ(10)≈1.0으로 **다른 adjacency**를 student에게 줘야 하는데, 결과가 거의 동일.

이것은 **`A' = I - U·diag(λ·σ(c))·Uᵀ`에서 σ(c)의 차이가 actual adjacency에 큰 변화를 주지 못한다**는 뜻.
Eigenvalue λ가 이미 [0, 2] 범위이므로, 0.731배와 1.0배의 차이는 L = UΛUᵀ → A = I-L 변환 후 adjacency 구조에 미미한 영향만 줌.

한편 raw_subgraph(원본 adjacency)와의 격차가 크다는 것은:
- low-rank approximation 자체의 정보 손실이 지배적
- k개 eigenvector로는 원본 sparse 구조를 복원할 수 없음

---

## 6. 종합 해석 및 다음 스텝

### 확정된 사실

1. **squirrel dm_only << raw_subgraph는 σ(init) 문제가 아니라 low-rank reconstruction 문제**
2. **init 변경은 dm_only에도, spec_het에도 실질적 영향 없음**
3. **actor에서의 spec_het > raw_subgraph (+2~3pp)는 init과 무관한 genuine gain**

### 논문 서사 영향

- ❌ P5 "초기값 개선"은 contribution이 아님 — init을 바꿔도 아무것도 달라지지 않음
- ✅ **"low-rank spectral reconstruction은 sparse graph에서 구조적 한계가 있다"** → 이것이 진짜 finding
- ✅ **actor에서의 L_spec/L_het genuine gain (+2~3pp)은 robust** → init 변화에 불변

### 가능한 다음 실험 (우선순위)

1. **spectral reconstruction 자체를 제거한 모델**: raw_subgraph + L_spec/L_het 직접 적용
   - 현재: `forward()`가 `I - UΛUᵀ`로 adj_syn 생성 → L_spec이 adj_syn을 최적화
   - 대안: `forward()`가 raw adj 반환 + adj에 직접 learnable perturbation 추가
   - 이렇게 하면 low-rank 한계 없이 L_spec/L_het가 원본 구조 위에서 학습 가능

2. **Baseline 비교** (SimGC/GCond/SGDD): raw_subgraph + feat tuning의 positioning 확인

3. **P2 수식 정리**: 논문 제출 전 필수 (결과는 안 바뀌지만 수학적 정직성)

---

## 7. 파일 포인터

- Script: `scripts/compare_advanced_strategies23.sh`
- Results: `logs/student_test_log/ablation23_0414_0720/results.csv` (560 rows, 100% SUCCESS)
- 이전 결과: `logs/student_test_log/ablation22_0414_0216/results.csv` (비교 대상)
- 코드 수정: `models/advanced_condensation_strategies.py` (spectral_coeffs init), `run_strategy_with_student.py` (argparse)
