# session_25: Fair comparison — GraphSlim baseline with unified split & GPRGNN/GCN eval

**날짜**: 2026-04-16 ~ 2026-04-21
**목적**: GraphSlim baseline과 공정한 비교 환경 구축, GPRGNN vs GCN eval 교차 검증, homophily 검증 준비

## 배경

19~22번 실험은 SPECGC 기본 split(cv_kfold=10)을 사용했으나, GraphSlim(GCond/DosCond/Random/Herding/SimGC)은 geom-gcn split을 기본으로 한다. 논문용 공정 비교를 위해 **같은 train/test split에서 같은 eval model** 기준 비교가 필요했다.

## 수행 작업

### 1. GraphSlim 환경 구축 (`/workspaces/SPEC_GC_KJH97/GraphSlim`)

- `graphslim_env` 가상환경 생성, numba/packaging/pyfpgrowth/matplotlib/scikit-fuzzy 설치
- DGL 호환성 문제 해결 (`pip install dgl==0.9.1`)
- **GPRGNN eval 지원 추가**: `graphslim/models/gprgnn.py` 신규 작성 (APPNP 패턴 + learnable gamma)
- heterophily 데이터셋 로딩 추가: WikipediaNetwork(squirrel/chameleon), Actor
- 2D mask (geom-gcn splits) → 1D 변환 (split 0 선택)
- CUDA device 버그 수정: `CUDA_VISIBLE_DEVICES` + `cuda:0` 일치시킴

#### 재현 커맨드 요약
```bash
# GraphSlim env
cd /workspaces/SPEC_GC_KJH97/GraphSlim
python -m venv ../graphslim_env
source ../graphslim_env/bin/activate
pip install -e .
pip install dgl==0.9.1 numba packaging pyfpgrowth matplotlib scikit-fuzzy

# SPECGC env
cd /workspaces/SPEC_GC_KJH97/SPECGC
pyenv activate myenv
```

### 2. SPECGC split argparse화

- `run_strategy_with_student.py`: 기존 하드코딩(`override_fixed_split=1`, `cv_kfold=10` 등)을 argparse로 이동
- 기존 하드코딩 라인은 주석 보존 (사용자 요청)
- `--student_model_type` argparse 추가 (gcn/gprgnn/asgc 선택 가능, 25번부터 사용)

### 3. 4개 실험 스크립트 실행

| 스크립트 | Eval Model | # Runs | 결과 CSV |
|---------|-----------|--------|---------|
| `run_graphslim_baseline.sh` | GPRGNN | 225 | `logs/student_test_log/graphslim_baseline_0415_0741/results.csv` |
| `run_graphslim_baseline_gcn_split.sh` | GCN | 225 | `logs/student_test_log/graphslim_baseline_gcn_split_0416_0700/results.csv` |
| `compare_advanced_strategies24_split_unified.sh` | GPRGNN (ours) | 450 | `logs/student_test_log/ablation24_split_0416_0432/results.csv` |
| `compare_advanced_strategies25_split_gcn.sh` | GCN (ours) | 450 | `logs/student_test_log/ablation25_split_gcn_0416_0701/results.csv` |

모두 geom-gcn split 0 기준, seeds ∈ {42, 100, 200, 300, 400}, r ∈ {0.01, 0.05, 0.10}.

## 핵심 발견

### 1. Cross-architecture transfer gap (GPRGNN eval − GCN eval, 평균)

| Method | squirrel | actor | chameleon | Avg |
|--------|----------|-------|-----------|-----|
| BL-random | +2.48pp | +0.79pp | +5.75pp | +3.01pp |
| BL-herding | +3.89pp | +0.29pp | +3.61pp | +2.60pp |
| BL-gcond | +2.19pp | +1.86pp | +2.64pp | +2.23pp |
| BL-doscond | -0.49pp | +1.76pp | +2.73pp | +1.34pp |
| BL-simgc | -0.68pp | +0.38pp | +0.20pp | -0.04pp |
| **Ours-best** | **+22.46pp** | **+12.74pp** | **+36.14pp** | **+23.78pp** |

→ Ours의 condensed graph는 **GPRGNN-specialized**. Real subgraph structure는 learnable propagation으로만 활용 가능.

### 2. GPRGNN eval (fair comparison) — Ours 압도적 승리

| dataset | r=0.01 | r=0.05 | r=0.10 |
|---------|--------|--------|--------|
| squirrel | +24.63pp | +15.15pp | +14.65pp |
| actor | +10.21pp | +7.89pp | +8.49pp |
| chameleon | +26.73pp | +23.54pp | +26.17pp |

(best Ours − best Baseline; 모든 baseline 포함)

### 3. GCN eval — Ours 소폭 열위

| dataset | r=0.01 | r=0.05 | r=0.10 |
|---------|--------|--------|--------|
| squirrel | -2.03pp | -2.10pp | +1.57pp |
| actor | -2.45pp | -1.51pp | -1.90pp |
| chameleon | -9.04pp | -6.53pp | -5.13pp |

**해석**: GCN은 heterophily에 부적합. Baselines(GCond/DosCond)은 GCN 기반 condensation으로 GCN-friendly synthetic feature 생성 → GCN eval에서만 유리.

## 논문 서사 결론 (Q1 답변)

**Yes, contribution can still hold**. 핵심 프레이밍:

1. **Subgraph-based vs synthetic-feature-based** 차이가 본질적 기여
2. **Same eval model** 비교가 GC 논문의 standard practice → GPRGNN eval 기준 Ours SOTA
3. **model-free baseline (Random/Herding)도 GPRGNN eval에서 15~30pp 열세** → "GPRGNN 덕"이 아님을 입증
4. GCN eval 열위는 "GCN이 heterophily에 부적합"하기 때문 (condensation 품질이 아닌 eval model 한계)

### GCN eval 약점을 논문에서 다루는 방법 (Q2 답변)

**논점**: GCN eval에서 Ours가 baseline보다 약간 낮게 나옴. 이를 숨겨야 하나?

**답변**: 숨기지 말고 분리 제시. 오히려 **"evaluator–objective alignment"** 분석의 근거로 활용.

- Main claim: "**모든 GNN에서 1등**"이 아니라 "**heterophily-aware condensation이 heterophily-capable evaluator에서 SOTA**"
- GCN 결과는 "backbone sensitivity analysis" 또는 "robustness study"로 별도 테이블에 배치
- 정직한 한계 기술: "Our gains are most pronounced under evaluators that can leverage heterophily; under standard GCN, gains diminish or reverse, consistent with GCN's low-pass bias"
- 리뷰어에게 오히려 **방어력 강화**: GPRGNN 단독 결과만 내면 "evaluator가 편향됐다"고 공격 받음 → GCN 포함이 더 안전

### raw_subgraph node selection ablation 필요성 (Q3 논의)

24번 결과에서 raw_subgraph의 node_method 선택에 따른 성능 편차가 큼:

| dataset | comp | random vs spectral_importance gap |
|---------|------|-----------------------------------|
| chameleon | 0.01 | **+22.68pp** (random 압도) |
| chameleon | 0.05 | **+25.57pp** (random 압도) |
| squirrel | 0.01 | **-7.65pp** (spec_imp 우세) |
| squirrel | 0.05 | **+6.70pp** (random 우세) |
| actor | 0.01 | **+6.08pp** (random 우세) |
| actor | 0.05 | **-4.09pp** (spec_imp 우세) |

**chameleon + spectral_importance**: 전 조합이 35~36%에 고착 (seed 무관, std≈0). deterministic node selection이 극소수 노드에서 class bias 유발 추정.

**결론**: 필수는 아니나 논문 보충자료로 가치 있음. 우선순위는:
1. (완료) GPRGNN eval fair comparison: 24번
2. (완료) GCN eval sensitivity: 25번
3. (진행중) Homophily 검증: 26번
4. (후순위) raw_subgraph × 4 node methods ablation: 필요 시 추가

## 추후 실험 (26번 — homophily)

heterophily에서만 통하는 narrow claim이 아니라 general method임을 증명하기 위해:

| 스크립트 | 목적 | # Runs |
|---------|------|--------|
| `run_graphslim_baseline_gprgnn_homo.sh` | GraphSlim + GPRGNN on cora/citeseer | 150 |
| `compare_advanced_strategies26_homo.sh` | Ours + GPRGNN on cora/citeseer | 150 |

- **Split**: Planetoid fixed (20/class train, 500 val, 1000 test)
- **Goal**: homophily에서도 Ours > Baselines (GPRGNN eval 기준)

### 26번 해석 시나리오
- **Case A** (Ours > Baselines on homo too): heterophily-only가 아니라 general GC → claim 확장 가능
- **Case B** (Ours ≈ Baselines on homo): "heterophily-specialized" 서사 유지, 24/25 결과에 narrow scope로 집중
- **Case C** (Ours < Baselines on homo): subgraph-based 접근이 homophily 특화 synthetic feature baseline 대비 불리할 가능성 → limitation 섹션에 정직하게 기술

### 후속 실험 후보 (27번 이후, 우선순위 순)
1. **Ablation: raw_subgraph × node_method** — 4 node methods(random/degree/spectral_importance/spectral_hetero) 비교
2. **Backbone sensitivity** — GPRGNN/GCN 외 추가 eval (H2GCN, FAGCN 등) 1~2개 포함 시 cross-architecture 주장 강화
3. **Homophily 확장** — pubmed까지 포함한 homo 3종 GPRGNN/GCN eval 풀세트
4. **Compression sweep on homo** — 0.001~0.10 전 구간

## 관련 파일

**Code**:
- `/workspaces/SPEC_GC_KJH97/GraphSlim/graphslim/models/gprgnn.py` (신규)
- `/workspaces/SPEC_GC_KJH97/GraphSlim/graphslim/config.py` (수정)
- `/workspaces/SPEC_GC_KJH97/GraphSlim/graphslim/dataset/loader.py` (수정)
- `/workspaces/SPEC_GC_KJH97/SPECGC/run_strategy_with_student.py` (split argparse화)

**Scripts**:
- `scripts/run_graphslim_baseline.sh`, `scripts/run_graphslim_baseline_gcn_split.sh`
- `scripts/compare_advanced_strategies24_split_unified.sh`, `scripts/compare_advanced_strategies25_split_gcn.sh`
- `scripts/run_graphslim_baseline_gprgnn_homo.sh`, `scripts/compare_advanced_strategies26_homo.sh` (신규)

**Results CSVs**:
- `logs/student_test_log/graphslim_baseline_0415_0741/results.csv` (225 rows) — GraphSlim + GPRGNN eval
- `logs/student_test_log/graphslim_baseline_gcn_split_0416_0700/results.csv` (225 rows) — GraphSlim + GCN eval
- `logs/student_test_log/ablation24_split_0416_0432/results.csv` (450 rows) — Ours + GPRGNN
- `logs/student_test_log/ablation25_split_gcn_0416_0701/results.csv` (450 rows) — Ours + GCN

## 분석 재현 스니펫 (3-way comparison)

```python
import pandas as pd

# Load all 4 experiments
bl_gpr = pd.read_csv('logs/student_test_log/graphslim_baseline_0415_0741/results.csv')
bl_gcn = pd.read_csv('logs/student_test_log/graphslim_baseline_gcn_split_0416_0700/results.csv')
ours_gpr = pd.read_csv('logs/student_test_log/ablation24_split_0416_0432/results.csv')
ours_gcn = pd.read_csv('logs/student_test_log/ablation25_split_gcn_0416_0701/results.csv')

# Ours: group by (dataset, comp, loss_combo, node_method)
g_ours_gpr = ours_gpr.groupby(
    ['dataset','compression_level','loss_combo','node_method']
)['student_acc'].agg(['mean','std']).round(2)

# Baseline: group by (dataset, rr, method)
g_bl_gpr = bl_gpr.groupby(
    ['dataset','reduction_rate','method']
)['test_acc_mean'].agg(['mean','std']).round(2)

# Cross-arch gap = GPRGNN − GCN for same method/config
# (best config per dataset 기준 비교 권장)
```

## 다음 세션 시작 시 체크리스트

1. 26번 실험 완료 여부 확인 (`logs/student_test_log/graphslim_baseline_gprgnn_homo_*/`, `ablation26_homo_*/`)
2. 26번 결과로 homophily claim 확장 가능성 평가 (Case A/B/C 판정)
3. raw_subgraph × node_method ablation 필요성 재확인
4. 논문 outline 초안: main table 구성안 확정
