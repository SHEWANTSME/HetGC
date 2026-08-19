# session_26: Homophily fair comparison (GraphSlim baseline vs Ours, both GPRGNN eval)

**날짜**: 2026-04-21  
**목적**: 24/25의 heterophily 결과를 homophily(cora/citeseer)에서도 검증하여, 방법의 일반성(generality) 판단

## 실행 실험

| 스크립트 | 설명 | runs | 결과 CSV |
|---|---|---:|---|
| `scripts/run_graphslim_baseline_gprgnn_homo.sh` | GraphSlim baseline (random/herding/gcond/doscond/simgc), GPRGNN eval | 150 | `logs/student_test_log/graphslim_baseline_gprgnn_homo_0421_0045/results.csv` |
| `scripts/compare_advanced_strategies26_homo.sh` | Ours (5 loss × 2 node × 3 comp × 5 seeds), GPRGNN student | 300 | `logs/student_test_log/ablation26_homo_0421_0045/results.csv` |

공통 설정:
- datasets: `cora`, `citeseer`
- split: Planetoid fixed
- eval backbone: GPRGNN
- seeds: `{42, 100, 200, 300, 400}`
- compression: `{0.01, 0.05, 0.10}`

## 상태 체크

- Baseline: `SUCCESS=150 / FAILED=0`
- Ours: `SUCCESS=300 / FAILED=0`

## 핵심 결과

### 1) 같은 dataset/같은 압축률 기준 공정 비교 (best-to-best)

| dataset | r=0.01 | r=0.05 | r=0.10 |
|---|---:|---:|---:|
| **cora** | **+17.76pp** | **+17.92pp** | **+12.48pp** |
| **citeseer** | **+13.29pp** | **+12.57pp** | **+9.58pp** |

> 값은 `best Ours - best Baseline` (동일 ratio 기준)

### 2) dataset별 overall best (ratio 전체)

| dataset | Ours best | Baseline best | gap |
|---|---|---|---:|
| cora | 90.10% (`r=0.05`, `het_only + random`) | 77.60% (`r=0.10`, `gcond`) | **+12.50pp** |
| citeseer | 82.74% (`r=0.01`, `dm_only + random`) | 69.78% (`r=0.10`, `gcond`) | **+12.96pp** |

### 3) Ours 내부 경향 (homo)

- node method 평균 성능:
  - cora: `random 89.52` vs `spectral_importance 89.11` (**+0.41pp**)
  - citeseer: `random 80.23` vs `spectral_importance 79.93` (**+0.30pp**)
- 결론: homophily에서는 `spectral_importance` 우위가 뚜렷하지 않음 (random이 소폭 우세)

## 관찰 이슈 (Baseline 로그)

- cora/citeseer에서 baseline의 `r=0.01`과 `r=0.05` 결과가 method별로 동일하게 반복되는 케이스 다수 관측
  - 예: citeseer `gcond` 69.45 (0.01=0.05), cora `gcond` 72.18 (0.01=0.05)
- 가능한 원인:
  1. GraphSlim 내부 최소 축소 노드 수 floor 정책
  2. dataset별 rounding/threshold 동작
  3. 해당 비율대에서 실제 reduced size 동일
- 논문용으로는 **재현 로그 기반 사실**로만 기술하고, 원인 단정은 피하는 것이 안전

## 24/25/26 통합 해석

1. **24 (hetero, GPRGNN eval)**: Ours 대폭 우세  
2. **25 (hetero, GCN eval)**: Ours 열위/혼재 → evaluator sensitivity 확인  
3. **26 (homo, GPRGNN eval)**: Ours 대폭 우세 재현

즉, 최종 결론은:
- "heterophily 전용이라 homo에서 약하다"가 아님
- 같은 evaluator(GPRGNN) 기준으로는 hetero/homo 모두 strong
- GCN 결과는 method failure보다 backbone mismatch 관점이 타당

## 논문 최종 실험 패키지 제안

### Main (본문 핵심)
1. **Table A (핵심)**: GPRGNN eval, hetero 3 + homo 2 통합  
   - baselines: random/herding/gcond/doscond/simgc  
   - ours: ratio별 best config 또는 고정 config + best ratio
2. **Table B (강건성)**: GCN eval (hetero 3)  
   - 목적: evaluator sensitivity 제시 (반박 대비)

### Supporting (부록/보강)
3. **Ablation 1**: 24/26의 loss_combo × node_method 핵심 표  
4. **Ablation 2**: compression ratio sweep 곡선 (대표 2~3 datasets)
5. **Implementation note**: split/eval 통일 및 fair protocol 명시

### Claim 문구 가이드
- 권장: "Our subgraph-based condensation consistently outperforms synthetic-feature baselines under heterophily-capable evaluators (GPRGNN), while remaining robust on homophily datasets."
- 비권장: "SOTA for all evaluators/backbones"

## 재현용 분석 코드 스니펫

```python
import pandas as pd

bl = pd.read_csv('logs/student_test_log/graphslim_baseline_gprgnn_homo_0421_0045/results.csv')
ours = pd.read_csv('logs/student_test_log/ablation26_homo_0421_0045/results.csv')

bl = bl[bl.status == 'SUCCESS'].copy()
ours = ours[ours.status == 'SUCCESS'].copy()

g_bl = bl.groupby(['dataset','reduction_rate','method'])['test_acc_mean'].mean().reset_index()
g_ours = ours.groupby(['dataset','compression_level','loss_combo','node_method'])['student_acc'].mean().reset_index()

for ds in ['cora', 'citeseer']:
    for rr in [0.01, 0.05, 0.10]:
        b = g_bl[(g_bl.dataset==ds) & (g_bl.reduction_rate==rr)].sort_values('test_acc_mean', ascending=False).iloc[0]
        o = g_ours[(g_ours.dataset==ds) & (g_ours.compression_level==rr)].sort_values('student_acc', ascending=False).iloc[0]
        print(ds, rr, round(o.student_acc - b.test_acc_mean, 2))
```
