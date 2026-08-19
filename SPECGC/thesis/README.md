# Thesis Deliverables — HetGC (Heterophily-Aware Graph Condensation)

본 디렉터리는 학위 논문을 위해 `final_test_{1,2,3}_0421.*` 실험 결과를 바탕으로
준비한 집필 자료와 재생성 스크립트의 모음이다.

## 구조

```
thesis/
├── README.md                    ← 이 파일
├── chapters/                    ← 각 장 본문 (markdown)
│   ├── abstract.md              ← 영문/한글 abstract
│   ├── ch3_methodology.md       ← HetGC 3-stage pipeline + 3 loss term
│   ├── ch4_experiments.md       ← Table 1/3/5, Figure 1/2/3
│   ├── ch5_analysis_discussion.md
│   └── appendix.md              ← hyperparameter, code-mapping, reproducibility
├── tables/                      ← 논문용 표 (md + latex)
│   ├── table1_main_gprgnn.{md,tex}
│   ├── table3_loss_ablation.{md,tex}
│   ├── table5_gcn_sensitivity.{md,tex}
│   ├── table6_efficiency.{md,tex}
│   ├── table7_dataset_stats.{md,tex}
│   └── summary_stats.md         ← prose용 집계 수치
├── figures/                     ← 논문용 그림 (pdf + png)
│   ├── fig1_compression_sweep_gprgnn.{pdf,png}
│   ├── fig2_compression_sweep_gcn.{pdf,png}
│   └── fig3_loss_ablation_actor.{pdf,png}
├── meeting/                     ← 교수님 미팅 자료
│   ├── 1pager.md
│   └── slides.md                (Marp 형식)
├── context/                     ← 작성 근거 (분석 노트)
│   └── 0427_context.md
└── scripts/                     ← 표/그림 재생성 스크립트
    ├── build_tables.py
    └── build_figures.py
```

## 논문 전체 구조 (6장)

| Chapter | 내용 | 상태 |
|---|---|---|
| Abstract | 영문/한글 핵심 요약 | OK `chapters/abstract.md` |
| 1. Introduction | GC 문제, heterophily 동기, contribution, roadmap | OK `ch1_introduction.md` |
| 2. Background & Related Work | GNN/GC 계보, spectral GT, GCRD 위치 비교 | OK `ch2_background.md` |
| 3. Methodology | HetGC 3-stage pipeline, 3 loss term, Proposition 1+2 | OK `ch3_methodology.md` |
| 4. Experiments | Table 1/3/5, Figure 1/2/3/4, APPNP cross-eval, h(G) 보존 | OK `ch4_experiments.md` |
| 5. Analysis & Discussion | heterophily 이점, backbone-mismatch (3 evaluator), limitation | OK `ch5_analysis_discussion.md` |
| 6. Conclusion & Future Work | sparse-only, GCRD 비교, backbone-agnostic | OK `ch6_conclusion.md` |
| Appendix | hyperparameter, code-mapping, lambda sweep, h(G) 측정 | OK `appendix.md` |

> 본 학위논문의 **모든 chapter 가 완성**되었다. Ch 1 / 2 / 6 은 문헌·위치·결론
> 중심이며, Ch 3 / 4 / 5 + Appendix 는 method / 실험 / 분석 중심이다.

## 주요 수치 한눈에

### Table 1 (GPRGNN evaluator, main result)

- 승률: **18 / 18** dataset-compression 조합
- 평균 gap: **+18.61 pp**
- Median gap: +16.46 pp
- 최대 gap: +33.53 pp (wisconsin r=0.05)
- 최소 gap: +7.88 pp

### Table 5 (GCN evaluator, sensitivity)

- 승률: 4 / 18 (평균 -2.95 pp, median -2.20 pp)
- high compression (r=0.10) 에서 cora/citeseer 재역전
- chameleon 만 -5 ~ -9 pp 큰 열위 (backbone mismatch 극단)

### Table 3 (Loss ablation, cora / actor)

- **Cora (homo)**: 모든 loss 조합 86–90 % 수렴 → method 의 **정합성** 입증
- **Actor (hetero)**: spec_het 가 dm_only 대비 **+5–9 pp** → method 의 **component 기여도** 입증

### Dataset별 best (GPRGNN eval)

| dataset | best acc | comp |
|---------|---------|------|
| cora | **90.10** | 0.05 |
| citeseer | **82.74** | 0.01 |
| squirrel | **51.45** | 0.01 |
| actor | **39.84** | 0.10 |
| chameleon | **65.57** | 0.10 |
| wisconsin | **92.94** | 0.20 |

## 재생성 방법

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
/home/vscode/.pyenv/versions/3.9.12/envs/myenv/bin/python thesis/scripts/build_tables.py
/home/vscode/.pyenv/versions/3.9.12/envs/myenv/bin/python thesis/scripts/build_figures.py
```

모든 table/figure 가 `thesis/tables` 와 `thesis/figures` 에 재생성된다.

## 원본 CSV 경로

| 파일 | 용도 |
|------|------|
| `logs/student_test_log/final_test1_baseline_0421_0540/results.csv` | Table 1 baseline |
| `logs/student_test_log/final_test1_ours_0421_0541/results.csv` | Table 1 HetGC, Figure 1 |
| `logs/student_test_log/final_test2_baseline_0421_1358/results.csv` | Table 5 baseline |
| `logs/student_test_log/final_test2_ours_0421_0841/results.csv` | Table 5 HetGC, Figure 2 |
| `logs/student_test_log/final_test3_0421_1212/results.csv` | Table 3, Figure 3 |

## 논문 방어 Quick Reference

핵심 수치와 방어 논리는 각 장에 정리되어 있으나, 요약:

1. **"왜 GPRGNN 만 강한가?"** → Random / Herding baseline 도 GPRGNN eval 에서
   HetGC 에 15 ~ 30 pp 밀림. "GPRGNN 덕" 이 아님. (Table 1, Ch 5.2)
2. **"GCN 에서 지는 이유?"** → GCond / DosCond 는 GCN inner-loop 로 synthetic
   feature 생성 → backbone-specialized. HetGC 는 real subgraph preservation
   → GPRGNN propagation 필요. (Ch 5.2)
3. **"Method 가 너무 단순하지 않나?"** → simplicity 가 강점. 단일 1,000-epoch
   loop. teacher-free / KD-free 로 reproducibility 우위. **18 / 18 우승 + 평균
   +18.6 pp** 의 empirical 결과로 충분 (학위논문 기준).
4. **"L_spec / L_het 가 정말 효과 있나?"** → Actor 에서 dm_only 대비 +5–9 pp
   (Table 3). homophily 에서는 neutral. component 기여도 입증.
5. **"대규모 그래프는?"** → Flickr OOM. sparse path 구현이 future work.
   sparse / dense 동치성은 Appendix B 에서 실증 (diff = 0.000 pp).
