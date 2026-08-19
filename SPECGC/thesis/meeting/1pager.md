# HetGC — Heterophily-Aware Graph Condensation

**연구 1-Pager** · 학위논문 진행 보고용 · 발표 시간 5–10 분 안에 훑을 수 있도록 구성

---

## 1. Motivation (왜 이 연구를 하는가?)

GNN 학습은 노드·엣지 수 증가에 따라 비용이 폭증한다. 이를 줄이기 위한
**Graph Condensation (GC)** 은 원본 그래프를 작은 합성 그래프로 압축한 뒤 그 위에서
GNN 을 학습한다. 그러나 **기존 GC method 는 모두 GCN 을 inner-loop 로 가정**
하므로 다음과 같은 한계를 갖는다.

- 합성 노드 feature 를 GCN gradient 로 만든다 → low-pass propagation 에 편향
- Heterophily 그래프 (이웃 노드가 다른 클래스인 graph) 의 high-frequency 신호를
  보존하지 못한다
- 결과적으로 chameleon 같은 강한 heterophily 그래프에서 정확도가 **65 % (full
  GNN) → 33 % (GCond)** 로 급락

---

## 2. Problem Statement (해결하려는 문제)

> **"Heterophily 그래프에서 정확도를 보존하는 graph condensation 방법은 무엇인가?"**

기존 GC 연구는 cora / citeseer 등 homophily 벤치마크에 집중되어 있고, heterophily
환경은 거의 다뤄지지 않았다. 본 연구는 이 공백을 채운다.

---

## 3. Our Idea (3 줄 요약)

1. **합성 인접행렬 만들지 말고** 원본의 induced subgraph 를 그대로 보존하자
   (real-edge preservation)
2. **GCN inner-loop 없이** 클래스 조건부 raw feature 통계만 매칭하자 (backbone-free
   distribution matching)
3. **Heterophily 보존을 위한 두 손실** 추가: Laplacian power moment + cross-class
   edge fraction

---

## 4. Method — HetGC 3-Stage Pipeline

```
G = (A, X, Y)
    │
    ▼
[Stage 1] Spectral Node Selection
    L = I − D^(−1/2) A D^(−1/2),  truncated eigh (η=0.95)
    score(i) = sum over k of |U_K[i,k]|^2 · g(λ_k)
    V_s ← top-n_s,   n_s = max(rN, 3C, 10)
    │
    ▼
[Stage 2] Real Subgraph Extraction       ★ 핵심 차별점
    A_sub = A[V_s, V_s],  X_sub = X[V_s],  Y_sub = Y[V_s]
    │
    ▼
[Stage 3] Heterophily-Aware Loss Optimization
    L = L_dm  +  λ_spec · L_spec  +  λ_het · L_het

    L_dm   : class-conditional feature moment matching (raw X, no GNN)
    L_spec : Tr(L^2) + 0.5·Tr(L^3) + 0.3·||L||_F  (Tr(L^3) capture high-freq asym)
    L_het  : (h(G_syn) − h(G_orig_sub))^2,  h = cross-class edge fraction
    │
    ▼
[Output]  G' = (A', X̃', Y_sub)  →  Student GPRGNN 학습 → 원본 test set 평가
```

**Teacher / KD 사용하지 않음**. 단일 1,000-epoch gradient loop, simple Adam.

---

## 5. Result (한눈에)

- **6 datasets × 3 compression × 5 seeds = 270 main runs** (+ ablations)
- **GPRGNN evaluator 기준 18 / 18 조합 모두 우승**, 평균 **+18.6 pp**
- 최대 +33.5 pp (Wisconsin), 최소 +7.9 pp (Actor r=0.05)

| dataset | HetGC best | 최강 baseline | 격차 |
|---|---|---|---|
| squirrel | 51.45 | 26.82 (Random) | **+24.6** |
| chameleon | 58.86 | 32.13 (GCond) | **+26.7** |
| actor | 39.84 | 31.35 (DosCond) | **+8.5** |
| wisconsin | 90.59 | 57.06 (Herding) | **+33.5** |
| cora | 90.10 | 72.18 (GCond) | **+17.9** |
| citeseer | 82.74 | 69.45 (GCond) | **+13.3** |

**Loss ablation (정합성 입증)**

- Cora (homo): 모든 loss 조합 ~89 % 수렴 → method 가 안정적
- Actor (hetero): spec_het 가 dm_only 대비 **+5 ~ +9 pp** → 두 spectral / het 손실
  의 component 기여 입증

---

## 6. Limitation & Roadmap

- **GCN evaluator 에서는 평균 -3 pp 열위**: backbone mismatch 로 해석. 자세한
  분석은 논문 §5.2.
- **Flickr 같은 대규모 (n ≥ 90 K) 그래프 OOM**: 일부 dense matrix 연산 의존.
  Sparse-only pipeline 으로 해결 가능 (next step).
- 향후 (i) GCN-friendly refinement 옵션, (ii) cross-architecture robustness, (iii)
  더 큰 그래프 지원 으로 확장 예정.

---

## 7. Discussion Questions (교수님께 결정/조언 받고 싶은 것)

1. **논문 포지셔닝**: "Heterophily-aware GC 의 첫 시도" 를 어디에 투고하면 좋을지
   (학위논문 + journal/conference 동시 진행 가능?)
2. **확장 우선순위**: Flickr 지원 (sparse path) 과 GCN-friendly refinement 중
   어느 쪽이 학위논문에 더 결정적인가?
3. **추가 실험 필요 여부**: 현재 6 dataset / 5 seed / 3 compression 으로 충분한지
   (chameleon σ 가 일부 큰 점 등)

---

## 부록: 결과 / 코드 위치

- 논문 chapters: `SPECGC/thesis/chapters/`
- Tables: `SPECGC/thesis/tables/`
- Figures: `SPECGC/thesis/figures/`
- 실험 스크립트: `SPECGC/scripts/final_test{1,2,3}_*0421.sh`
- 실험 결과 CSV: `SPECGC/logs/student_test_log/final_test{1,2,3}_*/results.csv`
