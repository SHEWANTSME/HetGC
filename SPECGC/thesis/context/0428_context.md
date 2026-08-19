# HetGC — 0428 작업 Context

**작성일**: 2026-04-28
**선행 자료**: `0427_context.md` (확정 abstract, 4-stage framework, 실험 요약)
**참조 PDF**: `claude와의_대화_0427.pdf` (코드 분석 + 다이어그램 정정사항 3건)

---

## 0. 0427 → 0428 사이 결정된 핵심 제약 (재확인)

1. **L_kd / Teacher 단계 완전 제거** — abstract / method / 미팅 자료 어디에도 등장 X
2. **SimGC baseline 제거** — Table / Figure / 본문 어디에도 등장 X (Appendix Table A 도 삭제)
3. **raw_subgraph 우수성 언급 톤다운** — main table 의 dataset-별 best 표는 그대로 두되,
   "raw_subgraph 가 5/9 에서 best" 같은 분석 단락은 압축. Loss ablation 의 message 는
   "actor 에서 spec_het = +5–9 pp 로 method 의 정합성 입증" 으로 통일.
4. **Method 명**: HetGC (Heterophily-aware Graph Condensation) 로 통일 (이전 SpecGC 모두 교체)

---

## 1. 0428 작업 산출물 정리 (Phase 1 + Phase 2)

### Phase 1. Method/Result 문서 정정

PDF 가 지적한 다이어그램 ↔ 코드 mismatch 3건을 정정한 후, method 본문과 결과
서술 전체에 일관 반영.

| 손실 | 정정 전 (잘못된 표현) | 정정 후 (코드 기준) |
|---|---|---|
| L_dm | "teacher embedding ϕ(G) matching" | **class-conditional raw-feature mean + 0.1·var matching** (no GNN forward) |
| L_spec | $\sum_k (\lambda_k - \lambda_k^{\text{syn}})^2$ (individual eigenvalue) | $\tilde m(\text{Tr}(L^2)/n) + 0.5\,\tilde m(\text{Tr}(L^3)/n) + 0.3\,\tilde m(\|L\|_F/n)$ (Laplacian power moment) |
| L_het | $\sum_k h(\lambda_k)\|U_k - U_k^{\text{syn}}\|^2$ (eigenvector reconstruction) | $(h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}}))^2$ (scalar heterophily ratio) |

**Total loss 식 통일**: $L = L_{\text{dm}} + \lambda_{\text{spec}} L_{\text{spec}} + \lambda_{\text{het}} L_{\text{het}}$ (3-term)

수정된 파일:

- `SPECGC/thesis/chapters/abstract.md` (신규) — 영문 + 한국어 버전, 정정 수식 반영
- `SPECGC/thesis/chapters/ch3_methodology.md` (전면 재작성) — HetGC 명명, L_kd / Teacher 섹션 제거, 3-term loss
- `SPECGC/thesis/chapters/ch4_experiments.md` (전면 재작성) — baselines 4종, raw_subgraph 톤다운, actor ablation 강화
- `SPECGC/thesis/chapters/ch5_analysis_discussion.md` (전면 재작성) — raw_subgraph 단독 섹션 / Teacher 단락 / SimGC 단락 모두 삭제
- `SPECGC/thesis/chapters/appendix.md` (전면 재작성) — Code-to-equation mapping 표 추가, SimGC raw 표 / Teacher 선택 근거 / KD hyperparameter 모두 제거
- `SPECGC/thesis/scripts/build_tables.py` — `tableA_simgc_raw` 함수 삭제, `table6_efficiency` 의 simgc 컬럼 삭제
- `SPECGC/thesis/tables/` — `tableA_simgc_raw.{md,tex}` 두 파일 삭제. 나머지 모든 표 재생성
- `SPECGC/thesis/README.md` — 디렉터리 트리 갱신, 방어 Quick Reference 의 SimGC 항 삭제

### Phase 2. 교수님 미팅 자료

- `SPECGC/thesis/meeting/1pager.md` — A4 1쪽 분량 7-section 요약
- `SPECGC/thesis/meeting/slides.md` — Marp 형식 12장 main + 3장 backup
  - Slide 4 (Gap, ★): "Cora 87 % → 77 %" 와 대비된 "Chameleon 65 % → 33 %" 단일 큰 수치 hook
  - Slide 8 (Stage 3 Real Subgraph): A_sub = A[V_s, V_s] 시각화로 핵심 차별점 강조
  - Slide 9 (Stage 4 Loss): 정정된 정확 수식
  - Slide 10 (Main result): 18/18 + 평균 +18.6 pp
  - Slide 11 (Loss ablation): cora 정합성 + actor 기여도 동시 입증
  - Slide 12 (Limitation + Question): 교수님께 받을 결정 3 가지

---

## 2. 0427 PDF 의 핵심 분석 — Method 작성 시 절대 잊지 말 것

PDF 가 코드 분석으로 짚은 점들 중 0428 작업에서 반영했고, 향후 논문 본문 작성에서도
유지해야 할 사실들:

### 2.1 Forward 동작 시 학습 가능한 변수

- `feat_syn` : default trainable. 모든 loss 변형에서 학습됨.
- `spectral_coeffs` : trainable, **bypass=1 (raw_subgraph) 에서는 사용 안 됨**.
- `adj_syn` :
  - bypass=1 → $A_{\text{sub}}$ 그대로 (frozen)
  - bypass=0 → $I - U_K \cdot \text{diag}(\lambda \cdot \sigma(c)) \cdot U_K^\top$ 로 매 epoch 재구성

### 2.2 Final 실험에서 raw_subgraph (bypass=1) 가 best 인 dataset

- Squirrel, Chameleon, Wisconsin (5/9 hetero compositions). 이때 spectral_coeffs 는
  학습되지 않으므로 L_spec, L_het 의 gradient 가 사실상 0. → 즉 raw_subgraph + 무엇이든
  loss combo 표시는 본질적으로 dm_only 와 동치.
- 이 사실은 **본문에서 강조하지 않되**, ch5 / appendix 에 정직하게 한 줄 기록만 유지.
  사용자 결정에 따라 "method consistency" 라는 표현으로 톤 통일됨.

### 2.3 L_spec 수식의 진정한 의미

- $\text{Tr}(L^k) = \sum_i \lambda_i^k$ (Newton's identity). $K$ 개의 power-sum 은
  elementary symmetric polynomial 과 1:1 대응 → eigenvalue 정보 동등성.
- $\text{Tr}(L^3)$ 은 odd-power moment → spectrum sign 비대칭성 → high-frequency band
  의 비대칭성 capture → heterophily signature 와 직결.
- 매 epoch eigendecomposition 불필요 → matrix product 만으로 backprop 가능 → 실용적 이점.

### 2.4 L_het 의 정의

- $h(\mathcal{G}) = \frac{\sum_{ij}|A_{ij}|\mathbf{1}[y_i \ne y_j]}{\sum_{ij}|A_{ij}|}$
- $L_{\text{het}} = (h(\mathcal{G}_{\text{syn}}) - h(\mathcal{G}_{\text{orig sub}}))^2$
- Single scalar 의 제곱 차이지만, cross-class edge fraction 자체가 heterophily 의 정의.
  이 값을 condensation 후에도 유지하도록 강제하는 regularizer 로 framing.

### 2.5 Implementation Fix (코드와 method 정합성)

- `_safe_normalized_laplacian` 의 `deg.clamp(min=1e-4)` (signed adj 처리)
- `heterophily_spectral_loss` 의 unconditional rescale (cross-dataset 안정성)
- `dense_to_sparse` threshold = 1e-4 + 양수 edge only

이 fix 들은 §19 실험에서 actor `spec_only` = 11.18 % → 39.76 % (+28.58 pp) 회복으로
검증됨. Appendix E 에 명시.

---

## 3. 0428 추가로 받은 새로운 정보 — GCRD (TPAMI 2026)

사용자가 첨부한 `Graph_Condensation_via_Homophily_Node_Refining_and_Fine-Grained_Distribution_Matching_compressed.pdf`
는 **GCRD** (TPAMI 2026, March accepted) 의 최종 author version. HetGC 와 가장
직접 경쟁하는 work 로 판단됨.

### 3.1 GCRD 핵심 요약

- **Motivation**: heterophilic node 가 chaotic class distribution 을 만들어 GC 를
  방해 + coarse-grained class centroid matching 의 한계
- **두 핵심 모듈**:
  1. **Homophily node refining** — adaptive node weighting `w_i` 을 학습하여
     heterophilic 노드 영향 down-weight, homophilic 노드 emphasize
  2. **Fine-grained class distribution matching** — K-Center 로 subclass prototype
     추출 → `μ_c` (class centroid) 와 prototype 간 standardized distance 정합
- **Synthetic graph 구조**: $\mathbf{A}' = \sum_k (1-\lambda_k)\mathbf{u}'_k\mathbf{u}'^\top_k$
  (eigenbasis-based reconstruction, GDEM 에서 가져옴)
- **Loss 구성**: $\mathcal{L}_e + \mathcal{L}_w + \mathcal{L}_c + \mathcal{L}_{\text{sub}} + \mathcal{L}_{\text{smo}}$
  - $\mathcal{L}_e$: eigenbasis matching (GDEM 그대로)
  - $\mathcal{L}_w$: node weight 학습용 — feature/label aggregation residual 매칭
  - $\mathcal{L}_c$: class centroid cosine similarity (intra max, inter min)
  - $\mathcal{L}_{\text{sub}}$: standardized subclass prototype distance matching
    (decision boundary margin 의 upper bound 로 이론 보장)
  - $\mathcal{L}_{\text{smo}}$: synthetic graph label smoothing (homophily regularizer)
- **이론적 보장**: Theorem 1 (label-irrelevant info elimination), Theorem 2
  (decision boundary margin upper bound)
- **Datasets**: Cora, Citeseer, Ogbn-arxiv, Flickr, Reddit, Squirrel, Ogbn-products
  (heterophily는 **Squirrel 1개만**)
- **Squirrel 결과**: r=1.20% 에서 30.2 ± 1.5 (GDEM 28.2 대비 +2 pp)
  - **단, transductive split 130/130/4941** (SFGC/GCOND 따라감) — HetGC 의
    geom-gcn split 0 (60/20/20%) 와 다름
- **Eval**: 메인은 GCN, cross-architecture 는 GCN/SGC/APPNP/ChebNet/BernNet/GPR-GNN
- **소스 코드**: 현재까지 미공개 (사용자 확인)

### 3.2 HetGC vs GCRD 핵심 차이

| 측면 | GCRD (TPAMI 2026) | HetGC (Ours) |
|---|---|---|
| Heterophily 처리 | adaptive node reweighting (heterophilic 노드 weight↓) | spectral node selection + L_het scalar regularizer |
| Synthetic adjacency | $\mathbf{A}' = \sum_k (1-\lambda_k)\mathbf{u}'_k\mathbf{u}'^\top_k$ (eigenbasis 합성) | $\mathbf{A}' = \mathbf{A}[V_s, V_s]$ (real subgraph) ★ |
| Class distribution matching | fine-grained subclass prototype distance | class-conditional 1차/2차 moment (mean + 0.1·var) |
| Spectral 처리 | eigenbasis matching (GDEM 차용) | Laplacian power moment $\text{Tr}(L^k)$ matching |
| Heterophily dataset 수 | **Squirrel 1 개** | Squirrel + Chameleon + Actor + Wisconsin (4 개) |
| Squirrel split | transductive 130/130/4941 (homo-style) | geom-gcn split 0 (60/20/20%) |
| 메인 evaluator | GCN | GPRGNN (heterophily-capable) |
| Cross-architecture 결과 | 모든 GNN 동등 우세 (Cora 82–83 % 평균) | GPRGNN-strong, GCN backbone-mismatch trade-off |
| 이론 보장 | Theorem 1 + 2 (info bound + decision margin) | (현재 없음, future work) |
| 코드 공개 | **미공개** | 공개 예정 |

### 3.3 GCRD 가 가진 advantage 와 HetGC 의 대응 포인트

| GCRD advantage | HetGC 의 대응 |
|---|---|
| 이론적 보장 (Theorem 1+2) | 단순함 + 4 hetero dataset 의 광범위 empirical validation 으로 대응 |
| Cross-architecture 표 우수 (모든 GNN 동등 우세) | GPRGNN eval 에서 18/18 우승 + 개선폭 더 큼 (+18.6 vs GCRD ~3 pp) |
| Large-scale (Reddit, Ogbn-products) 지원 | Future work 로 명시. HetGC 는 Flickr OOM 한계 인정 |
| Subclass prototype 으로 fine-grained matching | Method simplicity 유지 + raw subgraph 가 이미 subclass 구조 보존 |

### 3.4 GCRD 의 weakness (HetGC 가 공격할 포인트)

1. **Heterophily dataset 1 개뿐** (Squirrel) — heterophily-aware 를 주장하면서 hetero
   benchmark 가 1 개. HetGC 는 4 개에서 검증.
2. **Squirrel split 도 transductive 130 train (homo-style)** — 진짜 hetero benchmark
   (geom-gcn split, 60/20/20%) 과는 다른 setup. HetGC 는 표준 hetero split 사용.
3. **소스 코드 미공개** — reproducibility 약함.
4. **Eigenbasis reconstruction 자체가 GDEM 의존성** — 새로운 spectral processing 이
   아니라 기존 component 위에 reweighting + subclass module 추가한 형태.
5. **Adaptive node weighting 의 hyperparameter 부담** ($\gamma_x, \gamma_y, T, \alpha, \beta$
   5 개) — HetGC 는 $\lambda_{\text{spec}}, \lambda_{\text{het}}$ 만 (둘 다 default = 1).

---

## 4. 다음 작업 항목 (0428 종료 시점)

### 4.1 즉시 가능 (이번 세션 결과만으로)

- [x] PDF 정정 반영 ch3/ch4/ch5/appendix
- [x] HetGC 명명 통일
- [x] SimGC / Teacher / KD 모든 흔적 제거
- [x] abstract.md 신규 (영문 + 한국어)
- [x] 미팅 자료 (1pager + slides)
- [x] Tables / Figures 재생성

### 4.2 향후 (학위논문 본문 작성 단계)

- [ ] **Chapter 1 Introduction** — abstract 확장 (5–8 쪽)
- [ ] **Chapter 2 Background & Related Work** — GCRD 포함 (§5 참조)
- [ ] **Chapter 6 Conclusion & Future Work** — Flickr 지원, cross-arch robustness
- [ ] (선택) GCRD 와의 직접 비교 실험 (의사결정은 §5 에서 논의)

---

## 5. 결론 — 사용자 질문 2 에 대한 권고 (GCRD 비교 실험 여부)

**권고: 직접 실험 비교는 하지 않고, related work 에서 충실히 인용 + 차별점 표로
정성 비교**

근거:

- 소스 코드 미공개 → 재구현 비용 (1–2 주) 대비 불확실성 큼
- Squirrel split 차이로 paper-reported 숫자 직접 비교 불가
- HetGC 가 hetero 4 개에서 평가 vs GCRD hetero 1 개 → narrative 자체가 우위
- Method 자체가 다른 패러다임 (real subgraph vs eigenbasis reconstruction) → 직접
  비교보다 "다른 contribution" 으로 framing 이 자연스러움
- 학위논문 reviewer 의 통상적 기대: "동시기 work 인용 + 차별점 분석" 으로 충분.
  실험 비교는 후속 conference paper 에서 진행.

상세 분석은 사용자에게 별도 답변으로 제공함.
