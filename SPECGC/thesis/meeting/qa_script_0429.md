# HetGC 교수님 예상 Q&A 스크립트 (2026-04-29)

본 문서는 `slides_v2_0429.md` 발표를 기준으로, 교수님 질문 가능성이 높은 항목에 대해
짧고 일관된 답변을 준비하기 위한 스크립트입니다.

---

## 0) 20초 오프닝 답변 템플릿

> "이번 작업의 핵심은 synthetic graph를 만드는 기존 GC 패러다임 대신, 원본 induced
> subgraph를 보존하는 HetGC를 제안했다는 점입니다. GPRGNN evaluator 기준으로
> 6 datasets x 3 compression x 5 seeds의 18/18 조합에서 baseline 대비 평균 +18.6pp
> 개선을 확인했습니다. 다만 GCN evaluator에서는 평균 -3pp trade-off가 있어서,
> 이를 limitation으로 정직하게 공개하고 추가실험(스펙트럼 시각화, heterophily ratio,
> ASGC evaluator)로 보강하려고 합니다."

---

## 1) Contribution/포지셔닝 관련

### Q1. "이 방법의 진짜 novelty가 뭐야?"
**A (핵심 3줄)**
1. `A_sub = A[V_s, V_s]`로 real-edge를 보존하는 subgraph-based condensation.
2. GCN inner-loop 없는 class-conditional raw feature moment matching.
3. heterophily 보존을 위한 `L_spec`(trace-power) + `L_het`(cross-class ratio) 명시적 결합.

### Q2. "결국 subsampling + DM 아닌가?"
**A**
- 일부 dataset에서 raw_subgraph가 best인 것은 사실이며, 이 점은 본문에서 정직하게 명시.
- 하지만 그 경우에도 Stage 1 spectral selection + Stage 2 real-subgraph 조합 자체가 baseline 대비 큰 폭 우위.
- actor 같은 strong heterophily에서는 `spec_het`가 `dm_only` 대비 +5~9pp로 추가 기여가 명확.

### Q3. "GCRD 대비 차별점은?"
**A**
- GCRD는 eigenbasis 기반 synthetic reconstruction + refining, HetGC는 real induced subgraph 보존이라는 패러다임 차이.
- heterophily 검증 폭에서 HetGC가 4개 dataset을 다룸(반면 GCRD는 hetero 1개 중심).
- GCRD는 이론 강점, HetGC는 heterophily benchmark 폭과 실증 격차 강점으로 포지셔닝.

---

## 2) 실험 타당성/공정성 관련

### Q4. "왜 GPRGNN evaluator를 메인으로 썼나?"
**A**
- 연구 질문 자체가 heterophily 그래프에서의 GC 성능 보존이기 때문.
- GPRGNN은 low/high-frequency를 학습적으로 조절 가능한 heterophily-capable evaluator.
- 동시에 GCN 결과도 별도 표로 공개해 evaluator sensitivity를 숨기지 않음.

### Q5. "GCN에서 지는 건 방법 한계 아닌가?"
**A**
- 맞다. limitation으로 인정.
- 해석은 "실패"보다 backbone mismatch: 기존 baseline은 GCN-centric condensation에 최적화되어 GCN eval에서 유리.
- 따라서 claim을 "모든 evaluator SOTA"가 아닌 "heterophily-capable evaluator에서 강한 우위"로 제한.

### Q6. "split이나 설정이 baseline에 유리/불리한 것 아니냐?"
**A**
- 동일 split, 동일 compression, 동일 seed protocol로 공정 비교.
- hetero는 geom-gcn 계열 split, homo는 planetoid/fixed split로 표준 프로토콜 준수.
- baseline과 ours의 조건 정렬이 안 된 항목은 본문에서 분리 보고.

---

## 3) 수식/이론 관련

### Q7. "`L_spec`가 왜 타당한가?"
**A**
- `Tr(L^k)=sum_i lambda_i^k`이므로 power-sum moment는 spectrum 정보를 직접 담음.
- Newton identity로 trace-power와 eigenvalue 정보는 정합.
- 실무적으로는 매 epoch eigendecomposition 없이 계산 가능해서 안정성과 효율 면에서 유리.

### Q8. "`L_het`는 스칼라 하나인데 너무 약한 것 아닌가?"
**A**
- 단순하지만 heterophily 정의 자체(cross-class edge fraction)에 정면으로 대응.
- actor에서 `dm_only -> spec/het 계열`로 +5~9pp 개선이 나와 실증 기여 확인.
- 추가실험으로 before/after ratio 표를 제시해 직접 증거를 보강할 계획.

### Q9. "Proposition은 theorem 수준 주장이 가능한가?"
**A**
- 현재는 theorem 새 증명보다 표준 선형대수 결과(Interlacing, Newton identity)를 활용한 정합성 근거.
- 학위논문 단계에서는 충분히 방어 가능하며, 후속 저널에서 bound 형태로 강화 가능.

---

## 4) 한계/리스크 관련

### Q10. "가장 큰 limitation은?"
**A**
1. GCN evaluator에서 평균 -3pp.
2. Flickr급 대규모에서 dense 경로 OOM.
3. 일부 dataset/compression에서 variance 구간 존재.

### Q11. "그럼 다음 실험 우선순위는?"
**A (권장순서)**
1. Spectrum visualization(원본/HetGC/GCond 고유값 분포)  
2. Heterophily ratio before/after 정량표  
3. ASGC evaluator 추가

이 순서가 "method claim 직접 증거 -> evaluator 확장" 흐름으로 방어력이 가장 큼.

---

## 5) 교수님이 바로 물을 수 있는 결정 질문 대비

### Q12. "논문 메인 claim을 어디까지로 둘까?"
**A**
- 보수적 권장: "heterophily-capable evaluator에서 SOTA + homophily에서도 robust"
- 피해야 할 문구: "all backbones SOTA"

### Q13. "추가실험 없이 제출 가능?"
**A**
- 최소 제출은 가능하나, 방어력 관점에서 Figure(스펙트럼) + Table(h-ratio) 2개는 추가 권장.
- ASGC까지 들어가면 rebuttal 대응력이 크게 상승.

### Q14. "지금 당장 해야 할 일 1개만 고르면?"
**A**
- Spectrum visualization Figure 5.
- 이유: method 핵심 claim(spectral preservation)을 직관적으로 증명하는 가장 강한 단일 증거.

---

## 6) 30초 마무리 템플릿

> "정리하면, HetGC의 핵심은 real subgraph preservation + heterophily-aware loss이고,
> 메인 실험에서 일관된 큰 개선을 확인했습니다. 다만 GCN sensitivity와 large-scale
> OOM은 명확한 한계로 공개합니다. 다음 단계는 스펙트럼 시각화와 heterophily ratio
> 정량 검증으로 method 타당성을 더 단단히 만들고, ASGC evaluator로 cross-backbone
> 방어력을 높이겠습니다."

