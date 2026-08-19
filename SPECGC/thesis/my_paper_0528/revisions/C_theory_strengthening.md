# Revision C — 이론 보강 (Theoretical Contribution)

> **목적**: 디펜스 피드백 중 배석주 교수님 1·2 (empirical 말고 theoretical 이유 /
> 기존 GC 제약 → HetGC 우수 연결성), 김태복 교수님 1·2·3 (Stage 독창성), 4 (over-claim)
> 에 답한다.
>
> **편집 방식**: 본 문서는 `chapters/` 초안을 감사한 결과와 **머지용 강화 텍스트**를
> 담는다. 확정 후 아래 "→ 머지 위치" 표시대로 `chapters/ch2_background.md`,
> `chapters/ch3_methodology.md`, `chapters/ch1_introduction.md` 에 반영한다.
>
> **상태**: 초안 (2026-05-29). 수치/주장은 기존 chapters 와 정합하도록 작성했으나,
> Proposition 0 의 형식은 지도교수 확인 후 확정 권장.

---

## 0. 감사 요약 — 무엇이 이미 있고, 무엇이 빠졌나

| 요소 | 현재 위치 | 상태 |
|---|---|---|
| Cauchy interlacing (subgraph spectrum 상속) | ch2 §2.3.2, ch3 Prop 1 | ✅ 있음 |
| Newton 항등식 (trace-power ≡ eigenvalue matching) | ch2 §2.3.3, ch3 Prop 2 | ✅ 있음 |
| GCN low-pass filter 서술 | ch2 §2.3.1, ch1 §1.1.3 | ⚠️ **주장만 있고 증명 없음** |
| **기존 GC 가 high-freq 를 잃는다는 형식 명제** | 없음 | ❌ **신설 필요 (C-1)** |
| Stage 별 "차용 vs 독창" 귀속 | 없음 (GCRD 비교만 §2.4) | ❌ **신설 필요 (C-2 = 작업 F)** |
| claim scope (over-claim 보정) | ch1 §1.4 기여 1번 "첫" | ⚠️ **보정 필요 (C-3)** |

**핵심 진단**: 기존 초안의 Proposition 1·2 는 *HetGC 의 design choice 가 임의적이지
않음*을 보인다. 그러나 배석주 교수님이 요구한 것은 **"기존 GC 가 *왜* heterophily 에서
실패하는가"의 원리적 설명**과, 그 실패를 **HetGC 가 *어떻게* 푸는가의 연결**이다.
지금 초안은 후자(HetGC 정당화)만 있고 전자(기존 GC 실패의 형식화)가 없다. C-1 이
이 빠진 출발점을 채운다.

---

## C-1. 신설: 기존 GC 의 low-pass bottleneck 명제 (가장 중요)

> **→ 머지 위치**: `chapters/ch2_background.md` §2.3 끝 또는 ch3 §3.5.5 Proposition 1
> *앞*에 **Proposition 0** 으로 삽입. (Prop 1·2 보다 논리적으로 선행하므로 번호 0
> 또는 전체 재번호 0→1→2→3 권장.)

### 인과 사슬 한 줄 요약

```
GCN inner-loop relay = low-pass 연산자
   → 합성 X′/A′ 의 high-frequency 성분이 matching 목적함수에 거의 제약받지 않음
   → heterophily 그래프에서는 클래스 라벨 신호 y 자체가 high-frequency
   → 따라서 라벨 정보가 condensation 에 보존되지 않음
   → GCond/DosCond 가 heterophily 에서 random chance 로 붕괴 (ch1 Table)
```

이 사슬의 출발점(첫 화살표)을 형식화한 것이 아래 명제다.

### Proposition 0 (Low-pass Bottleneck of GCN-relayed Condensation)

**Setup.** Gradient-/distribution-matching 계열 GC (GCond, DosCond, GCDM 등) 는 relay
GNN 으로 $L$-layer GCN 을 사용하여 합성 그래프 $(\mathbf{A}', \mathbf{X}')$ 를
다음 형태의 목적함수로 학습한다.

$$
\min_{\mathbf{A}', \mathbf{X}'} \; \mathcal{D}\Big( \phi_{\text{GCN}}(\mathbf{A}, \mathbf{X}), \; \phi_{\text{GCN}}(\mathbf{A}', \mathbf{X}') \Big),
$$

여기서 $\phi_{\text{GCN}}$ 은 relay GCN 이 생성하는 representation (또는 그 gradient)
이다. Renormalized adjacency 를 $\hat{\mathbf{A}} = (\mathbf{D}+\mathbf{I})^{-1/2}(\mathbf{A}+\mathbf{I})(\mathbf{D}+\mathbf{I})^{-1/2}$,
그 고유분해를 $\hat{\mathbf{A}} = \sum_{k} \eta_k \mathbf{w}_k \mathbf{w}_k^\top$ 라 하자.
Renormalization (self-loop) 에 의해 $\eta_k \in (-1, 1]$ 이며, renormalized Laplacian
$\hat{\mathbf{L}} = \mathbf{I} - \hat{\mathbf{A}}$ 의 고유값은 $\hat{\lambda}_k = 1 - \eta_k \in [0, 2)$ 이다.

**Statement.** $L$-layer linear GCN relay 의 feature 전파는 $\hat{\mathbf{A}}^L$ 이다.
임의의 feature 신호 $\mathbf{x} = \sum_k \hat{x}_k \mathbf{w}_k$ 에 대해

$$
\hat{\mathbf{A}}^L \mathbf{x} \;=\; \sum_{k} \eta_k^{\,L}\, \hat{x}_k \, \mathbf{w}_k .
$$

따라서 목적함수의 합성 신호 좌표 $\hat{x}'_k = \langle \mathbf{w}_k, \mathbf{x}'\rangle$
에 대한 gradient 는 $\eta_k^{L}$ 로 스케일된다:

$$
\frac{\partial \mathcal{D}}{\partial \hat{x}'_k} \;\propto\; \eta_k^{\,L}.
$$

High-frequency mode ($\hat{\lambda}_k$ 가 클수록, 즉 $|\eta_k| < 1$ 이 strict 한
영역) 에서는 $L$ 이 커질수록 $\eta_k^{L} \to 0$ 이므로, 해당 좌표는 목적함수의
(수치적) **null space** 에 놓인다. 즉 합성 그래프의 high-frequency 성분은
GCN-relayed matching 에 의해 거의 제약되지 않는다. $\qquad\blacksquare$

**Proof sketch.** $\hat{\mathbf{A}}$ 는 대칭이므로 직교 고유기저 $\{\mathbf{w}_k\}$
를 가지며 $\hat{\mathbf{A}}^L \mathbf{w}_k = \eta_k^L \mathbf{w}_k$. Linear relay 에서
$\phi_{\text{GCN}}(\mathbf{A}', \mathbf{X}') = \hat{\mathbf{A}}'^{L}\mathbf{X}'\mathbf{W}$
이므로 chain rule 로 위 스케일링이 즉시 따른다. Renormalization trick 이
spectrum 의 상단(high-freq)을 압축한다는 사실(Wu et al., 2019, SGC §3.2)에서
$|\eta_k| < 1$ for high-freq $k$ 가 보장된다.

**Remark (비선형 일반화).** ReLU GCN 에서는 등식이 부등식적 약화로 바뀌나, 각 층의
저주파 우세 전파는 유지되므로 결론(high-freq 의 약한 제약)은 정성적으로 동일하다.
이는 ch4 Figure 4 의 post-condensation eigenvalue 분포(GCond 가 high-freq band 를
잃음)에서 경험적으로 확인된다.

### Corollary 0.1 (Heterophily 에서의 라벨 정보 손실)

One-hot 라벨 신호 $\mathbf{Y}$ 를 graph signal 로 볼 때, heterophily 그래프에서는
$\mathbf{y}^\top \hat{\mathbf{L}} \mathbf{y}$ 가 크다 — 즉 라벨 신호의 spectral energy
가 **high-frequency band 에 집중**된다 (ch2 §2.3.1). Proposition 0 에 의해 이
band 는 GCN-relayed condensation 이 가장 약하게 제약하는 영역이므로, 라벨을 식별하는
방향의 정보가 합성 그래프에 보존되지 않는다. 이것이 GCond/DosCond 가 heterophily
벤치마크에서 random chance 수준으로 붕괴하는 현상(ch1 §1.1.3 Table)의 **원리적
설명**이다.

### 이 명제가 HetGC 와 연결되는 방식 (배석주 "연결성" 직접 응답)

Proposition 0 이 지목한 *under-constrained high-frequency 방향*을, HetGC 의 세 design
choice 가 각각 **명시적으로 제약**한다:

| Prop 0 이 드러낸 문제 | HetGC 의 대응 | 정당화 근거 |
|---|---|---|
| 합성 $\mathbf{A}'$ 의 high-freq 구조가 자유 변수 | $\mathbf{A}' = \mathbf{A}[V_s,V_s]$ — 원본의 실제 high-freq 구조를 그대로 상속 | Proposition 1 (interlacing) |
| matching 이 high-freq spectrum 을 무시 | $\mathcal{L}_{\text{spec}}$ 가 $\text{Tr}(\hat{\mathbf{L}}^2),\text{Tr}(\hat{\mathbf{L}}^3)$ 매칭 (특히 odd $k{=}3$ 이 high-freq tail 의 비대칭에 민감) | Proposition 2 (Newton 항등식) |
| cross-class 연결 패턴이 보존 안 됨 | $\mathcal{L}_{\text{het}}$ 가 $h(\mathcal{G})$ 직접 매칭 | heterophily 의 정의 |

→ **"기존 GC 의 제약(Prop 0) → HetGC 가 그 제약을 어떻게 푸는가(Prop 1·2 + 세 손실)"**
의 완결된 이론 서사가 성립한다. 이 표를 ch3 §3.5.5 도입부 또는 ch1 §1.6 핵심 메시지
직전에 배치하면 reviewer 가 인과 사슬을 한눈에 본다.

---

## C-2. 신설: Stage 별 Novelty 귀속표 (= 작업 F 와 통합)

> **→ 머지 위치**: `chapters/ch3_methodology.md` §3.1 (overview) 직후 또는 §3.7
> (전체 알고리즘) 직후. 작업 F("Stage1~3 vs 기존 GC 비교표")와 동일 산출물이므로
> 여기서 함께 처리한다.

김태복 교수님 1·2·3 의 핵심: **"Stage 가 본인 순수 제안인가? GCond/DosCond 도 이런
stage 를 쓰는가? 본인이 직접 만든 건 무엇인가?"** 이에 정직하게 답하는 표.

| Stage | 구성 연산 | 표준 / 차용 (출처) | **본 연구의 독창적 부분** |
|---|---|---|---|
| **Stage 1**<br>Spectral Node Selection | truncated eigendecomposition, energy retention $\eta$ | spectral graph theory 의 표준 도구 (Cohen-Steiner et al., 2018) | condensation **anchor** 로서 spectral-importance / spectral-hetero score 로 노드를 *선택*하는 절차는 GC 맥락에서 신규 (기존 GC 는 노드를 "선택"하지 않고 합성) |
| **Stage 2**<br>Real Subgraph Extraction | principal submatrix $\mathbf{A}[V_s,V_s]$ | coreset / sparsification 에서 익숙한 indexing 연산 | **condensation 의 *출력*을 학습된 dense $\mathbf{A}'$ 가 아닌 real induced subgraph 로 두는 것** = 패러다임 전환. GCond·DosCond·SGDD·GCDM·GCRD 는 **모두** synthetic $\mathbf{A}'$ 를 학습한다. 본 연구에는 이들에 없는 "subgraph extraction stage" 가 존재 |
| **Stage 3**<br>Heterophily-aware Loss | distribution matching 의 *개념* | DM 계열 (GCDM, DM 2023) 에서 차용 | (a) **GNN-forward 없는** raw-feature class-moment matching, (b) $\text{Tr}(\hat{\mathbf{L}}^k)$ power-moment spectral loss, (c) scalar heterophily-ratio loss — 이 **세 손실의 조합과 GNN-free 형태**가 신규 |

**김태복 "Stage 정의부터 다르면 완전히 다른 방법" 에 대한 응답**:
> "Select → Extract → Refine 이라는 *3단계 용어*는 GC 분야의 공통 어휘를 따른다.
> 그러나 본 연구의 Stage 2 출력이 **학습된 합성 인접이 아니라 원본의 실제 부분그래프**
> 라는 점에서 기존 방법과 범주적으로 갈라진다. GCond/DosCond 는 'subgraph 추출' 단계
> 자체가 없으며, $\mathbf{A}'$ 와 $\mathbf{X}'$ 를 단일 bi-level loop 에서 동시 *합성*
> 한다. 따라서 본 연구가 차용한 것은 (i) spectral 도구와 (ii) distribution matching
> 의 개념이며, 직접 설계한 것은 **subgraph-as-output 패러다임 + GNN-free heterophily-aware
> 손실 3종**이다."

이 표 + 위 응답 문단을 합치면 김태복 교수님 1·2·3 이 한 번에 정리된다.

---

## C-3. claim 보정 (over-claim 제거)

> **→ 머지 위치**: `chapters/ch1_introduction.md` §1.4 기여 목록.

김태복 교수님 4 ("판 너무 키운 거 아닌지") + 배석주 교수님 5 (최신 GC 의심) 대응.
GCRD (TPAMI 2026) 가 이미 heterophily(squirrel)를 다루므로 **"첫"** 류 주장은 위험.

| 현재 문장 (ch1 §1.4) | 문제 | 보정안 |
|---|---|---|
| 기여 1: "Heterophily-aware graph condensation 의 **첫** 본격 연구" | GCRD 가 동시대에 존재 → "첫" 반증 가능 | "GCRD 와 **동시대에 등장한**, heterophily 에 초점을 둔 GC 연구의 하나로서, **4 개 heterophily 벤치마크를 표준 geom-gcn split 으로 평가한 첫 사례**" (scope 를 좁혀 방어 가능하게) |
| 기여 4: "18/18 우승 … SOTA" | "all backbones SOTA" 로 읽히면 GCN 열위와 모순 | 기존 ch1 #4 가 이미 "GCN 열위는 backbone-mismatch 로 정직 분석" 명시 — **유지**. 단 abstract/결론에서 "evaluator-agnostic SOTA" 표현 있으면 "**heterophily-capable evaluator 에서** SOTA" 로 한정 |

**권장 표준 클레임 문구** (abstract·conclusion 통일용):
> "HetGC 는 heterophily-capable evaluator (GPRGNN/APPNP/ASGC) 에서 homophily·heterophily
> 양쪽 벤치마크에 걸쳐 일관된 우위를 달성하며, GCN evaluator 에서의 열위는 GCN 의
> 알려진 heterophily 한계에 기인하는 backbone sensitivity 로 분석된다."

---

## 머지 체크리스트 (확정 후)

- [ ] Proposition 0 + Corollary 0.1 → ch2 §2.3 끝 또는 ch3 §3.5.5 앞 (Prop 재번호 고려)
- [ ] "Prop 0 → HetGC 대응" 표 → ch3 §3.5.5 도입 또는 ch1 §1.6 앞
- [ ] Stage novelty 귀속표 + 김태복 응답 문단 → ch3 §3.1 또는 §3.7 직후
- [ ] ch1 §1.4 기여 1·4 문장 보정 + abstract/conclusion claim 한정
- [ ] (작업 F 중복 제거: F 는 본 C-2 표로 흡수됨)

## 미해결 / 지도교수 확인 필요

1. **Proposition 0 의 엄밀성 수위**: 현재 linear-relay 가정. "Theorem" 으로 격상할지,
   "Proposition (informal)" 로 둘지 — 학위논문 심사 기준에 맞춰 결정.
2. **Renormalization spectrum 압축 인용**: Wu et al. (2019, SGC) 의 정확한 보조정리
   번호 확인 후 인용 (현재 "§3.2" 로 표기).
3. **번호 재정렬**: Proposition 0/1/2 → 1/2/3 로 통일할지 여부.
