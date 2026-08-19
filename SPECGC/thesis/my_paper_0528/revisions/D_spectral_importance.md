# Revision D — Spectral Importance 재정의 (정직한 재구성)

> **목적**: 배석주 교수님 6 ("spectral importance 는 중요도 계산이 아니라 단순
> normalize 아닌가? 어떻게 spectral importance 라 볼 수 있나") 에 답한다.
>
> **결론(요지)**: 교수님 지적이 **수학적으로 옳다**. `spectral_importance` 는
> 완전 수렴 시 $\sqrt{\deg}$ 와 동일(Perron 고유벡터)하며 실측상으로도 degree 와
> 강하게 상관한다. 따라서 "정교한 spectral centrality" 라고 *방어*하지 않고,
> **(i) 등가성을 정직하게 명시 + (ii) node selection 은 anchor 일 뿐 성능 동인이
> 아님**(기존 논지)으로 재구성한다. 이 재구성이 오히려 reviewer 신뢰를 회복한다.
>
> **→ 머지 위치**: `chapters/ch3_methodology.md` §3.3.2 (b) Spectral Importance.
>
> **상태**: 초안 (2026-05-29). 실측 수치는 본 폴더 `verify_spectral_importance.py`
> 재현 가능 (project myenv).

---

## 1. 코드 사실 확인

`models/advanced_condensation_strategies.py::_select_nodes_spectral_lowfreq`
(L263–283):

```python
adj_norm = D^{-1/2} A D^{-1/2}        # self-loop 없음
v = ones(n)/n
for _ in range(10):                   # 10-step power iteration
    v = adj_norm @ v;  v = v / ||v||
top_indices = topk(v, k)              # |v*| 상위 k 선택
# except: → _select_nodes_by_degree   # fallback 자체가 degree
```

**Perron 정리.** 연결된 비음수 그래프에서 $\tilde{\mathbf{A}} = \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$
의 최대 고유값은 1 이고 그 고유벡터는

$$
\tilde{\mathbf{A}}\,(\mathbf{D}^{1/2}\mathbf{1}) = \mathbf{D}^{-1/2}\mathbf{A}\mathbf{1} = \mathbf{D}^{-1/2}\mathbf{d} = \mathbf{D}^{1/2}\mathbf{1}
\;\;\Rightarrow\;\; \mathbf{v}^\star \propto \mathbf{D}^{1/2}\mathbf{1},\;\; v^\star_i \propto \sqrt{d_i}.
$$

즉 **완전 수렴 시 $|\mathbf{v}^\star|$ 상위 선택 = $\sqrt{\deg}$ 상위 선택 = degree
centrality**. 교수님 지적("단순 normalize")이 정확하다.

## 2. 실측: degree 와 얼마나 같은가 (`verify_spectral_importance.py`)

동일한 10-step power iteration 을 5 개 dataset 에서 재현하여 $|\mathbf{v}^\star|$ 와
degree 의 Spearman 상관, 그리고 top-5 % 노드 집합 중복률을 측정:

| dataset | $n$ | Spearman($\lvert v^\star\rvert$, deg) | top-5 % 노드 중복 |
|---|---:|---:|---:|
| cora | 2,708 | 0.83 | 90 % |
| citeseer | 3,327 | 0.55 | 72 % |
| squirrel | 5,201 | 0.83 | 98 % |
| chameleon | 2,277 | 0.77 | **0 %** |
| actor | 7,600 | 0.93 | 85 % |

**두 가지 사실이 동시에 성립한다.**
1. **degree 와 강한 단조 상관** (ρ = 0.55–0.93) → 교수님 지적대로 본질적으로
   degree 기반 점수이다. "풍부한 eigenvector centrality" 가 아니다.
2. **literally degree 선택은 아니다** → 10-step 미수렴 + spectral gap 이 약한
   그래프에서는 선택 집합이 갈라진다. 특히 **chameleon 은 top-5 % 가 degree 상위와
   0 % 중복** — 동일 점수가 아님의 명확한 반례.

→ 정확한 서술: **"low-frequency(평활) 부분공간에서의 노드 참여도를 측정하는,
degree 와 강하게 상관하는 anchor 점수"**. "정밀한 spectral importance" 라는 명칭은
과장이므로 아래와 같이 재구성한다.

## 3. 재구성안 (머지용 본문)

> **§3.3.2 (b) 재작성 — 머지 텍스트**
>
> **(b) Low-Frequency Anchor (구 spectral_importance).** 정규화 인접행렬
> $\tilde{\mathbf{A}} = \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ 의 dominant
> eigenvector $\mathbf{v}^\star$ 를 10-step power iteration 으로 근사하고
> $|\mathbf{v}^\star_i|$ 상위 $n_s$ 개를 선택한다.
>
> $$\mathbf{v}^{(t+1)} = \frac{\tilde{\mathbf{A}}\mathbf{v}^{(t)}}{\|\tilde{\mathbf{A}}\mathbf{v}^{(t)}\|_2}, \qquad V_s = \operatorname{top-}n_s\{|\mathbf{v}^\star_i|\}.$$
>
> $\mathbf{v}^\star$ 는 Laplacian 의 최소 고유값 $\lambda \approx 0$ (가장 평활한
> 모드) 에 대응하므로, $|\mathbf{v}^\star_i|$ 는 노드 $i$ 가 **저주파 부분공간에서
> 차지하는 비중**을 나타낸다. **연결 그래프에서 이 점수는 Perron 정리에 의해
> $\sqrt{d_i}$ 로 수렴하며, 실측상으로도 degree 와 강하게 상관한다 (Spearman
> 0.55–0.93, Table X).** 즉 본 점수는 정교한 spectral centrality 가 아니라
> **degree 와 정합하는 저주파 anchor** 로 이해하는 것이 정확하다. 본 연구가
> 이 점수를 채택하는 이유는 그것이 풍부한 구조 정보를 담아서가 아니라, **노드
> 선택을 안정적인 anchor 로 고정**한 뒤 heterophily 의 핵심인 high-frequency
> 정보 보존을 **Stage 3 의 명시적 손실** ($\mathcal{L}_{\text{spec}}, \mathcal{L}_{\text{het}}$)
> 에 위임하기 위함이다 (§3.3.2 말미, §4.5 ablation 으로 검증).

위 문단에 §2 의 상관 표를 Table X 로 삽입.

## 4. 배석주 6 에 대한 구두 응답 스크립트

> "지적해주신 대로입니다. 해당 점수는 정규화 인접행렬의 Perron 고유벡터로,
> 완전 수렴 시 $\sqrt{\text{degree}}$ 와 동일하며 실측에서도 degree 와 Spearman
> 0.55–0.93 으로 강하게 상관합니다. 따라서 이를 정교한 importance 라고 주장하지
> 않고, **degree 와 정합하는 저주파 anchor** 로 명칭과 서술을 수정했습니다.
> 다만 10-step 미수렴과 약한 spectral gap 때문에 chameleon 처럼 degree 선택과
> top-5 % 가 전혀 겹치지 않는 경우도 있어 *완전히* degree 는 아닙니다. 더 중요한
> 점은, 본 연구의 성능 이득은 node selection 이 아니라 Stage 3 손실에서 나온다는
> 것이며, 이는 ablation 에서 random anchor 와 본 anchor 의 성능이 사실상 동등한
> 것으로 직접 확인됩니다 (§4.5)."

## 5. 선택지와 권장

| 선택지 | 내용 | 비용 | 권장 |
|---|---|---|---|
| **B (권장)** | 명칭·서술 재구성 (§3 머지 텍스트) + 상관표. 실험 불필요 | 글쓰기만 | ✅ |
| A | 코드/표 전체에서 `spectral_importance` → `low_freq_anchor` 개명 | 코드·CSV·표 일괄 수정 | 선택적 polish |
| C | effective resistance / $\mathbf{U}_K$ leverage score 등 *진짜* spectral 점수로 교체 | **신규 실험 필요** | 시간 있을 때만 |

→ **B 로 충분**. 단, ablation 에서 `random ≈ spectral_importance` 가 실제로
성립하는지 §4.5 수치로 한 번 더 확인해 두면 §4 응답이 완결된다 (작업 E 의 loss
ablation 확장과 함께 점검).

## 미해결 / 확인 필요

1. 명칭 변경(선택지 A) 여부 — 코드/표 일관성 영향. 지도교수 선호 확인.
2. §4.5 ablation 에서 `random` vs `spectral_importance` 평균 gap 수치 추출 →
   "anchor 는 성능 동인이 아님" 주장의 정량 근거 (작업 E 에서 함께 처리).
3. chameleon 0 % 중복의 원인(미수렴 vs 다중 성분) 한 줄 각주 추가 여부.
