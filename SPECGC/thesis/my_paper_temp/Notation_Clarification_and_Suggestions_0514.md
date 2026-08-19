# Notation Clarification and Suggestions

**User:** Anonymous  
**Created:** 5/14/2026 18:26:24  
**Updated:** 5/15/2026 14:26:53  
**Exported:** 5/15/2026 14:28:58  
**Link:** [https://chatgpt.com/c/6a05948c-ffa4-8320-ae9f-15a624ab1eac](https://chatgpt.com/c/6a05948c-ffa4-8320-ae9f-15a624ab1eac)  

## Prompt:
14/05/2026, 18:26:23

지금 내 논문의 methodology 관련 자료들이야. notation이 좀 난해하고 이해가 안되는게 있어서 질문좀 할게.

1. 두 자료를 보면 L_{dm}은 \mu_{syn} , \sigma_{syn}을 쓰는데, syn이 쓰이는 기준을 잘 모르겠어. notation상 이름도 헷갈리는것 같고.
2. \tilde 가 쓰이는게 \tilde A, \tilde X 인데, \tilde를 쓰는 이유 및 정의가 명확했으면 좋겠어.
3. L_{orig}의 정의를 보면, 굳이 orig를 쓰지 않고 그냥 L_{sub}로 해도 될것 같은데 혹시 L_{sub}를 쓰면 정의상 이상해지는건지?
4. 결국 내가 궁금한건 stage 2의 output인 A_{sub},X_{sub},Y_{sub} 에서 stage3의 output인 G'까지 나오는 과정상의 step by step notation 정리가 필요해. 최대한 자세하게 적어줄 수 있어? 그리고 너가 봤을때 notation을 바꿨으면 좋겠는 부분도 있으면 알려줘

[Attachment: claude_dialogue_0502.pdf]

[Attachment: ch3_methodology.md]

## Response:
14/05/2026, 18:26:23

좋아. 지금 네 methodology에서 가장 혼란스러운 부분은 사실상 다음 3개가 섞여 있기 때문이야.

1. **“real subgraph”와 “synthetic graph”가 동시에 존재**
2. 같은 객체를 서로 다른 notation으로 부름 (`sub`, `orig`, `syn`, `~`)
3. Stage 2 → Stage 3 흐름에서 “무엇이 frozen이고 무엇이 learnable인지”가 불명확

그래서 notation을 **“역할(role)” 기준**으로 다시 정리하면 훨씬 깔끔해져.

---

# 1. 왜 $ \mu_{\text{syn}}, \sigma_{\text{syn}} $ 인가?

현재 정의:

$$
\mathcal{L}_{dm}
=
\|\mu^{(c)}_{syn}-\mu^{(c)}_{orig}\|^2
+
\|\sigma^{(c)2}_{syn}-\sigma^{(c)2}_{orig}\|^2
$$

여기서 네가 헷갈린 이유는:

- 실제로는 synthetic “graph” 전체를 쓰는 게 아니라
- synthetic **feature matrix** 만 쓰고 있음

즉 현재 notation은 약간 부정확해.

---

## 현재 실제 의미

실제로는:

- $\mu^{(c)}_{orig}$
  = Stage 2에서 얻은 real subgraph feature $X_{sub}$ 의 통계

- $\mu^{(c)}_{syn}$
  = learnable feature $\tilde X$ 의 통계

즉 비교 대상은:

$$
X_{sub}
\quad \text{vs} \quad
\tilde X
$$

이거야.

---

# 내가 추천하는 notation (강력 추천)

지금보다 훨씬 명확하게 하려면:

현재:
$$
\mu_{orig}, \mu_{syn}
$$

추천:
$$
\mu_{sub}, \mu_{\tilde X}
$$

혹은 더 수학적으로:

$$
\mu^{(c)}(X_{sub}),
\quad
\mu^{(c)}(\tilde X)
$$

이게 가장 안 헷갈려.

왜냐면 지금은 “syn”이라는 단어 때문에 사람들이:

> “synthetic adjacency도 포함된 graph statistics인가?”

라고 오해할 가능성이 큼.

근데 실제론 feature 통계만 쓰잖아.

---

# 추천 수정안

현재:

$$
\boldsymbol{\mu}^{(c)}_{\text{syn}}
$$

추천:

$$
\tilde{\boldsymbol{\mu}}^{(c)}
$$

또는

$$
\boldsymbol{\mu}^{(c)}_{\tilde X}
$$

그리고 본문에:

> “The subscript `syn` refers specifically to statistics computed from the learnable condensed feature matrix $\tilde X$, not from the full synthetic graph.”

이 한 문장 추가 추천.

---

# 2. 왜 $\tilde A, \tilde X$ 에 tilde를 쓰는가?

이건 사실 notation상 매우 standard한 편이야.

수학/ML에서:

$$
\tilde{\cdot}
$$

는 보통:

- transformed
- approximated
- reconstructed
- learnable surrogate
- synthetic version

의 의미로 많이 씀.

---

## 네 논문에서의 의미

현재 의미는:

| notation | 의미 |
|---|---|
| $A_{sub}$ | real induced subgraph adjacency |
| $\tilde A$ | learnable reconstructed adjacency |
| $X_{sub}$ | real node features |
| $\tilde X$ | learnable condensed features |

즉:

$$
\tilde{\cdot}
$$

는:

> “원본(real)이 아니라 optimization으로 만들어진 learnable surrogate”

의 의미야.

이건 아주 자연스러움.

---

# 그런데 현재 문제점

문제는 네 논문에서:

- $A'$
- $\tilde A$

를 둘 다 쓰고 있음.

이게 상당히 혼란스러움.

예:

$$
G' = (A', \tilde X', Y_{sub})
$$

근데 본문에선 또:

$$
\tilde A
$$

사용.

---

# 강력 추천하는 통일 방식

## 옵션 1 (가장 추천)

Stage 3 내부 learnable variable:

$$
\tilde A,\tilde X
$$

최종 output:

$$
G' = (\tilde A^*, \tilde X^*, Y_{sub})
$$

즉 prime 없애기.

---

## 옵션 2

최종 output만 prime:

$$
A',X'
$$

학습 중 변수는:

$$
\tilde A,\tilde X
$$

이것도 가능.

근데 혼용하지 마.

---

# 내가 추천하는 최종 스타일

진짜 추천:

| 역할 | notation |
|---|---|
| real subgraph adjacency | $A_{sub}$ |
| learnable adjacency | $\tilde A$ |
| optimized final adjacency | $\tilde A^*$ |
| real feature | $X_{sub}$ |
| learnable feature | $\tilde X$ |
| optimized final feature | $\tilde X^*$ |

이렇게.

---

# 3. $L_{orig}$ 대신 $L_{sub}$ 쓰면 안 되는가?

결론:

## YES.
오히려 $L_{sub}$ 가 더 정확함.

현재:

$$
L_{orig}
$$

라고 쓰면 대부분 독자는:

> “원본 전체 graph의 Laplacian?”

으로 이해함.

근데 실제로는:

$$
A_{sub}
$$

로부터 계산하잖아.

즉 실제 정의는:

$$
L_{sub}
=
I-D_{sub}^{-1/2}A_{sub}D_{sub}^{-1/2}
$$

임.

---

# 그래서 지금 notation의 핵심 문제

현재 논문은:

- orig = “원본 전체 그래프”
- orig = “원본 subgraph”

를 혼용함.

이건 notation consistency 측면에서 꽤 큰 issue야.

---

# 추천 수정

현재:

$$
L_{orig},\quad G_{origsub}
$$

추천:

$$
L_{sub},\quad G_{sub}
$$

그리고 synthetic counterpart:

$$
L_{\tilde A},
\quad
G_{\tilde A}
$$

혹은 단순히:

$$
L_{syn}
$$

---

# 가장 깔끔한 대응 구조

| Real | Synthetic |
|---|---|
| $A_{sub}$ | $\tilde A$ |
| $X_{sub}$ | $\tilde X$ |
| $L_{sub}$ | $L_{syn}$ |
| $G_{sub}$ | $G_{syn}$ |

이렇게 pair가 맞아야 함.

지금은:

- sub
- orig
- syn
- tilde
- prime

가 다 섞여 있어서 cognitive load가 큼.

---

# 4. Stage 2 → Stage 3 notation 흐름 (핵심)

이걸 논문에 그대로 넣어도 될 정도로 step-by-step으로 적어볼게.

---

# Stage 2 Output

Stage 1에서 선택된:

$$
V_s \subset V
$$

에 대해 induced subgraph 추출:

$$
A_{sub}=A[V_s,V_s]
$$

$$
X_{sub}=X[V_s]
$$

$$
Y_{sub}=Y[V_s]
$$

따라서:

$$
G_{sub}
=
(A_{sub},X_{sub},Y_{sub})
$$

를 얻음.

여기까지는 entirely real graph.

learnable parameter 없음.

---

# Stage 3 Initialization

이제 condensation optimization 시작.

learnable parameter 두 개 정의:

## (1) Learnable feature

$$
\tilde X \in \mathbb R^{n_s\times F}
$$

초기화:

$$
\tilde X^{(0)} = X_{sub}
$$

즉 real feature에서 시작.

---

## (2) Spectral coefficient

$$
c\in\mathbb R^K
$$

초기화:

$$
c^{(0)}=\mathbf 1
$$

혹은 random small perturbation.

---

# Synthetic adjacency reconstruction

Stage 1의 spectral basis:

$$
(U_K,\Lambda_K)
$$

를 이용해 adjacency reconstruction:

$$
\tilde A
=
f(U_K,\Lambda_K,c)
$$

여기서 $f$ 는 spectral reconstruction function.

즉:

- eigenvector basis는 frozen
- coefficient만 학습

---

# Synthetic graph 정의

이제 synthetic graph:

$$
G_{syn}
=
(\tilde A,\tilde X,Y_{sub})
$$

정의.

중요:

$$
Y_{sub}
$$

는 학습되지 않음.

즉 label은 real subgraph에서 그대로 inheritance.

---

# Laplacian 정의

## Real subgraph Laplacian

$$
L_{sub}
=
I-D_{sub}^{-1/2}A_{sub}D_{sub}^{-1/2}
$$

where

$$
(D_{sub})_{ii}
=
\sum_j |(A_{sub})_{ij}|
$$

---

## Synthetic Laplacian

$$
L_{syn}
=
I-D_{syn}^{-1/2}\tilde A D_{syn}^{-1/2}
$$

where

$$
(D_{syn})_{ii}
=
\sum_j |\tilde A_{ij}|
$$

---

# Loss computation

## Feature moment matching

real:

$$
\mu^{(c)}_{sub},
\sigma^{(c)}_{sub}
$$

synthetic:

$$
\mu^{(c)}_{\tilde X},
\sigma^{(c)}_{\tilde X}
$$

비교:

$$
L_{dm}
$$

---

## Spectral matching

$$
L_{spec}
=
m(tr(L_{syn}^k),tr(L_{sub}^k))
$$

---

## Heterophily matching

$$
L_{het}
=
(h(G_{syn})-h(G_{sub}))^2
$$

---

# Gradient flow (매우 중요)

$$
L_{dm}
\rightarrow
\tilde X
$$

만 업데이트.

반면:

$$
L_{spec},L_{het}
\rightarrow
\tilde A
\rightarrow
c
$$

업데이트.

즉 parameter dependency가 완전히 분리됨.

이건 논문에서 강조할 가치가 큼.

---

# 내가 가장 추천하는 notation 개편

진짜 추천하는 최종 버전:

| 현재 | 추천 |
|---|---|
| $L_{orig}$ | $L_{sub}$ |
| $G_{origsub}$ | $G_{sub}$ |
| $\mu_{orig}$ | $\mu_{sub}$ |
| $\mu_{syn}$ | $\mu_{\tilde X}$ |
| $A'$ | $\tilde A^*$ |
| $X'$ | $\tilde X^*$ |

---

# 마지막으로: 지금 notation의 가장 큰 문제

핵심은 이거야.

현재 논문은:

> “orig”가 원본 전체 그래프인지,
> 원본 subgraph인지 모호함.

이건 methodology readability에서 꽤 critical한 문제임.

특히 reviewer가 빠르게 읽을 때:

- $L_{orig}$
- $G_{origsub}$

이런 건 한 번에 이해 안 됨.

반면:

$$
L_{sub}
\leftrightarrow
L_{syn}
$$

는 즉시 대응 관계가 보임.

그래서 notation consistency가 훨씬 좋아져.

## Prompt:
14/05/2026, 18:39:51

1. 그럼 Stage2의 output (A_{sub},X_{sub},Y_{sub})에서부터 Stage3의 output이 되는 과정을 한꺼번에 볼 수 있도록 표로 만들어줄 수 있어? (Stage3의 output을 G′=(\tilde A^*,\tilde X^*,Y_{sub}​ 로 notation하고) 중간 과정에서 쓰이는 변수들의 정의, 설명도 함께

2. stage3에서 쓰이는 Loss들을 보면, L_{het}은 한번만 계산되는 scalar값인지? 이게 어떻게 loss update되어 유의미한 결과를 내는지 알 수 있을까? (왜냐면 h()는 heterophily ratio 구하는 공식인데, heterophily ratio는 scalar값이잖아)

3. learnable parameter인 \tilde X와 c가 어떻게 초기화되고 중간과정에서 어떻게 update되는지도 알려줘. c는 갑자기 튀어나온 변수같아서 명확히 이해가 안가.

4. \tilde A를 만들때, synthetic adjacency reconstruction을 한다고 했는데, 이게 정확히 무슨 뜻인지?

5. 내가 명확히 이해를 해야 논문 디펜스 할때, 교수님들께 제대로 methodology 설명을 할 수 있을테니, GNN을 잘 모르는 사람들이 봐도 명확히 이해가 가도록 flow를 그려줘.

## Response:
14/05/2026, 18:39:51

좋아. 지금 네가 이해해야 하는 핵심은 사실 하나야:

> **Stage 3는 “새 그래프를 처음부터 생성하는 과정”이 아니라,**
>  
> **Stage 2에서 얻은 real subgraph를 기반으로**
>  
> **feature와 edge strength를 미세 조정(refinement)하는 과정이다.**

이 관점으로 보면 전체 notation과 flow가 훨씬 명확해져.

---

# 1. Stage 2 → Stage 3 전체 Flow (가장 중요한 표)

아래 표는 논문 methodology에 거의 그대로 들어가도 될 수준으로 정리해볼게.

---

# 전체 Flow: $ (A_{sub},X_{sub},Y_{sub}) \rightarrow G' $

| Step | Variable | Shape | Learnable? | 의미 |
|---|---|---|---|---|
| Stage 2 output | $A_{sub}$ | $n_s \times n_s$ | ❌ | 선택된 노드들의 real adjacency |
|  | $X_{sub}$ | $n_s \times F$ | ❌ | 선택된 노드들의 real feature |
|  | $Y_{sub}$ | $n_s$ | ❌ | 선택된 노드들의 real label |
| Stage 3 init | $\tilde X^{(0)} = X_{sub}$ | $n_s \times F$ | ✅ | learnable condensed feature 초기값 |
|  | $c^{(0)}=\mathbf 1$ | $K$ | ✅ | spectral coefficient 초기값 |
| Frozen spectral basis | $U_K,\Lambda_K$ | $N\times K,\;K\times K$ | ❌ | Stage 1에서 얻은 eigenbasis |
| Adjacency reconstruction | $\tilde A=f(U_K,\Lambda_K,c)$ | $n_s\times n_s$ | indirectly | spectral coefficient로 생성된 synthetic adjacency |
| Synthetic graph | $G_{syn}=(\tilde A,\tilde X,Y_{sub})$ | — | partly | 학습 중 synthetic graph |
| Real graph | $G_{sub}=(A_{sub},X_{sub},Y_{sub})$ | — | ❌ | target graph |
| Real Laplacian | $L_{sub}$ | $n_s\times n_s$ | ❌ | real subgraph Laplacian |
| Synthetic Laplacian | $L_{syn}$ | $n_s\times n_s$ | indirectly | synthetic graph Laplacian |
| Feature statistics | $\mu^{(c)}_{\tilde X},\sigma^{(c)}_{\tilde X}$ | $F$ | indirectly | synthetic feature 통계 |
| Spectral moments | $\text{tr}(L_{syn}^2),\text{tr}(L_{syn}^3)$ | scalar | indirectly | synthetic spectrum 정보 |
| Heterophily ratio | $h(G_{syn})$ | scalar | indirectly | synthetic graph의 heterophily |
| Final loss | $L=L_{dm}+\lambda_{spec}L_{spec}+\lambda_{het}L_{het}$ | scalar | — | 최종 optimization objective |
| Final output | $G'=(\tilde A^*,\tilde X^*,Y_{sub})$ | — | — | 최종 condensed graph |

---

# 핵심 conceptual flow

이걸 말로 설명하면:

---

## Step 1

Stage 2에서:

$$
(A_{sub},X_{sub},Y_{sub})
$$

얻음.

이건 entirely real graph.

---

## Step 2

Stage 3에서:

- feature는 learnable copy 생성

$$
\tilde X \leftarrow X_{sub}
$$

- edge structure는 spectral coefficient로 parameterize

$$
c\rightarrow \tilde A
$$

---

## Step 3

synthetic graph:

$$
G_{syn}=(\tilde A,\tilde X,Y_{sub})
$$

를 real graph:

$$
G_{sub}=(A_{sub},X_{sub},Y_{sub})
$$

와 비슷하게 만들도록 optimization.

---

# 2. $L_{het}$ 는 scalar 하나인데 왜 meaningful한가?

이건 아주 좋은 질문이고,
교수님들도 물어볼 가능성 높음.

핵심은:

> “loss가 scalar라는 건 전혀 문제되지 않는다.”

딥러닝의 모든 최종 loss는 scalar임.

Cross entropy도 scalar 하나야.

---

# 중요한 건:

## “gradient가 parameter에 어떻게 전달되느냐”

이지 scalar 여부가 아님.

---

# $L_{het}$ 구조 다시 보기

$$
L_{het}
=
(h(G_{syn})-h(G_{sub}))^2
$$

여기서:

$$
h(G)
=
\frac{
\sum_{i,j}|A_{ij}|\,1[y_i\neq y_j]
}{
\sum_{i,j}|A_{ij}|
}
$$

---

# 여기서 중요한 부분

$G_{sub}$ 는 frozen.

즉:

$$
h(G_{sub})
$$

는 상수.

---

# 반면

$$
h(G_{syn})
=
h(\tilde A,Y_{sub})
$$

는:

$$
\tilde A
$$

에 의존.

그리고:

$$
\tilde A
$$

는:

$$
c
$$

에 의존.

즉 computational graph:

$$
c
\rightarrow
\tilde A
\rightarrow
h(G_{syn})
\rightarrow
L_{het}
$$

---

# 왜 meaningful한 update가 가능한가?

예를 들어:

현재 synthetic graph가:

- cross-class edge 너무 적다
- heterophily ratio 낮다

그러면:

$$
h(G_{syn}) < h(G_{sub})
$$

됨.

그러면 gradient가:

> “다른 class 사이 edge를 더 키워라”

방향으로 작동.

반대로 heterophily가 너무 높으면:

> “cross-class edge 줄여라”

방향으로 작동.

---

# 중요한 포인트

$L_{het}$ 는 scalar지만:

gradient는 adjacency matrix 전체에 대해 계산됨.

즉:

$$
\frac{\partial L_{het}}{\partial \tilde A_{ij}}
$$

가 edge마다 존재.

이게 핵심.

---

# 직관적으로 말하면

$$
L_{het}
$$

는:

> “전체 그래프의 heterophily level”을 맞추는 global regularizer

역할.

---

# 3. $\tilde X$ 와 $c$ 는 어떻게 initialize/update되는가?

---

# (1) $\tilde X$

초기화:

$$
\tilde X^{(0)}=X_{sub}
$$

즉:

- selected node feature를 그대로 복사
- 이후 gradient descent로 refinement

---

# update 경로

$$
L_{dm}
\rightarrow
\tilde X
$$

만 존재.

즉:

- feature distribution matching만 담당

adjacency와 무관.

---

# (2) $c$

이게 가장 어려운 부분.

사실 $c$ 는:

> “spectral basis들을 얼마나 섞을지 결정하는 coefficient”

야.

---

# 직관

Stage 1에서:

$$
U_K=[u_1,\dots,u_K]
$$

얻었잖아.

이 eigenvector들은:

- low-frequency structure
- high-frequency structure
- heterophily pattern

등을 담고 있음.

---

# 그런데

eigenvector만 있다고 adjacency가 완성되진 않음.

각 frequency를:

- 얼마나 강조할지
- 얼마나 약하게 할지

정해야 함.

그 weight가:

$$
c=[c_1,\dots,c_K]
$$

---

# 직관적 의미

| coefficient | 의미 |
|---|---|
| 큰 $c_k$ | 해당 frequency 강화 |
| 작은 $c_k$ | 해당 frequency 억제 |

---

# update 경로

$$
c
\rightarrow
\tilde A
\rightarrow
L_{spec},L_{het}
$$

즉:

- spectral structure
- heterophily structure

를 동시에 맞추도록 update됨.

---

# 중요한 포인트

$$
c
$$

는:

> adjacency를 직접 학습하는 대신,
> spectral space에서 low-dimensional하게 parameterization하는 방법

임.

이게 dense adjacency 직접 학습보다 훨씬 안정적.

---

# 4. “synthetic adjacency reconstruction”이 정확히 무슨 뜻인가?

이건 사실:

> “eigenvector basis를 조합해서 adjacency를 다시 만드는 것”

이야.

---

# 핵심 아이디어

그래프는 spectral decomposition 가능:

$$
L=U\Lambda U^\top
$$

즉 graph structure는:

- eigenvector
- eigenvalue

조합으로 표현 가능.

---

# 네 방법은

real subgraph adjacency를 직접 optimize 안 하고:

$$
c
$$

만 학습해서:

$$
\tilde A
$$

재구성.

---

# 직관적 그림

## 원본 방식 (GCond 류)

직접:

$$
A_{ij}
$$

모든 edge를 학습.

문제:

- unstable
- dense overfitting
- heterophily 깨짐

---

## 네 방식

먼저:

$$
U_K
$$

고정.

그 다음:

$$
c
$$

만 조정.

즉:

> “원본 graph spectral space 안에서만 adjacency를 움직이게 제한”

하는 것.

이게 핵심 contribution 중 하나임.

---

# 5. 디펜스용 전체 설명 Flow (GNN 잘 모르는 교수님 기준)

이건 발표용으로 거의 그대로 써도 됨.

---

# HetGC 핵심 아이디어

## 기존 Graph Condensation 문제

기존 방법은:

- adjacency를 처음부터 새로 생성
- dense synthetic graph 생성

→ homophily graph엔 맞지만 heterophily graph 구조 붕괴.

---

# HetGC 핵심 전략

HetGC는:

> “원본 graph의 중요한 노드와 spectral structure를 최대한 유지한 상태에서 compression”

을 목표로 함.

---

# 전체 pipeline

## Stage 1 — Spectral Node Selection

원본 graph의 spectral 정보를 분석해:

$$
V_s
$$

선택.

즉:

> “어떤 노드들을 남길 것인가?”

결정.

---

## Stage 2 — Real Subgraph Extraction

선택된 노드들로:

$$
G_{sub}
=
(A_{sub},X_{sub},Y_{sub})
$$

생성.

중요:

- edge는 synthetic이 아니라 real edge 유지
- 원본 topology 보존

---

## Stage 3 — Refinement

이제:

- feature는 learnable refinement
- adjacency는 spectral-space refinement

수행.

---

# Stage 3 핵심

## Feature path

$$
X_{sub}
\rightarrow
\tilde X
$$

class distribution 유지하도록 학습.

---

## Structure path

$$
c
\rightarrow
\tilde A
$$

spectral structure와 heterophily 유지하도록 학습.

---

# 최종 목표

최종 condensed graph:

$$
G'
=
(\tilde A^*,\tilde X^*,Y_{sub})
$$

가:

- feature distribution
- spectral topology
- heterophily ratio

를 모두 보존하도록 만드는 것.

---

# 교수님들이 좋아할 핵심 한 줄

이거 디펜스 때 매우 중요함:

> “HetGC does not generate an arbitrary synthetic graph from scratch.
Instead, it constrains the optimization inside the spectral space inherited from the original graph.”

이 문장 아주 중요해.

## Prompt:
15/05/2026, 13:50:35

그럼 stage3의 input은 \tilde X^{(0)}, c이고, stage3는 결국 L_dm, L_spec, L_het인데, 바뀐 notation에서의 L_dm, L_spec, L_het을 다시 적어주고, 어떻게 update되는지 알려줘. 그렇게 Final Loss 계산 후 final output은 논문에 어떻게 적어야 하는지도 알려줘(전체적으로 논문에 어떻게 적으면 좋을지에 대한 고찰)

## Response:
15/05/2026, 13:50:38

좋아. 이제부터는 notation을 완전히 정리된 상태로 맞춰서 설명할게.

네 methodology를 가장 깔끔하게 정리하면 사실 Stage 3는:

$$
(\tilde X^{(0)}, c^{(0)})
$$

를 optimization해서

$$
(\tilde A^*, \tilde X^*)
$$

를 얻는 과정이야.

즉 핵심은:

- $\tilde X$: feature refinement
- $c$: spectral-space adjacency refinement

이 두 parameter를 jointly optimize하는 것.

---

# 1. Stage 3를 가장 깔끔하게 정의하는 방법

논문에서 먼저 이렇게 명시하는 걸 추천.

---

# Stage 3 — Spectral-Constrained Graph Refinement

Given the real induced subgraph

$$
G_{sub}=(A_{sub},X_{sub},Y_{sub}),
$$

Stage 3 optimizes a learnable condensed feature matrix

$$
\tilde X \in \mathbb R^{n_s\times F}
$$

and spectral coefficient vector

$$
c\in\mathbb R^K
$$

to construct a refined condensed graph

$$
G'=(\tilde A^*,\tilde X^*,Y_{sub}).
$$

The optimization objective preserves:

1. class-conditional feature statistics,
2. spectral topology,
3. heterophily structure.

---

이 framing이 아주 중요함.

왜냐면:

- Stage2 = extraction
- Stage3 = refinement

가 명확해지거든.

---

# 2. Stage3 input/output 구조 (매우 중요)

## Input

### Fixed tensors

$$
A_{sub},X_{sub},Y_{sub}
$$

$$
U_K,\Lambda_K
$$

---

### Learnable parameters

$$
\tilde X^{(0)}=X_{sub}
$$

$$
c^{(0)}=\mathbf 1
$$

---

## Output

optimization 종료 후:

$$
\tilde X^*,c^*
$$

얻음.

그리고:

$$
\tilde A^*
=
f(U_K,\Lambda_K,c^*)
$$

재구성.

최종 condensed graph:

$$
G'
=
(\tilde A^*,\tilde X^*,Y_{sub})
$$

---

# 3. 추천 notation 기준의 Loss 재정리

이제 제일 중요.

---

# (1) Feature Moment Matching

현재 네 notation 문제를 해결한 버전.

---

## Class-wise statistics

For class $c$:

$$
\mu_{sub}^{(c)}
=
\frac1{|V_c|}
\sum_{i\in V_c}
X_{sub}[i]
$$

$$
\sigma_{sub}^{(c)2}
=
\mathrm{Var}(X_{sub}[i])
$$

---

Synthetic feature statistics:

$$
\mu_{\tilde X}^{(c)}
=
\frac1{|V_c|}
\sum_{i\in V_c}
\tilde X[i]
$$

$$
\sigma_{\tilde X}^{(c)2}
=
\mathrm{Var}(\tilde X[i])
$$

---

## Final loss

$$
L_{dm}
=
\frac1C
\sum_{c=1}^C
\left(
\|
\mu_{\tilde X}^{(c)}
-
\mu_{sub}^{(c)}
\|_2^2
+
0.1
\|
\sigma_{\tilde X}^{(c)2}
-
\sigma_{sub}^{(c)2}
\|_2^2
\right)
$$

---

# Gradient flow

VERY IMPORTANT.

$$
L_{dm}
\rightarrow
\tilde X
$$

만 update.

즉:

$$
\frac{\partial L_{dm}}{\partial \tilde X}\neq0
$$

but

$$
\frac{\partial L_{dm}}{\partial c}=0
$$

---

# 핵심 의미

이 loss는:

> “synthetic feature distribution이 real subgraph feature distribution을 유지하도록”

학습.

---

# (2) Spectral Topology Matching

이제 notation을 깔끔하게.

---

# Laplacians

## Real subgraph

$$
L_{sub}
=
I-D_{sub}^{-1/2}A_{sub}D_{sub}^{-1/2}
$$

---

## Synthetic graph

$$
L_{syn}
=
I-D_{syn}^{-1/2}\tilde AD_{syn}^{-1/2}
$$

---

# Spectral loss

$$
L_{spec}
=
m\!\left(
\frac{\mathrm{tr}(L_{syn}^2)}{n_s},
\frac{\mathrm{tr}(L_{sub}^2)}{n_s}
\right)
$$

$$
+
0.5
m\!\left(
\frac{\mathrm{tr}(L_{syn}^3)}{n_s},
\frac{\mathrm{tr}(L_{sub}^3)}{n_s}
\right)
$$

$$
+
0.3
m\!\left(
\frac{\|L_{syn}\|_F}{n_s},
\frac{\|L_{sub}\|_F}{n_s}
\right)
$$

---

# Gradient flow

$$
L_{spec}
\rightarrow
\tilde A
\rightarrow
c
$$

즉:

$$
\frac{\partial L_{spec}}{\partial c}\neq0
$$

but

$$
\frac{\partial L_{spec}}{\partial \tilde X}=0
$$

---

# 핵심 의미

이 loss는:

> “synthetic graph의 spectral signature가 real subgraph와 유사하도록”

만듦.

---

# (3) Heterophily Matching

---

# Heterophily ratio

$$
h(G)
=
\frac{
\sum_{i,j}|A_{ij}|\,1[y_i\neq y_j]
}{
\sum_{i,j}|A_{ij}|
}
$$

---

# Final loss

$$
L_{het}
=
(
h(G_{syn})
-
h(G_{sub})
)^2
$$

where

$$
G_{syn}=(\tilde A,\tilde X,Y_{sub})
$$

$$
G_{sub}=(A_{sub},X_{sub},Y_{sub})
$$

---

# Gradient flow

$$
L_{het}
\rightarrow
\tilde A
\rightarrow
c
$$

---

# 핵심 의미

이 loss는:

> “cross-class edge ratio를 유지하도록”

synthetic adjacency를 regularize.

---

# 4. Final Loss를 논문에서 어떻게 적는게 좋은가?

이건 지금 네 논문에서 꽤 중요하게 개선 가능한 부분임.

---

# 현재 문제

지금 논문은:

$$
L=L_{dm}+\lambda_{spec}L_{spec}+\lambda_{het}L_{het}
$$

만 적혀 있어서:

- 무엇이 learnable인지
- 어떤 loss가 어떤 parameter를 update하는지

안 보임.

---

# 추천 방식 (강력 추천)

이 문단 추가 추천.

---

# Optimization Objective

The learnable parameters in Stage 3 are the condensed feature matrix

$$
\tilde X
$$

and spectral coefficient vector

$$
c.
$$

The overall optimization objective is:

$$
L
=
L_{dm}
+
\lambda_{spec}L_{spec}
+
\lambda_{het}L_{het}.
$$

During optimization:

- $L_{dm}$ updates only $\tilde X$,
- $L_{spec}$ and $L_{het}$ update the spectral coefficients $c$ through the reconstructed adjacency $\tilde A$.

This decoupled optimization allows feature refinement and structural refinement to be learned independently while preserving the spectral constraints inherited from the original graph.

---

이거 진짜 중요함.

왜냐면 reviewer가:

> “뭐가 누구를 update하는거지?”

를 바로 이해 가능.

---

# 5. 최종 output을 논문에서 어떻게 framing하는게 좋은가?

이것도 중요.

---

# 현재 논문의 약간 애매한 부분

현재는:

> “synthetic graph를 만든다”

느낌인데,

실제로는:

- real subgraph 기반
- spectral-constrained refinement

이잖아.

---

# 내가 추천하는 framing

---

# Final condensed graph

After optimization, the final condensed graph is defined as

$$
G'
=
(\tilde A^*,\tilde X^*,Y_{sub}),
$$

where:

- $\tilde X^*$ is the optimized condensed feature matrix,
- $\tilde A^*$ is the reconstructed adjacency obtained from the optimized spectral coefficients $c^*$,
- $Y_{sub}$ is directly inherited from the selected real subgraph.

Unlike prior graph condensation methods that learn an unconstrained dense adjacency matrix, HetGC constrains the optimization within the spectral space inherited from the original graph.

---

이 문단 굉장히 좋아.

왜냐면:

- contribution
- notation
- 차별점

이 한번에 설명됨.

---

# 6. 지금 methodology에서 가장 중요한 conceptual clarification

이건 디펜스에서 매우 중요함.

---

# 네 방법은 사실 adjacency를 “직접” 학습하는 게 아니다

이게 핵심.

실제로 learnable parameter는:

$$
c
$$

뿐.

adjacency는:

$$
\tilde A=f(U_K,\Lambda_K,c)
$$

로 재구성됨.

즉:

> “spectral space 안에서 constrained optimization”

이야.

이게 핵심 contribution.

---

# 교수님들이 이해하기 쉬운 한 줄

이거 진짜 중요.

> “HetGC does not freely optimize every edge in the adjacency matrix.
Instead, it optimizes only spectral coefficients inside the original graph spectral basis.”

이 문장 디펜스에서 매우 강력함.

---

# 최종적으로 네 notation 구조는 이렇게 가는게 가장 깔끔함

| 역할 | Notation |
|---|---|
| Real extracted graph | $G_{sub}=(A_{sub},X_{sub},Y_{sub})$ |
| Learnable feature | $\tilde X$ |
| Learnable spectral coeff | $c$ |
| Reconstructed adjacency | $\tilde A$ |
| Synthetic graph | $G_{syn}=(\tilde A,\tilde X,Y_{sub})$ |
| Final graph | $G'=(\tilde A^*,\tilde X^*,Y_{sub})$ |

이 구조가 지금 네 논문에서는 가장 logical하고 readable해.

## Prompt:
15/05/2026, 14:03:48

내가 적은 논문의 method 부분이야. 너가 바꿔준 notation이랑 내가 적은 논문의 방향성을 고려해서 어떻게 적으면 좋을까?

[Attachment: june_paper_temp_0514 _methods.pdf]

## Response:
15/05/2026, 14:03:48

전체적으로 보면 네 method section은 이미 상당히 잘 짜여 있어. 특히:

- Stage-based pipeline
- spectral motivation
- induced subgraph 강조
- heterophily preservation

이런 큰 방향은 좋아.

근데 지금 가장 큰 문제는 딱 하나야:

> “수학적 개념 자체는 좋은데, notation과 parameter flow가 독자 머릿속에서 안 이어진다.”

즉 reviewer/professor 입장에서:

- 뭐가 input인지
- 뭐가 learnable인지
- 뭐가 frozen인지
- 어떤 loss가 누구를 update하는지
- 최종 output이 정확히 뭔지

가 한 번에 안 보임.

그리고 이건 사실 성능보다 더 critical할 수 있음.
왜냐면 methodology readability issue거든.

---

# 지금 네 method의 가장 큰 장점

이건 먼저 말할게.

네 방법은 사실:

## “graph generation”

이 아니라

## “spectral-constrained refinement”

에 가까움.

이 framing이 매우 중요해.

현재 논문은 약간:

> synthetic graph를 새로 만드는 느낌

인데,

실제로는:

- real subgraph extraction
- spectral-space constrained refinement

이 핵심이야.

이걸 더 강하게 드러내면 methodology quality가 훨씬 올라감.

---

# 내가 봤을 때 가장 먼저 고쳐야 하는 부분

진짜 중요 순서대로 말할게.

---

# 1. notation 통일 (최우선)

현재 혼재:

| 현재 | 문제 |
|---|---|
| $G'$ | final graph |
| $\tilde A$ | synthetic adjacency |
| $A'$ | sometimes same meaning |
| $L_{orig}$ | actually subgraph Laplacian |
| $G_{orig-sub}$ | awkward |
| $\mu_{orig}$ | full graph인지 subgraph인지 unclear |

이게 가장 큰 readability issue.

---

# 추천하는 최종 notation 구조

진짜 강력 추천:

| 역할 | notation |
|---|---|
| Original graph | $G=(A,X,Y)$ |
| Extracted real subgraph | $G_{sub}=(A_{sub},X_{sub},Y_{sub})$ |
| Learnable feature | $\tilde X$ |
| Spectral coefficient | $c$ |
| Reconstructed adjacency | $\tilde A$ |
| Synthetic graph during optimization | $G_{syn}=(\tilde A,\tilde X,Y_{sub})$ |
| Final optimized graph | $G'=(\tilde A^*,\tilde X^*,Y_{sub})$ |

이게 지금 제일 logical함.

---

# 특히 꼭 바꿔야 하는 것

## 현재:

$$
L_{orig}
$$

---

## 추천:

$$
L_{sub}
$$

이건 거의 반드시 바꾸는 게 좋음.

왜냐면 현재 definition은:

$$
L_{orig}
=
I-D_{sub}^{-1/2}A_{sub}D_{sub}^{-1/2}
$$

인데,

reader 입장에서는:

> “orig인데 왜 subgraph Laplacian이지?”

됨.

이건 notation inconsistency.

---

# 2. Stage 3의 목적을 더 명확하게 framing해야 함

현재는 Stage3가:

> “loss optimization stage”

처럼 보이는데,

사실 핵심은:

---

# 진짜 의미

Stage 3는:

> “real subgraph를 spectral space 안에서 refinement하는 과정”

임.

---

# 그래서 introduction sentence를 이렇게 바꾸는 걸 추천

현재보다 훨씬 좋아짐.

---

## 추천 문장

### Before

Stage 3 optimizes condensation losses.

### After (추천)

Stage 3 refines the extracted real subgraph inside the spectral space inherited from the original graph. Specifically, HetGC optimizes a learnable feature matrix $\tilde X$ and spectral coefficient vector $c$ to preserve feature statistics, spectral topology, and heterophily structure.

---

이 framing 진짜 중요함.

---

# 3. 지금 논문에서 가장 부족한 부분:
# “parameter dependency 설명”

이거 꼭 넣어야 함.

현재 reader는:

- 뭐가 누구를 업데이트하는지
- gradient flow가 어떻게 되는지

파악하기 힘듦.

---

# 네 논문에 반드시 추가 추천하는 표

진짜 강력 추천.

---

# Table — Gradient flow in Stage 3

| Loss | Updates $\tilde X$? | Updates $c$? | 목적 |
|---|---|---|---|
| $L_{dm}$ | ✅ | ❌ | feature distribution preservation |
| $L_{spec}$ | ❌ | ✅ | spectral topology preservation |
| $L_{het}$ | ❌ | ✅ | heterophily preservation |

---

이 표 엄청 중요함.

왜냐면 네 method의 구조적 clarity를 만들어줌.

---

# 4. synthetic adjacency reconstruction 설명 강화 필요

현재 수식:

$$
\tilde A
=
U_K^{(s)}
\mathrm{diag}(\sigma(c))
U_K^{(s)\top}
$$

은 좋은데,

reader 입장에서:

> “왜 갑자기 이런 reconstruction이 나오지?”

느낌 강함.

---

# 반드시 들어가야 하는 설명

이 문단 추천.

---

# Recommended paragraph

Instead of directly optimizing every edge entry in the adjacency matrix, HetGC constrains the optimization inside the spectral basis inherited from the original graph. The learnable coefficient vector $c$ controls the contribution of each spectral component, and the synthetic adjacency is reconstructed as

$$
\tilde A
=
U_K^{(s)}
\mathrm{diag}(\sigma(c))
U_K^{(s)\top}.
$$

This parameterization prevents unconstrained dense graph generation and preserves the global spectral structure of the original graph.

---

이 문단 거의 반드시 필요.

---

# 5. 지금 논문에서 가장 아쉬운 conceptual gap

이거 진짜 중요.

현재 reader는:

- 왜 $c$가 필요한지
- 왜 adjacency를 직접 optimize 안 하는지

직관적으로 이해 안 됨.

---

# 반드시 추가 추천하는 intuition

이거 methodology somewhere에 넣는 걸 추천.

---

# Intuition paragraph

Directly learning a dense synthetic adjacency matrix often leads to unstable optimization and topology distortion, especially in heterophily graphs. Instead, HetGC optimizes only low-dimensional spectral coefficients while keeping the spectral basis fixed. This constrains the learned graph inside the spectral manifold of the original graph.

---

이거 들어가면 contribution clarity 훨씬 좋아짐.

---

# 6. 지금 method에서 제일 좋은 부분

이건 유지해야 함.

---

# 좋은 점

## induced subgraph inheritance 설명

이 부분 좋음.

특히:

- interlacing theorem
- spectral inheritance

좋음.

---

## heterophily motivation

좋음.

특히:

$$
\mathrm{tr}(L^3)
$$

와 high-frequency asymmetry 연결한 부분 꽤 좋음.

---

# 근데 여기서도 notation 정리 필요

현재:

$$
L_{orig}
\leftrightarrow
L_{syn}
$$

인데,

추천:

$$
L_{sub}
\leftrightarrow
L_{syn}
$$

---

# 7. Figure flow도 바꾸면 좋음

현재 figure는 mathematical symbol overload가 큼.

교수님들 입장에서:

> “기호는 많고 flow는 잘 안 보이는 그림”

될 가능성 높음.

---

# 추천 Figure 구조

진짜 추천.

---

# Stage 1

Original graph

$$
G=(A,X,Y)
$$

↓

Spectral decomposition

$$
(U_K,\Lambda_K)
$$

↓

Node selection

$$
V_s
$$

---

# Stage 2

Extract induced subgraph

$$
G_{sub}
=
(A_{sub},X_{sub},Y_{sub})
$$

---

# Stage 3

Initialize:

$$
\tilde X^{(0)}=X_{sub}
$$

$$
c^{(0)}=\mathbf 1
$$

↓

Reconstruct adjacency

$$
c
\rightarrow
\tilde A
$$

↓

Loss optimization

$$
L_{dm},L_{spec},L_{het}
$$

↓

Final graph

$$
G'
=
(\tilde A^*,\tilde X^*,Y_{sub})
$$

---

이 flow가 훨씬 intuitive함.

---

# 8. 가장 중요한 최종 조언

네 논문은 지금:

## “수학은 좋은데 notation이 reader를 막고 있는 상태”

야.

특히:

- orig
- sub
- syn
- tilde
- prime

가 섞인 게 가장 큰 문제.

---

# 네 논문의 strongest framing

이걸 계속 밀어야 함.

---

# 핵심 contribution framing

HetGC does not generate an arbitrary synthetic graph from scratch.

Instead, it:

1. extracts a real induced subgraph,
2. preserves the original spectral basis,
3. refines the graph through low-dimensional spectral coefficients.

---

이 framing이 네 논문의 핵심 identity야.

지금보다 이 방향으로 정리하면 methodology readability가 훨씬 올라갈 거야.

## Prompt:
15/05/2026, 14:23:13

\tilde A = f(U_K , \Lambda_K , c) 인데 , c가 어떻게 계산되어 업데이트 되는건지? f는 코드에서 뭔지? 결국 c는 L_spec과 L_het에서 사용되는데, 이건 코드를 직접 봐야 아는부분인지? (일단 코드 첨부는 해뒀어)

[Attachment: advanced_condensation_strategies(1).py]

## Response:
15/05/2026, 14:23:19

응, 이건 이제 거의 “코드 구현을 봐야만 완전히 이해되는 부분”이 맞아.  
근데 네가 올린 코드와 method를 보면, 이제 전체 구조가 명확하게 연결돼.

결론부터 말하면:

---

# 핵심 결론

네 논문에서:

$$
\tilde A = f(U_K,\Lambda_K,c)
$$

라고 쓴 $f$ 는 실제 코드상으로는 거의:

$$
\tilde A
=
U_K^{(s)}
\operatorname{diag}(\sigma(c))
U_K^{(s)\top}
$$

를 의미해.

즉:

- $U_K^{(s)}$: 선택된 subgraph node 기준 eigenvector basis
- $c$: learnable spectral coefficient
- $\sigma(c)$: sigmoid를 씌운 positive spectral weight

를 사용한 spectral reconstruction.

그리고:

$$
c
$$

는 실제로:

$$
L_{spec}
+
L_{het}
$$

두 loss의 gradient를 받아서 Adam으로 업데이트됨. `claude_dialogue_0502.pdf`

---

# 1. 코드 기준으로 c의 정체

코드에서:

```python
self.spectral_coeffs = nn.Parameter(
    torch.ones(len(self.selected_indices), device=device)
)
```

즉:

$$
c \in \mathbb R^K
$$

는 그냥 learnable parameter vector야. `advanced_condensation_strategies.py`

---

# 중요한 의미

즉 $c$는:

- adjacency matrix 자체가 아니라
- spectral component별 scaling factor

임.

---

# 직관적으로

각 eigenvector component:

$$
u_k
$$

마다:

> “이 frequency를 얼마나 강하게 사용할 것인가?”

를 결정하는 weight.

---

# 2. 그럼 f는 코드에서 정확히 뭐냐?

네 method에서는:

$$
\tilde A = f(U_K,\Lambda_K,c)
$$

라고 추상적으로 적었는데,

실제로는 코드+설명상:

$$
\tilde A
=
U_K^{(s)}
\operatorname{diag}(\sigma(c))
U_K^{(s)\top}
$$

가 사실상 정확한 형태야. `claude_dialogue_0502.pdf`

---

# 여기서 sigmoid가 중요한 이유

코드 설명에:

> sigmoid-weighted spectral reconstruction `ch3_methodology.md`

라고 되어 있음.

즉:

$$
\sigma(c_k)\in(0,1)
$$

로 bounded weight를 사용.

---

# 왜 sigmoid를 쓰는가?

이유:

adjacency reconstruction이 폭발하지 않게.

즉:

| without sigmoid | problem |
|---|---|
| 큰 양수/음수 coefficient | adjacency instability |
| spectral explosion | Laplacian unstable |

---

# 그래서 실제 reconstruction은

사실상:

$$
\tilde A
=
\sum_{k=1}^K
\sigma(c_k)\,
u_k u_k^\top
$$

와 거의 같은 의미.

---

# 이 표현이 디펜스에서 매우 중요함

왜냐면 교수님이:

> “c가 도대체 뭔데?”

라고 물으면,

너는 이렇게 답해야 해.

---

# 디펜스용 핵심 답변

> “$c$ is not an edge parameter.
>
> It is a low-dimensional spectral weighting vector that controls how strongly each eigencomponent contributes to the reconstructed adjacency.”

이게 핵심.

---

# 3. c는 어떻게 업데이트되는가?

이게 진짜 중요.

---

# computational graph

실제로:

$$
c
\rightarrow
\tilde A
\rightarrow
L_{syn}
\rightarrow
L_{spec}
$$

그리고:

$$
c
\rightarrow
\tilde A
\rightarrow
h(G_{syn})
\rightarrow
L_{het}
$$

---

# 즉 gradient는:

$$
\frac{\partial L_{spec}}{\partial c}
+
\frac{\partial L_{het}}{\partial c}
$$

가 합쳐져서 들어감.

---

# 반면

$$
L_{dm}
$$

은:

$$
\tilde X
$$

만 업데이트.

---

# 코드/문서에서도 명시됨

네 pdf 정리에서 이미 아주 잘 적혀 있음:

$$
c
\leftarrow
L_{spec}+L_{het}
$$

gradient source. `claude_dialogue_0502.pdf`

---

# 4. 왜 c가 갑자기 튀어나온 느낌이 드는가?

이건 솔직히 네 논문의 현재 method section 구조 때문이 맞아.

현재는:

- $c$ 등장
- reconstruction 등장
- loss 등장

사이에 intuition bridge가 약함.

---

# 반드시 추가해야 하는 설명

이 문단 거의 필수.

---

# 추천 문단

Instead of directly optimizing every edge entry in the adjacency matrix, HetGC parameterizes the synthetic adjacency in the spectral domain. Specifically, a learnable coefficient vector

$$
c \in \mathbb R^K
$$

controls the contribution strength of each spectral component. The reconstructed adjacency is defined as

$$
\tilde A
=
U_K^{(s)}
\operatorname{diag}(\sigma(c))
U_K^{(s)\top},
$$

where $\sigma(\cdot)$ denotes the sigmoid function.

This formulation constrains the optimization inside the spectral basis inherited from the original graph and prevents unstable dense adjacency generation.

---

이거 들어가야 reader가 이해함.

---

# 5. 사실 네 방법의 진짜 핵심 contribution

이제 코드까지 보면 명확해짐.

네 방법은 사실:

## adjacency learning

이 아니라

## spectral filtering coefficient learning

이야.

---

# 기존 GCond 류

직접:

$$
A_{ij}
$$

전체를 학습.

---

# 네 방법

오직:

$$
c_k
$$

만 학습.

즉:

| 방식 | learnable dimension |
|---|---|
| direct adjacency | $n_s^2$ |
| HetGC | $K$ |

엄청 큰 차이.

---

# 이건 논문에서 훨씬 더 강조해야 함

왜냐면:

- parameter efficiency
- stability
- spectral preservation

세 개가 동시에 설명됨.

---

# 6. 지금 notation 기준에서 가장 정확한 표현

이제 완전히 정리 가능.

---

# Stage 3 parameterization

The learnable parameters in Stage 3 are:

$$
\tilde X \in \mathbb R^{n_s\times F}
$$

and

$$
c \in \mathbb R^K.
$$

The synthetic adjacency is reconstructed in the spectral domain as

$$
\tilde A
=
U_K^{(s)}
\operatorname{diag}(\sigma(c))
U_K^{(s)\top}.
$$

The coefficient vector $c$ is updated through gradients from both

$$
L_{spec}
$$

and

$$
L_{het},
$$

while the feature matrix $\tilde X$ is updated only through

$$
L_{dm}.
$$

---

이 문단 지금 네 논문에 거의 반드시 필요한 수준임.

---

# 7. 아주 중요한 conceptual clarification

지금 네 방법은:

> “spectral basis는 frozen”
>
> “spectral coefficient만 learnable”

임.

즉:

$$
U_K
$$

는 고정.

$$
c
$$

만 바뀜.

---

# 이 의미는 엄청 중요함

왜냐면:

> “원본 그래프의 spectral manifold 안에서만 graph refinement”

한다는 뜻이거든.

이게 heterophily preservation의 핵심 논리야.

---

# 마지막으로: 지금 네 method에서 가장 중요한 한 문장

이거 진짜 중요.

> “HetGC does not directly optimize the adjacency matrix itself.
Instead, it optimizes only low-dimensional spectral coefficients while keeping the spectral basis fixed.”

이 문장 methodology에 꼭 들어가는 걸 추천해.



---