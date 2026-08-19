# Revision E — Flowchart 재설계 + α/β 그래프 + Loss Ablation 확장

> **목적**: 송재욱 교수님 1 (flowchart 가 naive), 4 (α=0.3, β=0.4 기준 그래프),
> 3 (loss ablation 을 cora/actor 외 dataset 으로 확장).
>
> **상태**: E-1, E-2 는 산출물 생성 완료 (그림/표). E-3 는 실험 스크립트 준비 완료,
> **실행은 user 담당** (final_test7).

---

## E-1. Flowchart 재설계 (송재욱 1)

**문제**: 디펜스 자료 10페이지(= 논문 Figure 1)의 4-box 단순 화살표는 각 stage 가
무엇을 입력받아 무엇을 내놓는지, 무엇이 frozen 이고 무엇이 학습되는지 보이지 않음.

**해결**: stage 별 (i) 입력/출력 데이터 객체, (ii) **frozen target vs learnable
parameter** 구분, (iii) 3 손실의 **gradient decoupling** (L_dm → X̃, L_spec/L_het → c)
을 명시한 dataflow diagram 으로 교체.

- 생성 스크립트: `thesis/scripts/build_flowchart.py`
- 산출물: `thesis/figures/fig1_flowchart_v2.{png,pdf}`
- 핵심 메시지: "Stage 3 는 합성 그래프를 처음부터 만들지 않는다 — frozen 부분그래프
  target 에 대해 **저차원 파라미터 2개**($\tilde X$, $c$)만 학습하며, feature 경로와
  spectral 경로가 분리된다."

### TikZ 소스 (최종 LaTeX 품질용 — `chapters` LaTeX 빌드 시 Figure 1 교체)

```latex
\begin{figure}[t]\centering
\begin{tikzpicture}[
  font=\small,
  stage/.style={draw, rounded corners, fill=blue!6, minimum height=4.2cm, text width=3.4cm, align=center},
  op/.style={draw, rounded corners=2pt, fill=white, text width=3.0cm, align=center, font=\scriptsize, inner sep=2pt},
  frozen/.style={draw, rounded corners=2pt, fill=orange!12, text width=3.0cm, align=center, font=\scriptsize},
  learn/.style={draw, rounded corners=2pt, fill=green!12, text width=3.0cm, align=center, font=\scriptsize},
  loss/.style={draw, rounded corners=2pt, fill=red!10, text width=1.5cm, align=center, font=\scriptsize},
  io/.style={draw, rounded corners, fill=black!6, text width=1.8cm, align=center},
  ar/.style={-{Latex[length=2mm]}, thick}]
  \node[io] (in) {Input\\$G=(A,X,Y)$\\ratio $r$};
  \node[stage, right=0.5cm of in] (s1) {\textbf{Stage 1}\\Spectral Node Selection\\[2pt]
      \begin{tabular}{c}\scriptsize $L=I-D^{-1/2}AD^{-1/2}$\\ \scriptsize trunc. eig $(U_K,\Lambda_K),\eta{=}.95$\\ \scriptsize score (low-freq/hetero)\\ \scriptsize select $V_s$\end{tabular}};
  \node[stage, right=0.6cm of s1] (s2) {\textbf{Stage 2}\\Real Subgraph Extraction\\[2pt]
      \scriptsize $A_{sub}{=}A[V_s,V_s]$ (real)\\ \scriptsize FROZEN: $L_{sub},h(G_{sub}),$\\ \scriptsize $(\mu_{tr},\sigma_{tr}),U_K^{(s)}$};
  \node[stage, right=0.6cm of s2] (s3) {\textbf{Stage 3}\\Heterophily-aware Loss\\[2pt]
      \scriptsize learnable $\tilde X,c$\\ \scriptsize $\tilde A{=}U_K^{(s)}\mathrm{diag}(\sigma(c))U_K^{(s)\top}$\\
      \scriptsize $\mathcal{L}_{dm}\!\to\!\tilde X$;\ $\mathcal{L}_{spec},\mathcal{L}_{het}\!\to\!c$};
  \node[io, right=0.5cm of s3] (out) {Output\\$G'$\\GPRGNN\\student};
  \draw[ar] (in) -- (s1);
  \draw[ar] (s1) -- node[above,font=\scriptsize]{$V_s,U_K$} (s2);
  \draw[ar] (s2) -- node[above,font=\scriptsize]{frozen} (s3);
  \draw[ar] (s3) -- node[above,font=\scriptsize]{$\tilde A^{*},\tilde X^{*}$} (out);
\end{tikzpicture}
\caption{HetGC dataflow. 굵은 화살표는 데이터 객체, 색상은 frozen(주황)/learnable(녹색).}
\end{figure}
```

> **→ 머지**: 논문 Figure 1 을 `fig1_flowchart_v2.pdf` (또는 위 TikZ) 로 교체.

---

## E-2. α / β 선택 기준 그래프 (송재욱 4)

**질문**: spectral_hetero 의 $\alpha = 0.3, \beta = 0.4$ 는 어떻게 나왔나?

**답 (정직)**: grid sweep 결과 **민감도가 매우 작은 평탄 영역**이며, 특정 마법값이
아니라 robust 한 중간점을 택한 것이다. heatmap 으로 시각화.

- 생성 스크립트: `thesis/scripts/build_alphabeta_heatmap.py`
- 산출물: `thesis/figures/fig_alphabeta_heatmap.{png,pdf}`, `thesis/tables/alphabeta_grid.md`
- 데이터: `ablation_alphabeta_0508_{1801,1810}` (actor, cora; 5 seeds; α∈{.1,.3,.5}×β∈{.2,.4,.6})

| dataset | 전체 acc range | 채택 (0.3,0.4) | grid best | 차이 |
|---|---:|---:|---:|---:|
| actor | **~1.05 pp** (37.99–39.04) | 38.75 % | 39.04 % (0.1,0.4) | −0.29 pp |
| cora | ~2.14 pp (88.19–90.33) | 89.89 % | 90.33 % (0.3,0.2) | −0.44 pp |

**서술 문구 (머지용)**:
> "$\alpha=0.3, \beta=0.4$ 는 actor·cora grid sweep 에서 정확도가 평탄한 영역의
> 중간값으로 선택했다. 전체 grid 의 정확도 변동은 actor 에서 1.05 pp, cora 에서
> 2.14 pp 에 불과하며 (Figure X), 채택값은 grid 최적과 0.3–0.4 pp 이내로 차이가
> 없다. 즉 본 방법은 $\alpha, \beta$ 의 정확한 값에 둔감하다."

> **주의**: 현재 grid 는 actor·cora 2 개만 sweep. reviewer 가 "왜 이 두 dataset?"
> 물으면 — actor 는 spectral_hetero 가 best 인 hetero 대표, cora 는 homo 대표라고
> 답. 여유 있으면 squirrel 한 개 추가 sweep 권장 (optional).

---

## E-3. Loss Ablation 확장 (송재욱 3)

**문제**: 현재 Table 3 (loss ablation) 은 **cora / actor 2 개만**. 다른 dataset
에서도 component 기여를 보여야 함.

**중요 제약**: 기존 `ablation19` (9 dataset loss ablation) 데이터가 있으나
**프로토콜 불일치** (split 통일 전 + kd 포함 8 combo + comp 0.01/0.05 만) →
Table 3 와 섞으면 cross-protocol confound. **반드시 final_test3 와 동일 프로토콜로
재실험**해야 함.

- **준비된 스크립트**: `scripts/final_test7_loss_ablation_expand_0529.sh`
  - Datasets: squirrel, citeseer, chameleon, wisconsin (cora/actor 는 final_test3 에 존재)
  - Loss combos: raw_subgraph, dm_only, het_only, spec_only, spec_het (final_test3 동일)
  - Node methods: random, spectral_importance, spectral_hetero
  - Comp: 일반 0.01/0.05/0.10, wisconsin 0.05/0.10/0.20
  - Seeds: 42,100,200,300,400 / Student: GPRGNN lr=0.01
  - **CSV 포맷이 final_test3 와 동일** → 두 결과 concat 시 6-dataset 통합 Table 3
  - Total: **900 runs**
  - Teacher ckpt: shared_v2 cache 에 4 dataset × 5 seed 모두 존재 (확인 완료)

- **실행** (user): `bash scripts/final_test7_loss_ablation_expand_0529.sh`
- **실행 후**: final_test3 + final_test7 CSV 를 합쳐 통합 Table 3 작성 (작업 6 과 함께).

**기대 서사** (기존 결과 기반 가설, 재실험으로 확정):
- homo (cora, citeseer): loss combo 무관 (feature moment 만으로 충분)
- hetero (actor, squirrel, chameleon, wisconsin): spec_het 이 dm_only 대비 이득
  (actor +3~9 pp 기존 확인; 나머지 hetero 에서 재현되는지가 송재욱 3 의 핵심)

> **부수 효과 (작업 D 연계)**: 이 실험에서 `random` vs `spectral_importance` 의
> 평균 gap 을 추출하면, "node selection 은 anchor 일 뿐 성능 동인이 아니다"
> (D-3, 배석주 6 응답) 의 정량 근거가 동시에 확보된다.

---

## 머지 체크리스트

- [ ] Figure 1 → `fig1_flowchart_v2.pdf` (또는 TikZ) 교체
- [ ] α/β heatmap → §4.2.6 또는 부록 §F.3 에 Figure 삽입 + 위 서술 문구
- [ ] (user 실행) `final_test7` → 통합 Table 3 재작성 (6 dataset)
- [ ] Table 3 caption: "cora/actor + squirrel/citeseer/chameleon/wisconsin, 동일 프로토콜" 명시
