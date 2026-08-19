# Revision B — 최신 Baseline (SGDD/GCDM) 통합 시 버그 수정 이력

> **목적**: 박철진·배석주·송재욱 교수님 (최신 GC 비교 부재) 대응으로 SGDD·GCDM 을
> heterophily dataset (squirrel/chameleon/actor/wisconsin) 에 추가 실행하는 과정의
> 환경 문제 2건 기록. **이 파일은 reproducibility 문서이자, 추후 논문 Appendix 의
> "baseline reproduction notes" 초안.**
>
> **상태**: 두 버그 모두 수정·검증 완료. 대규모 sweep 은 user 실행.

---

## Fix B-1 — SGDD/GCDM method config 누락 (AttributeError)

**증상**: `squirrel_sgdd_*.log` 등에서
```
No config file found or error in json format, please use method_config(args)
...
AttributeError: 'Obj' object has no attribute 'ep_ratio'
```

**원인**: GraphSlim 의 `method_config()` (graphslim/config.py:241) 는
`configs/{method}/{dataset}.json` 을 읽어 method-specific hyperparameter
(ep_ratio, opt_scale, sinkhorn_iter 등) 를 채운다. squirrel/chameleon/actor/wisconsin
은 원본 GraphSlim 에 없던 dataset 이라 **해당 JSON 이 부재** → SGDD 의 IGNR 가
참조하는 `ep_ratio` 미설정 → AttributeError. (cora/citeseer 는 JSON 이 있어 정상.)

**수정**: 4 개 dataset 용 config JSON 을 기존 small-transductive 템플릿에서 복제.
- `configs/sgdd/{squirrel,chameleon,actor,wisconsin}.json` ← `sgdd/citeseer.json` 복제
- `configs/gcdm/{squirrel,chameleon,actor,wisconsin}.json` ← `gcdm/cora.json` 복제

> **공정성 노트**: 이들은 heterophily 전용으로 *튜닝한* 값이 아니라 **표준
> small-transductive 기본 템플릿**이다. (cora/citeseer 와 동일한 outer/inner loop,
> opt_scale 등.) baseline 을 의도적으로 약화/강화하지 않았음을 논문에 명시 권장.
> `mx_size` 는 합성 그래프 크기가 아니라 OT 참조 블록 크기일 뿐이며
> (sgdd.py:33–36 에서 그래프보다 크면 자동 clamp) 결과에 영향 없음을 확인.

---

## Fix B-2 — SGDD OT regularizer 의 SVD 발산 (LinAlgError)

**증상**: `actor_sgdd_r0.10_s300.log` 등에서 ~97 epoch 부근
```
torch.svd: During SVD computation ... failed to converge (fallback)
...
torch._C._LinAlgError: linalg.svd: The algorithm failed to converge because
the input matrix is ill-conditioned or has too many repeated singular values
(error code: 363).
```
위치: `ignr.py:opt_loss → mx_inv_sqrt → torch.svd(adj)`.

**원인**: SGDD 의 optimal-transport 정규화 항은 합성 인접행렬 `adj` 의
inverse-sqrt 를 SVD 로 계산한다. heterophily dataset 의 high reduction rate 에서는
induced subgraph 가 극도로 sparse (actor r=0.10: 364 노드에 **induced edges 65 개**)
→ Laplacian 이 거의 degenerate (repeated/zero singular values 다수) → GPU cusolver
SVD 가 수렴 실패. seed/r 조합에 따라 학습 도중 adj 가 degenerate 해지는 순간 발생.

**수정 (2단계, 최종은 jitter)**:

**1차 (backstop) — try/except 복원** (ignr.py:184–190): upstream 이 작성했다가
주석 처리한 fallback 을 되살려 SVD 실패 시 그 step OT 를 건너뛴다.
```python
try:
    opt_loss = self.opt_loss(adj)
except Exception as e:
    print(f'[SGDD] opt_loss SVD failed, skipping OT term this step: {e}')
    opt_loss = torch.tensor(0.0, device=self.device)
return adj, opt_loss
```
→ 크래시는 막지만, 문제 cell(actor r=0.10 s300)은 SVD 가 **거의 매 step 실패**
(118 epoch 동안 390 회) → ① 매번 cusolver 시도→CPU fallback→실패 사이클로 **극도로
느려지고** ② **OT 항이 사실상 항상 비활성**. try/except 단독으로는 불충분.

**2차 (primary fix) — SVD 전 diagonal jitter** (ignr.py:`mx_inv_sqrt`):
```python
jitter = 1e-4 * torch.eye(mx.shape[-1], device=mx.device, dtype=mx.dtype)
U, D, V = torch.svd(mx + jitter)
```
near rank-deficient 행렬을 well-conditioned 로 만들어 SVD 가 수렴 → OT 항을 **유지**
하면서 속도 정상화. (ill-conditioned inverse-sqrt 의 표준 정규화.)

**검증 (actor r=0.10 s300, GCN eval, jitter 적용 후)**:
- SVD fallback: **390 → 0 회**
- end-to-end 완주, 실제 정확도 산출: `Test Mean Accuracy: 26.14 +/- 0.41`
- (heterophily 에서 SGDD 가 GCN eval 로 26% 대인 것은 예상된 약한 baseline 성능)

**Regression 확인 (cora r=0.05 s42, GPRGNN eval)**: jitter 전 74.42±2.54 →
jitter 후 75.42±2.16, SVD fallback 0 회. 차이는 std 범위 내 → homophily cell 무영향.

> **공정성 노트**: (1) jitter 1e-4 는 well-conditioned 한 homophily cell(cora 등)
> 에는 영향이 무시 가능하며 (위 regression 확인), ill-conditioned cell 에서만
> 정규화로 작동한다.
> (2) try/except backstop 은 그대로 유지하여 만일의 SVD 실패에도 크래시를 방지.
> (3) 논문에는 "SGDD 의 OT 정규화에 쓰이는 inverse-sqrt SVD 가 극히 sparse 한
> heterophily induced graph 에서 수렴 실패하여, $10^{-4}$ diagonal jitter 로
> 정규화했다" 로 1줄 각주 권장.

---

## 수정 파일 요약 (GraphSlim, baseline 라이브러리)

| 파일 | 변경 | 종류 |
|---|---|---|
| `configs/sgdd/{squirrel,chameleon,actor,wisconsin}.json` | 신규 (citeseer 템플릿) | config 추가 |
| `configs/gcdm/{squirrel,chameleon,actor,wisconsin}.json` | 신규 (cora 템플릿) | config 추가 |
| `models/ignr.py` (184–190) | try/except guard 복원 | 수치 안정성 |

> SPECGC 코어 코드는 수정하지 않음. 모두 baseline 라이브러리(GraphSlim) 측 변경.

## 미해결 / 확인

1. SFGC 는 수렴 실패로 제외 (user 확인) → 논문에 "통일 프로토콜에서 수렴 실패로
   제외" 명시 (Revision 전체 노트 참조).
2. sweep 완료 후 SGDD/GCDM 결과를 final_test1/2 와 합쳐 Table 1/2 업데이트 (작업 6).
3. (해결됨) jitter 적용 후 SVD fallback 0 회 → OT 항 정상 유지. sweep 후 만약을
   위해 `grep -rc "opt_loss SVD failed"` 로 잔여 fallback 이 0 인지 확인만 권장.
