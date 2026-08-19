# Session 24 — Baseline Comparison (2026-04-15)

> Session 22(raw_subgraph 발견) → Session 23(P5 fix: init 무관 확인) → **Session 24(baseline 비교)**

---

## 1. 목적

22~23번에서 확인된 우리 방법(raw_subgraph + L_dm feature tuning, spec_het 포함)이 기존 graph condensation method 대비 어떤 위치인지 확인.

---

## 2. 비교 방법론 6종

| Method | Node | Adj | Feature | Loss | 구현 |
|--------|------|-----|---------|------|------|
| **Random** | random selection | 원본 subgraph | 원본 (no training) | 없음 | run_strategy (cond_epochs=0, bypass=1) |
| **Herding** | class-conditional herding | 원본 subgraph | 원본 (no training) | 없음 | run_strategy (cond_epochs=0, bypass=1) |
| **GCond** | N/A (synthetic) | PGE (learnable) | learnable (from scratch) | Gradient matching | run_baseline.py |
| **SimGC** | N/A (synthetic) | PGE (learnable) | learnable (from scratch) | Distribution matching | run_baseline.py |
| **Ours-raw** | spectral_importance | 원본 subgraph | L_dm tuned | L_dm only | run_strategy (bypass=1) |
| **Ours-spec** | spectral_importance | spectral recon | L_dm + L_spec + L_het | full pipeline | run_strategy (bypass=0) |

---

## 3. 실험 조건

- Datasets: squirrel, actor, amazon-ratings
- Compression: 0.01, 0.05, 0.10
- Seeds: 42, 100, 200, 300, 400
- Student: GPRGNN, lr=0.01, wd=0.0005, 3000 epochs
- Condensation: 1000 epochs (GCond, SimGC, Ours), 0 epochs (Random, Herding)
- Total: 6 × 3 × 3 × 5 = **270 experiments**

---

## 4. 실행

```bash
cd /workspaces/SPEC_GC_KJH97/SPECGC
pyenv activate myenv
bash scripts/compare_advanced_strategies24.sh
```

---

## 5. 결과

_TODO: 실험 완료 후 작성_

---

## 6. 파일 포인터

- Script: `scripts/compare_advanced_strategies24.sh`
- Baseline runner: `run_baseline.py` (GCond, SimGC)
- Results: `logs/student_test_log/ablation24_*/results.csv`
