# PREREG r11 C5c: separate-optimizer replication inside the C5 code path (for paper 8). Written before any C5c training

## Why
Paper 8 claims that the r11 #5 collapse came from training the JEPA aux with its own optimizer. C5/C5b show no harm under a shared optimizer, but on a different code path (train_c5.py vs train_jepa.py) and different hardware (Kaggle T4 vs PIT's RTX 5070 Ti). C5c runs the r11 #5 protocol inside train_c5.py on Kaggle, so the separate-vs-shared contrast sits within one code path and one GPU class. The C5 `none` arm is the baseline.

## Arms (train_c5.py --sep_opt 1; kind jepa; 10 seeds × 50M; last checkpoints; kernel savorytuna/r11-c5c)
- **sep_w1:** w 1.0, the r11 #5 main arm.
- **sep_w01:** w 0.1, r11 control C2.
- **Protocol** (copied from train_jepa.py):
  - The PPO update uses its own Adam over agent parameters only.
  - Then 2 aux epochs follow, with a separate Adam (lr 3e-4) over encoder + GRU + predictor, loss w·JEPA, clip 0.5, and an EMA target update.
- Everything else is identical to C5. The default path (sep_opt 0) is unchanged.

## Scorer
`score_c5c.py` = eval_c5.score unchanged, FROZEN = none + both arms. Same decision rules: HURTS ≤ −0.01 with CI < 0.

## Decision for the paper
- **"Separate-optimizer artefact" is supported within one code path** if sep_w1 HURTS and its primary is far below every shared-optimizer JEPA arm.
- **Otherwise:**
  - The paper may NOT claim that the separate optimizer is the cause.
  - It reports that the r11 #5 harm did not reproduce on the C5 code path and hardware, and that its cause is unresolved.

## Predictions (G24-shaded)
- sep_w1 HURTS: 0.8.
- sep_w1 primary < 0.05 (near-total collapse, as in r11): 0.65.
- sep_w01 HURTS: 0.75. Weight is irrelevant under a separate Adam.
- |sep_w1 − sep_w01| < 0.03: 0.6.
- sep_w1 GRU std < 0.8 × none: 0.7.

## Result (2026-12-03; score_c5c.py runs/r11/c5/arms_c; both arms 10 seeds; Tesla T4)
- **sep_w1:** primary −0.000 (0/10 seeds > 0.05); − none −0.275 [−0.284, −0.266]. HURTS. Probe 0.710 (−0.267); GRU std 0.104, rank 19.9.
- **sep_w01:** primary −0.000 (0/10); − none −0.275 [−0.284, −0.266]. HURTS. Probe 0.738; GRU std 0.097, rank 19.5.
- **This reproduces r11 #5 almost exactly:** r11 aux1 probe 0.711, GRU std 0.104, rank 19.8; aux01 probe 0.735.
- **Decision:** "separate-optimizer artefact" is SUPPORTED within one code path and one GPU class. The same JEPA objective at the same weights:
  - collapses OOD reward when trained by its own optimizer with 2 extra epochs;
  - has no effect when added to the PPO loss (jepa_w1, jepa_w01: NO CLEAR EFFECT).
- **Predictions:** all 5 right.
