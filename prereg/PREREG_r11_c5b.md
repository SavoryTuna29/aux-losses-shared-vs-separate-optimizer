# PREREG r11 C5b: larger auxiliary weights (addendum to PREREG_r11_c5.md; lead go 2026-12-02). Written after C5 was scored, before any C5b training

## Question
C5 found NO CLEAR EFFECT for every auxiliary at w ≤ 0.1, with CIs within ±0.02. At larger weights, does any aux start to HELP OOD system inference, or does it start to HURT the primary (the regime where the aux competes with PPO for the shared encoder and GRU)?

## Design (unchanged from C5 except the weights)
- **Code:** the same train_c5.py, eval_c5.py and embedded files. The MANIFEST hashes are identical to the C5 kernels (checked by diff). Kernels are built by build_c5_kernel.py phases b1 and b2.
- **Arms:** 8 arms, each 10 seeds × 50M, last checkpoints only.
  - jepa_w03 / jepa_w1
  - vic_w03 / vic_w1
  - rew_w03 / rew_w1
  - rssm_w03 / rssm_w1
- **Kernels:**
  - b1 = jepa and vic arms.
  - b2 = rew and rssm arms.
  - Both are private, GPU, no internet: savorytuna/r11-c5b-{b1,b2}.
- **Baseline:** the C5 `none` arm (runs/r11/c5/arms/none), which is not re-run.
  - Same kernel code, same GPU class (T4).
  - The C5 pilot determinism check was bit-identical.
  - Its G22 port check already passed (0.275 vs 0.270; probe 0.977 vs 0.98).
  - If a C5b kernel reports a GPU other than T4, that is stated in the result.
- **Note:** the single gradient-norm clip (0.5) is shared. At w = 1.0 the aux gradient can take a large share of the clipped update. That is part of what is being tested, not a confound to remove.

## Compute (sized to quota)
- C5 wall times on Kaggle T4: about 43–48 min training plus eval per arm (full1 2.95 h for 4 arms; full2 2.4 h for 3 arms).
- C5b total: about 6.5 h across the two 4-arm kernels (about 3.3 h each, under the 12 h session limit).
- Kaggle's CLI does not report the weekly GPU quota. This week's use is about 6 h (pilot + full1 + full2), so the total comes to about 12.5 h, under the usual 30 h weekly allowance.
- If a kernel errors on quota, the arms it finished are scored, the rest are reported as missing, and no seed count is changed after the fact.

## Scorer
`score_c5b.py`: eval_c5.score unchanged (same decision rules: HELPS ≥ +0.01 with CI > 0; HURTS ≤ −0.01 with CI < 0; probe gain ≥ +0.05 with CI > 0), with FROZEN = none + the 8 arms. It exits non-zero unless all are present with 10 seeds.

## Secondary readouts
- Monotonicity per kind across w = 0.1 (C5), 0.3 and 1.0.
- GRU std and rank (the collapse signature).
- Seeds with primary > 0.05.

## Predictions (G24-shaded; both directions)
- At least one w = 1.0 arm HURTS: 0.55.
- jepa_w1 HURTS: 0.4.
- rssm_w1 HURTS: 0.35. Reconstruction of the 30-d observation is the loss most aligned with the observation itself.
- vic_w1 HURTS: 0.3. The variance hinge guards against shrinkage.
- rew_w1 HELPS: 0.15. Reward grounding is the aux most aligned with the primary.
- Any C5b arm HELPS: 0.2.
- Any arm shows a probe gain (≥ +0.05): 0.1. The C5 probe is already at 0.977, a ceiling.
- Any HURTS arm has GRU std < 0.8 × none: 0.5.
- At least one w = 0.3 arm HURTS: 0.2.

## Result (2026-12-03; score_c5b.py runs/r11/c5/arms_b; all 8 arms × 10 seeds; all 4 kernels report a Tesla T4)
- **All 8 arms: NO CLEAR EFFECT.** Primary − none (95% CI):
  - jepa: w0.3 −0.004 [−0.021, 0.012]; w1 −0.007 [−0.021, 0.009].
  - vic: w0.3 +0.003 [−0.009, 0.016]; w1 +0.007 [−0.007, 0.020].
  - rew: w0.3 −0.001 [−0.016, 0.014]; w1 −0.005 [−0.021, 0.010].
  - rssm: w0.3 −0.000 [−0.014, 0.013]; w1 −0.006 [−0.019, 0.007].
- **Probe:** every difference is ≤ +0.004. The largest is rssm_w1 +0.004 [−0.000, 0.008], below the +0.05 bar.
- **Collapse check:** all 80 seeds have primary > 0.05.
- **Representation changes without a behaviour change:** vic raises GRU spread and rank (vic_w1 std 0.369, rank 31.0 vs none 0.338, 24.1). jepa and rew at w1 shrink GRU std slightly (0.33), with no effect on the primary.
- **Combined with C5:** across w = 0.01–1.0 and four aux types (14 arms), no predictive or generative auxiliary helps or hurts OOD system inference on this task under a shared optimizer. The CIs exclude effects beyond about ±0.02.
- **Predictions:**
  - Wrong: at least one w1 arm HURTS (0.55); jepa_w1 HURTS (0.4); rssm_w1 HURTS (0.35).
  - Right: vic_w1 not HURTS (0.7); rew_w1 not HELPS (0.85); no arm HELPS (0.8); no probe gain (0.9); no w0.3 arm HURTS (0.8).
  - Vacuous: the GRU rule (no HURTS arm).
