# PREREG r11 C5: predictive auxiliaries trained in the PPO optimizer, plus a Dreamer-style world-model aux (lead go 2026-12-02). Written before any training

## Background (r11 #5, closed by the r13 panel)
- The JEPA/SPR latent-prediction aux was trained by its OWN Adam over the shared encoder+GRU.
- It drove out-of-distribution (OOD) reward to about 0 on 10/10 seeds (ppo 0.270), with partial shrinkage of the GRU states.
- Stop-gradient removed the harm exactly. The weight made no difference, because Adam is scale-invariant.
- Open question (C5, never run): does a predictive aux help, or at least not hurt, when it is gated the standard way? That means one loss (PPO + w·aux) in one optimizer with a small w, or with a variance term.
- A generative world-model comparator was also never run.

## G25 related-work check (2026-12-02; alphaXiv search; top papers read)
- **2606.30068, "Predictive Objectives Discard Exogenous Control-Relevant Features".**
  - JEPA-style objectives drop features that are control-relevant but unpredictable or exogenous (the probe stays at chance) without collapsing.
  - Reward grounding (a reward head on the JEPA latent) or reconstruction retains them.
  - This is directly relevant: in our zoo, each system's hidden type is exogenous and is revealed only through outcomes.
- **2611.34830.** Shows that JEPA and RSSM world models differ in epistemic uncertainty.
- **2602.19373.** Isotropic Gaussian representations stabilise deep RL.
- **The "Standard Deviation in VICReg" note (2610.32630).** Hinge on std, not variance.
- SPR (Schwarzer et al. 2021) and DreamerV3 (Hafner et al. 2023) are the standard references.
- **Verdict:** the arms are standard. What is new is a controlled test, on a recurrent agent that must infer a hidden system from outcomes, of which aux keeps OOD system inference: latent prediction (JEPA), JEPA + variance/covariance, JEPA + reward grounding, or a generative world model. All arms run under one optimizer, with the prior separate-optimizer failure as context.

## Code
`train_c5.py` (training) and `eval_c5.py` (evaluation + scorer). They reuse `train_m1.rollout`, `eval_m1`, `eval_jepa.ood_sets/probe/states` and the r11 environment and agent unchanged.
- **Loss per PPO minibatch:** PPO loss + w · aux, one Adam (lr 3e-4) over the agent and aux parameters, one gradient-norm clip at 0.5. The aux forward shares the PPO forward (the same encoder/GRU pass).
- **Arms:** 10 seeds (seed0 1), 50M env steps per seed, N 1024, E 128, the r11 #5 hyperparameters; LAST checkpoints only.

| arm | kind | w | aux |
|---|---|---|---|
| none | none | 0 | plain PPO through this code path (baseline; G22) |
| jepa_w001 / jepa_w003 / jepa_w01 | jepa | 0.01 / 0.03 / 0.1 | r11 #5 JEPA/SPR (k = 1..3, EMA target τ 0.99, 1 − cos) |
| vic_w01 | vic | 0.1 | jepa + relu(0.3 − std) hinge on GRU states (0.3 ≈ ppo's measured GRU spread 0.34) + 0.04 × off-diagonal covariance² |
| rew_w01 | rew | 0.1 | jepa + linear reward head on each predicted latent (MSE to r_{t+k−1}) (2606.30068 grounding) |
| rssm_w01 | rssm | 0.1 | Dreamer-style: prior p(z|y_t,a_t), posterior q(z|y_t,a_t,enc(o_{t+1})), 32-d Gaussian; decoder (y_t,z) → o_{t+1} (MSE) and r_t (MSE); KL balance 0.8/0.2, free bits 1 nat |

- **DEVIATION (approved by the lead): no DreamerV3.** It needs a JAX download, and its pixel-sized machinery does not fit a 30-feature observation.
  - rssm_w01 is a plain-PyTorch RSSM-style generative auxiliary on the agent's own GRU, with no imagination training.
  - So it tests "generative world-model aux vs latent-prediction aux". It does not test "Dreamer vs PPO".

## Compute
- Kaggle free GPU, via the lead's fleet/kaggle/kg.py. Not PIT's GPU while the user is gaming; not the laptop, whose GPU belongs to E2v3.
- The device name and torch version are logged in every run's G17 line.

## Gates before scored runs
- **G17 pilot:** 2 seeds × 5M per arm. Pass requires all of:
  - no NaN;
  - the aux loss falls (first-5 vs last-5 update mean);
  - training reward rises in `none`;
  - the 10 × 50M wall-time extrapolation fits the Kaggle session limits.
- **Determinism check:** `none` with 2 seeds × 3 updates, run twice in the same kernel. Report whether train rewards and losses are bit-identical. cuDNN GRU kernels may be nondeterministic, so non-identical results are reported, not fatal. Report the max abs difference.
- **G22 port check:** the `none` arm must match the r11 ppo arm (OOD primary 0.270, union probe 0.98) within 0.03 primary and 0.02 probe. The hardware and torch differ, so this is a statistical match. If it fails, the arm contrasts are still computed within Kaggle, but the comparison to r11 is withdrawn.

## Metrics (eval_c5.py; the scorer exits non-zero unless all 7 arms have eval.json with 10 seeds)
- **PRIMARY:** free-play mean extrinsic reward per encounter on the three fresh OOD sets (as r11 #5), last checkpoints. Arm − none, bootstrap over seeds.
- **SECONDARY:**
  - Union probe (3 classes, chance 0.33), arm − none.
  - GRU and encoder mean per-dim std and effective rank (the collapse signature from r11 #5).
  - Seeds with primary > 0.05.

## Decision rules (per arm vs none)
- **HELPS:** primary gain ≥ +0.01 with CI > 0.
- **HURTS:** ≤ −0.01 with CI < 0.
- **NO CLEAR EFFECT:** anything else.
- **Probe gain:** ≥ +0.05 with CI > 0, flagged separately ("better representation the policy does not use" if there is no reward gain).
- **Reading rule for the shared-optimizer question:** "a small shared-optimizer JEPA weight is harmless" if jepa_w001 is NOT "HURTS" and its GRU std ≥ 0.8 × none.

## Predictions (G24-shaded)
- jepa_w01 HURTS: 0.5.
- jepa_w001 not HURTS: 0.7.
- Any jepa_* arm HELPS: 0.1.
- vic_w01 > jepa_w01 on primary by ≥ 0.05: 0.45.
- rew_w01 > jepa_w01 on primary by ≥ 0.05: 0.5.
- rssm_w01 not HURTS: 0.55.
- Any arm HELPS: 0.15.
- Every HURTS arm shows GRU std < 0.8 × none: 0.6.

## Pilot result (Kaggle kernel r11-c5-pilot v1; Tesla T4, torch 2.11.0+cu130), recorded before the full runs
- **Determinism:** `none`, 2 seeds × 3 updates, run twice. Bit-identical (max abs diff 0.0).
- **G17, 2 seeds × 5M per arm:** all arms PASS.
  - No NaN, rc 0.
  - The aux loss falls in every aux arm: jepa 0.42→0.18, 0.36→0.16, 0.33→0.11; vic 0.54→0.20; rew 0.67→0.31; rssm 1.44→1.25.
  - none train reward −0.025→+0.086.
  - none tune score at 5M: 0.31/0.32, against r11's ppo pilot 0.30–0.32.
- **Extrapolated 10 × 50M per arm:** 0.63 h (none) to 1.05 h (vic).
- **Full runs:** kernel full1 (none, jepa_w001, jepa_w003, jepa_w01), about 3.6 h of training plus eval. Kernel full2 (vic_w01, rew_w01, rssm_w01), about 3 h plus eval.

## Result (2026-12-02; frozen scorer `eval_c5.py score runs/r11/c5/arms`; all 7 arms × 10 seeds present; score.json saved)
- **G22 port check PASSES:** none primary 0.275 (r11 ppo 0.270, |Δ| 0.005 < 0.03); probe 0.977 (r11 0.98, |Δ| 0.003 < 0.02).
- **Every aux arm: NO CLEAR EFFECT.** Primary − none (95% CI): jepa_w001 −0.006 [−0.022, 0.010]; jepa_w003 −0.003 [−0.017, 0.010]; jepa_w01 −0.002 [−0.017, 0.011]; vic_w01 +0.003 [−0.010, 0.017]; rew_w01 −0.004 [−0.018, 0.009]; rssm_w01 −0.003 [−0.016, 0.011]. Every probe difference is within ±0.004. GRU std is 0.335–0.357 vs none 0.338, and rank is 24.1–24.7 vs 24.1. All 70 aux seeds have primary > 0.05.
- **Reading:** the r11 #5 harm (OOD reward about 0 on 10/10 seeds) does NOT occur when the same JEPA aux shares PPO's optimizer, even at w 0.1. That supports the r13 panel's diagnosis: the separate Adam (scale-invariant, effectively full weight) was the cause, not latent prediction itself. No aux (latent, variance, reward-grounded, or generative) improves OOD system inference at these weights. The CIs exclude effects larger than about ±0.02.
- **Predictions:**
  - Wrong: jepa_w01 HURTS (0.5); vic beats jepa_w01 by ≥ 0.05 (0.45); rew beats jepa_w01 by ≥ 0.05 (0.5).
  - Right: jepa_w001 not HURTS (0.7); no jepa arm HELPS (0.9); rssm not HURTS (0.55); no arm HELPS (0.85).
  - Vacuous: the GRU-std rule (no HURTS arm).
