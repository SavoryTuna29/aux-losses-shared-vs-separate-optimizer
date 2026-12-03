# PREREG r11 #5 — predictive-latent (JEPA/SPR-style) auxiliary loss on the zoo agent vs plain PPO (user's predictive-perception idea)

Written before any training. Code: `train_jepa.py`, `eval_jepa.py`.

## Question
Does training the agent's memory to PREDICT its next observations in latent space (not to reconstruct them) improve inference about
systems it has never met (out-of-distribution families and combinations)?

## Arms (identical code; `--aux 0` is plain PPO; same seeds 1–10, same 50M env-steps per seed, same M1 protocol and hyperparameters)
- ppo: the M1 GRU arm (PPO + GRU, H = 128).
- aux1: + latent prediction: from the GRU state y_t and actions a_t..a_{t+k−1}, an MLP per horizon predicts the target-encoder latent of o_{t+k},
  k = 1..3; target encoder = EMA (τ 0.99) of the online encoder; loss 1 − cosine with stop-gradient (SPR, Schwarzer et al. 2021; JEPA, LeCun 2022;
  BYOL-style target). 2 aux epochs per rollout after the PPO epochs, weight 1.0, shared encoder+GRU.
Standard world-model comparator: DreamerV3 (Hafner et al. 2023) is NOT run tonight. It needs new packages (JAX stack), which is a download that waits
for the user's OK, and its reconstruction/RSSM machinery is sized for pixels. It is cited as the standard generative-world-model alternative; SPR
is the standard latent-prediction RL baseline and is what aux1 implements.

## Evaluation (LAST checkpoints only, no selection; fresh OOD instances never used for training or checkpoint selection)
zoo generate(seed 7771): held_family (500) and held_combo (500) splits; 256 fresh gate(cyclic, regional) composites (rng 7772).
PRIMARY: free-play mean extrinsic reward per encounter (stochastic, E = 100, 4 reps), mean of the three sets; aux1 − ppo over seeds (Welch, bootstrap CI).
SECONDARY (system inference): 5-fold CV linear probe decoding the family/combination from the GRU state at step 40, on held_family and on held_combo
(chance = majority share, reported); per-set rewards; training reward curves; aux loss curves.

## Decision rule
- aux1 − ppo PRIMARY ≥ +0.01 reward/encounter with CI > 0 → "predictive latent training improves OOD system handling".
- probe gain ≥ +0.05 with CI > 0 but no reward gain → "better system representation that the policy does not use" (report as such).
- Neither → null for this form and budget; report CIs.

## Predictions
- PRIMARY gain with CI > 0: 0.30 (SPR's gains are mostly sample efficiency in pixel domains; here the state is tiny and the budget is long).
- Probe gain ≥ +0.05: 0.45.
- aux1 training reward not worse than ppo (within 0.005): 0.75.

## G17 pilot
2 seeds × 5M steps per arm. Gates: the aux loss falls; training reward rises in both arms; no NaN; the wall-time extrapolation for 10 seeds × 50M is ≤ 2 h per arm;
RAM ≥ 6 GB free throughout (PIT is shared with Ollama).

## Amendment 1 (2026-11-28, after the full run, before any repaired probe is computed): probe repair (G22 miss)
The pre-registered SECONDARY probe ("decode family/combination on held_family and on held_combo") is undefined: each OOD set holds ONE class
(held_family = counter x500, held_combo = gate(cyclic,cooldown) x500, regional_comp = gate(cyclic,regional) x256), so probe() returned NaN for
every checkpoint. Repair: the same 5-fold CV linear probe on the UNION of the three OOD sets (3 classes, 1256 systems; balanced accuracy too,
chance 1/3), GRU state at step 40, last checkpoints of every seed of both arms. Same decision rule: aux1 − ppo probe gain >= +0.05 with CI > 0.
The PRIMARY (free-play reward) is unaffected and already computed.

## Amendment 2 (lead; before any control run): controls for "aux1 earns ~0 on every seed"
Code facts found while implementing (stated before running): (i) the aux loss is optimised by its OWN Adam over the shared encoder+GRU (+ aux heads),
8 extra full-lr steps per update vs 16 PPO steps -> Adam is loss-scale invariant, so --aux 0.1 changes the updates only through clipping/eps; the
effective knob for a separate optimizer is its lr. (ii) the aux clip set also contains stale PPO gradients of the policy head (kept unchanged for
G23); the logged aux_gradnorm is now the aux-optimizer params' norm only (pre-clip). (iii) the aux code path consumes RNG (head init, permutations),
so --aux 0 through it is not bit-identical to ppo: the G22 check is a statistical match.
Arms (same 10 seeds x 50M, same OOD sets, same eval_jepa PRIMARY + union probe; reservation lock 3 GB each, up to two in parallel):
- C1 aux0path : --aux 0 --aux_path 1   G22 code-path check: must match ppo (|diff| in PRIMARY < 0.02 and union probe within 0.02)
- C2 aux01    : --aux 0.1              as asked; predicted ≈ aux1 because of (i)
- C3 aux1sg   : --aux 1.0 --aux_sg 1   no aux gradient into encoder/GRU; predicted ≈ ppo
- C4 aux1lr01 : --aux 1.0 --aux_lr_mult 0.1   the effective "10x weaker" aux under a separate Adam (added arm, reason (i))
Logged per update: aux loss (raw), aux grad norm, PPO policy and value loss -> scale report at weight 1.0 (from the C4/C2 logs and the full aux1 run).
Predictions (G24): C1 matches ppo 0.85; C2 OOD reward < 0.05: 0.7; C3 within 0.03 of ppo: 0.75; C4 > aux1 by >= 0.1: 0.6; any arm > ppo by >= 0.02 with CI > 0: 0.1.
Wording until then (lead): "at weight 1.0, the auxiliary loss destroyed task learning; whether any weight helps is untested".
