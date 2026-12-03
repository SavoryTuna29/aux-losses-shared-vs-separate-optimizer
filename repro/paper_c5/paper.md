# Auxiliary losses added to the PPO loss at weights up to 1 cause no detectable change in out-of-distribution reward in a recurrent agent; an earlier collapse came from a separate training protocol (own optimizer + extra auxiliary epochs)

**Authors:** Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle)
**License:** CC BY 4.0 (text, data and code)
**Version:** v1, 2026-12-03

> **Provenance.** AI-generated: written by Claude agents under human direction. Anthropic was not involved in this work and does not endorse it; 'Claude' names the model used. Preregistered (internally hash-logged; see §2 for what can be verified), red-teamed by independent Claude agents (`reviews/`), not peer-reviewed. Every number is rendered by script from the released per-seed evaluation files (`trace.md`).

**Status labels.** *Confirmatory*: a preregistered primary analysis run as written. *Exploratory*: not preregistered, or added after results were seen (this includes every analysis requested by the red team).

## Abstract

Auxiliary self-prediction losses (SPR/JEPA-style latent prediction) are a common way to shape an RL agent's representation.
- **Motivation.** In an earlier run, the agent was a recurrent PPO agent that must handle a hidden-rule system it has never met. There, a JEPA auxiliary trained by its own optimizer with extra update epochs collapsed the policy: out-of-distribution (OOD) reward fell from 0.27 to 0.000 on 10/10 seeds.
- **This study.** We add auxiliaries the standard way, as one loss (PPO + w·aux) in one optimizer, across 14 preregistered arms (140 seeds × 50M environment steps):
  - JEPA at w = 0.01 to 1.0;
  - JEPA plus a VICReg variance/covariance term, JEPA plus a reward head, and a Dreamer-style generative RSSM auxiliary, each at w = 0.1 to 1.0.
- **Main result.** No arm changed OOD reward detectably. Every 95% interval contained 0 and lay within about ±0.025 reward per encounter (bootstrap [-0.022, +0.020]; Welch [-0.024, +0.022]). That reward is dominated by one of the three OOD sets (0.99 of its variance). On that set alone the intervals are about ±13% of baseline. No seed collapsed (140/140).
- **Collapse replicated.** Running the earlier separate-optimizer protocol inside the same code, on the same GPU type, collapsed the same objective at the same weights to the always-wait policy: OOD reward 0.000 at w = 1.0 and 0.000 at w = 0.1, against 0.269 and 0.273 in the shared loss.
- **What "protocol" means.** The protocol is a bundle: its own Adam, 2 extra trunk epochs per rollout after PPO's update (no PPO minibatch follows them), and a separate gradient clip. We did not separate these components. **Strength (C5d).** Raising the shared weight to 10 and 100 did not reproduce the collapse (10/10 and 10/10 seeds above 0.05), so shared weights up to 100 are not sufficient for it; the bundle is sufficient, and which of its components is needed is untested. There is a possible small cost: OOD reward 0.255 and 0.260 against 0.275. It is clear at w = 10 and borderline at w = 100, where it is HURTS under the frozen scorer's bootstrap seed but under only 0.27 of 200 other seeds (Welch p = 0.093).
- **VICReg.** It raised the effective rank of the recurrent state (24.1 → 31.0), with no detectable change in reward.
- **Scope.** One environment family, one agent architecture, 10 seeds per arm.

## 1. Motivation: the r11 #5 collapse (prior result, separate optimizer)

**Task.** The agent meets one hidden "system" per episode. At each encounter (128 per training episode, 100 in evaluation) it chooses to engage the system or wait. The outcome depends on the system's hidden rule family: for example a counter that pays after N engagements, a cyclic payoff, or a gate that composes two families.

**Agent and training.** The observation is a 22-feature vector (`OBS_F` in `gvox/zoo_t.py`; the C5 and C5b preregistrations misstate it as 30). The agent is PPO with a 128-unit GRU, trained on 14 classes: 12 single families including noise, plus 2 gated compositions.

**Evaluation.** Three fresh OOD sets:
- a held-out family (counter, 500 systems);
- a held-out combination (gate(cyclic, cooldown), 500);
- fresh gate(cyclic, regional) composites (256).

**Scores.**
- **Primary:** free-play mean extrinsic reward per encounter, averaged over the three sets, on the last checkpoint of each seed.
- **Probe:** 5-fold cross-validated linear decoding, from the GRU state at step 40, of *which of the three OOD sets* a system comes from. Its majority-class rate is 0.40. It is a coarse set-identity probe, not a probe of the exogenous features studied in 2606.30068. It is collected while the agent runs its own policy, so it partly reflects behaviour.

**The r11 #5 auxiliary** (PIT, a local workstation, RTX 5070 Ti, `train_jepa.py`). The GRU state and the next k actions predicted the EMA-target encoder latent k = 1..3 steps ahead, with a 1 − cosine loss. After each PPO update, a *separate* Adam over encoder, GRU and predictor trained it for 2 extra epochs (lr 3e-4, its own 0.5 gradient clip).

| r11 #5 arm (10 seeds × 50M each) | OOD reward | seeds > 0.05 | set probe | GRU std | GRU eff. rank |
|---|---|---|---|---|---|
| PPO | 0.270 | 10/10 | 0.98 | 0.338 | 24.4 |
| aux path, weight 0 | 0.266 | 10/10 | 0.98 | 0.333 | 24.8 |
| aux w 1.0 + stop-gradient into encoder/GRU | 0.266 | 10/10 | 0.98 | | |
| aux w 1.0 | 0.000 | 0/10 | 0.71 | 0.104 | 19.8 |
| aux w 0.1 | 0.000 | 0/10 | 0.73 | 0.097 | 19.5 |
| aux w 1.0, aux lr × 0.1 | 0.041 | 3/10 | 0.82 | 0.141 | 20.7 |

**What the r11 #5 controls show.**
- **Stop-gradient.** The stop-gradient arm is identical, seed for seed, to the weight-0 arm. That is mechanically expected: neither sends an auxiliary gradient into the trunk, and both use the same random numbers. So it shows that the harm needs the auxiliary gradient into the trunk, but it is not an independent replicate.
- **Weight vs learning rate.** Under the separate Adam, w 0.1 ≈ w 1.0, because Adam normalises gradient scale. A 10× lower aux learning rate gave a partial collapse (3/10 seeds survived). That points to the size and number of aux steps.
- **Open questions:**
  - Does a predictive auxiliary help, or at least not hurt, when it is added to the PPO loss?
  - Does a variance term or reward grounding change that?
  - How does a generative world-model auxiliary compare?

## 2. Design (preregistered: `prereg/`)

**Code.** `train_c5.py` reuses the r11 environment, agent, rollout and evaluation unchanged.
- **Shared path (default):** per PPO minibatch, loss = PPO + w·aux. One Adam (lr 3e-4) over agent and aux parameters, one joint gradient-norm clip at 0.5. The aux reads the same encoder/GRU forward pass as PPO; 16 PPO minibatch steps per rollout.
- **`--sep_opt 1` (C5c):** the r11 #5 bundle, copied from `train_jepa.py`. PPO first updates the agent with its own Adam. Then 2 aux epochs (8 steps) update encoder + GRU + predictor with a second Adam and their own 0.5 clip, after PPO, outside its clipped objective.

**Auxiliaries.**
- **jepa:** the r11 #5 objective.
- **vic:** jepa + relu(0.3 − per-dimension std) of GRU states + 0.04 × the squared off-diagonal covariance.
- **rew:** jepa + a linear reward head on each predicted latent (MSE).
- **rssm:** a plain-PyTorch, Dreamer-style generative auxiliary on the agent's own GRU. It has a 32-d Gaussian prior p(z|y_t, a_t) and a posterior q(z|y_t, a_t, enc(o_{t+1})). Its decoder maps (y_t, z) to o_{t+1} and r_t (MSE). KL balance 0.8/0.2, free bits 1 nat, no imagination.
  - DreamerV3 was not run (preregistered deviation). So rssm tests "generative vs latent-prediction auxiliary", not "Dreamer vs PPO".

**Arms.** Each arm: 10 seeds × 50M steps, last checkpoints, Kaggle Tesla T4 (torch 2.11).
- **C5:** none; jepa w 0.01 / 0.03 / 0.1; vic, rew and rssm at w 0.1.
- **C5b:** all four kinds at w 0.3 and 1.0, preregistered after C5 was scored.
- **C5c:** `--sep_opt` jepa at w 1.0 and 0.1, preregistered after C5b.
- **C5d:** shared jepa at w 10 and 100, preregistered after red team 1.

**Shared baseline.** All four studies reuse C5's `none` arm. The default path is unchanged by the C5c edit: PPO's update-1 losses for `none` (C5 code) and sep_w1 (C5c code) are bit-identical. Seeds are paired across arms (seed0 + s).

**Gates.**
- **Pilot:** 2 seeds × 5M per arm. No NaN; the auxiliary losses fall.
- **Determinism:** `none`, 2 seeds × 3 updates, run twice. Bit-identical.
- **Port check:** `none` must match r11 PPO within 0.03 reward and 0.02 probe.

**Decision rules (per arm vs none).**
- HELPS: reward gain ≥ +0.01 with CI > 0.
- HURTS: ≤ −0.01 with CI < 0.
- Otherwise: NO CLEAR EFFECT.
- Probe gain: ≥ +0.05 with CI > 0.

CIs are 95% percentile bootstraps over seeds (4000 resamples, unpaired, as preregistered).

**What can be verified about the preregistration.**
- Each hash log records a pre-run hash and a post-result hash. `prereg/pre_run/` holds the pre-run texts, recovered by truncating the appended result sections. Each hashes exactly to its log's first entry.
- Only C5 and C5d carry a recorded freeze time. C5 was frozen after its pilot (2 seeds × 5M), at the moment the full runs were pushed (within seconds: full1 1 s before the freeze, full2 2 s after), so the pilot preceded the prereg and no full-run result existed. C5d was frozen at 06:46Z, the same minute its kernel was pushed; the run took about 1.7 hours, so no C5d result existed at freeze. For C5b and C5c the only external record is when each training kernel was pushed (`prereg/kaggle_versions.txt`, UTC). These preregistrations are not embedded in the kernels, so that record dates the runs, not the preregistrations. It lists each kernel's last run only; earlier versions of a kernel would not appear.
- The training code used by each study is the copy embedded in its kernel (`repro/kaggle_c5/<phase>/kernel.py`, hashes in `MANIFEST.json`). Shared modules (`zoo_ref.py`, `gvox/`, `train_m1.py`, `eval_m1.py`) ship only inside those kernels; `repro/extract_kernel_files.py` writes them out.

## 3. Results

**Port check (confirmatory): passed.** `none` scored 0.275, against r11 PPO 0.270 (difference 0.005). Probe 0.98, against 0.98.

### 3.1 Shared loss: no detectable effect (confirmatory, 14 arms)

| arm | w | OOD reward | arm − none [95% CI] | set probe | GRU std | GRU eff. rank | train reward | seeds > 0.05 |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.275 | | 0.98 | 0.338 | 24.1 | 0.124 | 10/10 |
| jepa | 0.01 | 0.269 | -0.006 -0.022…0.010 | 0.97 | 0.337 | 24.1 | 0.120 | 10/10 |
| jepa | 0.03 | 0.272 | -0.003 -0.017…0.010 | 0.98 | 0.335 | 24.2 | 0.123 | 10/10 |
| jepa | 0.1 | 0.273 | -0.002 -0.017…0.011 | 0.98 | 0.336 | 24.5 | 0.122 | 10/10 |
| jepa | 0.3 | 0.271 | -0.004 -0.021…0.012 | 0.98 | 0.334 | 24.7 | 0.123 | 10/10 |
| jepa | 1.0 | 0.269 | -0.006 -0.021…0.009 | 0.98 | 0.328 | 25.9 | 0.123 | 10/10 |
| vic | 0.1 | 0.278 | 0.003 -0.010…0.017 | 0.97 | 0.357 | 24.6 | 0.124 | 10/10 |
| vic | 0.3 | 0.279 | 0.003 -0.009…0.016 | 0.98 | 0.380 | 26.5 | 0.124 | 10/10 |
| vic | 1.0 | 0.282 | 0.007 -0.007…0.020 | 0.98 | 0.368 | 31.0 | 0.126 | 10/10 |
| rew | 0.1 | 0.271 | -0.004 -0.018…0.009 | 0.97 | 0.339 | 24.5 | 0.124 | 10/10 |
| rew | 0.3 | 0.275 | -0.001 -0.016…0.014 | 0.98 | 0.339 | 24.4 | 0.122 | 10/10 |
| rew | 1.0 | 0.270 | -0.005 -0.021…0.010 | 0.98 | 0.326 | 27.0 | 0.127 | 10/10 |
| rssm | 0.1 | 0.272 | -0.003 -0.016…0.011 | 0.98 | 0.339 | 24.7 | 0.121 | 10/10 |
| rssm | 0.3 | 0.275 | 0.000 -0.014…0.013 | 0.98 | 0.337 | 25.4 | 0.125 | 10/10 |
| rssm | 1.0 | 0.269 | -0.006 -0.019…0.007 | 0.98 | 0.331 | 25.3 | 0.124 | 10/10 |

**Decisions.** All 14 arms are NO CLEAR EFFECT: 0 HELPS, 0 HURTS. Training reward is unchanged too.

**Sensitivity of the null (exploratory).** The 14 contrasts share one baseline, so their errors are correlated.
- **Pooled:** the 11 non-vic arms pooled per seed, minus none: -0.004 [-0.017, 0.009].
- **Paired:** seeds are paired across arms. A paired bootstrap narrows every interval to within [-0.019, +0.018], all containing 0.
- **Welch:** Welch t intervals widen the envelope to [-0.024, +0.022], again all containing 0.
- **Direction:** vic is the only kind with a positive point estimate at every weight. Its trend is small and not significant.

**Where the primary can move (exploratory).** The three OOD sets differ sharply in how much they can change.

| OOD set | none: mean | sd over seeds |
|---|---|---|
| held_family (counter) | 0.494 | 0.044 |
| held_combo (gate(cyclic, cooldown)) | -0.013 | 0.0012 |
| regional_comp (gate(cyclic, regional)) | 0.345 | 0.0015 |

- held_family carries 0.99 of the primary's variance across the 150 shared-loss and baseline seeds. held_combo is a floor every agent fails, and regional_comp is nearly constant.
- On held_family alone, the 14 intervals lie in [-0.065, +0.058], up to about 13% of its baseline.
- At w = 1.0, jepa, rew and rssm each sit about 0.02 below none on held_family (jepa -0.021 [-0.065, 0.025]), but none is significant.
- So the null means no effect larger than about 10–13% on the one informative set. Smaller effects cannot be excluded.

**Representation (descriptive).**
- **VICReg.** VICReg optimises per-dimension spread and decorrelation directly, so it widened the GRU state: rank 31.0 vs 24.1 at w = 1.0 (+6.8 [5.6, 8.1]). The higher rank mostly shows its own loss being satisfied. Reward did not change detectably.
- **jepa, rew, rssm at w = 1.0.** These also raised rank slightly (jepa +1.8 [0.7, 3.0], rew +2.9, rssm +1.2), with no significant change in spread.
- **Probe.** It stayed within ±0.004 of baseline in every arm. It is near ceiling by construction, so it cannot detect gains.

### 3.2 The separate-optimizer bundle collapses the policy in the same code (C5c, confirmatory vs none)

| arm (10 seeds) | optimizer | OOD reward | arm − none [95% CI] | seeds > 0.05 | train reward | set probe | GRU std | GRU eff. rank |
|---|---|---|---|---|---|---|---|---|
| jepa, w 1.0 | shared | 0.269 | -0.006 -0.021…0.009 | 10/10 | 0.123 | 0.98 | 0.328 | 25.9 |
| jepa, w 1.0 | separate bundle | 0.000 | -0.275 -0.284…-0.266 | 0/10 | 0.039 | 0.71 | 0.104 | 19.9 |
| jepa, w 0.1 | shared | 0.273 | -0.002 -0.017…0.011 | 10/10 | 0.122 | 0.98 | 0.336 | 24.5 |
| jepa, w 0.1 | separate bundle | 0.000 | -0.275 -0.284…-0.266 | 0/10 | 0.037 | 0.74 | 0.097 | 19.5 |

**It is a policy collapse, not a selective OOD failure.**
- **Training reward** falls from 0.124 to 0.039.
- **OOD reward of 0.000 is the always-wait policy.** It is why the collapsed arms do slightly *better* than none on held_combo, where the baseline's reward is negative (+0.012).
- **The probe and GRU statistics are collected while the agent runs its own policy.** Their drop (0.71, 0.104) can be a consequence of rarely engaging, not its cause.
- **The match with r11 #5 does not identify a mechanism.** The signature matches r11 #5 closely (probe 0.71, GRU std 0.104), but any route to the same degenerate policy would likely give it.
- **Weight irrelevance is weak evidence.** Both separate arms sit at the floor, so "weight is irrelevant" here rests on two floored arms.

**Separate minus shared (exploratory).** At the same weight: -0.269 [-0.280, -0.256] at w = 1.0, and -0.273 [-0.283, -0.261] at w = 0.1.

**What this contrast shows, and what it doesn't.** It compares bundles: a second Adam, 8 extra trunk steps per rollout after PPO and outside its clipped objective, a separate clip, and fewer EMA updates, against the shared loss. The obvious alternative explanation is strength. Under its own Adam, the aux moves the trunk at full step size whatever w is, while under the shared loss its pull scales with w. Aux-to-PPO gradient norms were not logged in `train_c5.py`.

### 3.3 Is it just strength? Shared loss at w = 10 and 100 (C5d, confirmatory vs none)

Two more shared-loss JEPA arms, w = 10 and w = 100, 10 seeds each on Kaggle T4, the same code as C5c on the default shared path, scored by the frozen C5 rules against the C5 `none` arm (`prereg/PREREG_r11_c5d.md`, frozen 2026-12-03T06:46Z before any C5d training).

| arm | OOD reward | − none [95% CI] | seeds > 0.05 | train reward | probe | GRU std | GRU eff. rank |
|---|---|---|---|---|---|---|---|
| none | 0.275 | — | 10/10 | 0.124 | 0.98 | 0.338 | 24.1 |
| jepa, w 10 | 0.255 | -0.020 [-0.035, -0.004] | 10/10 | 0.125 | 0.97 | 0.307 | 28.2 |
| jepa, w 100 | 0.260 | -0.015 [-0.031, -0.0003] | 10/10 | 0.129 | 0.94 | 0.257 | 28.6 |

**Outcome: HURTS for both arms, without collapse.** The prereg named two branches, "HURTS with a policy collapse" and "both NO CLEAR EFFECT". The result is neither: a small, preregistered-rule HURTS with every seed far above the floor. We read it as follows.
- **Shared weights up to 100 are not sufficient for the collapse.** The bundle (own Adam, extra aux epochs after PPO, separate clip) is sufficient; which of its components is needed is untested. "Strength" here is nominal w: aux-to-PPO gradient norms were not logged. The w = 100 arm was not inert: its trunk changed (below), and from `log.json` its weighted aux term (about 100 × 0.013 ≈ 1.3) is comparable to the PPO loss.
- **A possible small cost.** w = 10 costs about −0.02 reward per encounter (7% of baseline), robust to the bootstrap seed (HURTS under 1.00 of 200 seeds; Welch p = 0.033). **w = 100 is on the decision boundary:** HURTS under the frozen scorer's seed, but under only 0.27 of 200 other seeds; Welch p = 0.093; a paired bootstrap excludes 0 (-0.015 [-0.029, -0.004]). Both are contrasts 15 and 16 against a baseline that drew high (all 11 non-vic shared arms sit below it), and the effect is not monotone in w.
- **The cost shows up in held_family** (exploratory), as it must given that set's share of the variance: -0.062 [-0.109, -0.013] at w = 10 and -0.046 [-0.093, -0.0003] at w = 100 (significant at w = 10 only); held_combo and regional_comp move by under 0.003.
- **Representation changes more than behaviour** (exploratory): at w = 100 the probe changes by -0.041 [-0.049, -0.032], GRU std is 0.76× none, and effective rank rises by 4.5. Training reward rises slightly at w = 100 (+0.005 [0.000, +0.009], borderline) while OOD reward falls, which looks like specialisation rather than generic damage.
- **Weight range now tested** for the shared JEPA loss: w = 0.01 to 100.

### 3.4 Preregistered predictions

Each probability is the preregistered prior for the stated outcome. "Met" means the outcome occurred.

| study | prediction | prior | met? |
|---|---|---|---|
| C5 | jepa_w01 HURTS | 0.5 | no |
| C5 | jepa_w001 not HURTS | 0.7 | yes |
| C5 | any jepa arm HELPS | 0.1 | no |
| C5 | vic_w01 > jepa_w01 by ≥ 0.05 | 0.45 | no |
| C5 | rew_w01 > jepa_w01 by ≥ 0.05 | 0.5 | no |
| C5 | rssm_w01 not HURTS | 0.55 | yes |
| C5 | any arm HELPS | 0.15 | no |
| C5 | every HURTS arm has GRU std < 0.8 × none | 0.6 | vacuous (no HURTS arm) |
| C5b | at least one w = 1.0 arm HURTS | 0.55 | no |
| C5b | jepa_w1 HURTS | 0.4 | no |
| C5b | rssm_w1 HURTS | 0.35 | no |
| C5b | vic_w1 HURTS | 0.3 | no |
| C5b | rew_w1 HELPS | 0.15 | no |
| C5b | any C5b arm HELPS | 0.2 | no |
| C5b | any probe gain | 0.1 | no |
| C5b | any HURTS arm has GRU std < 0.8 × none | 0.5 | vacuous |
| C5b | at least one w = 0.3 arm HURTS | 0.2 | no |
| C5c | sep_w1 HURTS | 0.8 | yes |
| C5c | sep_w1 reward < 0.05 | 0.65 | yes |
| C5c | sep_w01 HURTS | 0.75 | yes |
| C5c | sep_w1 and sep_w01 within 0.03 | 0.6 | yes |
| C5c | sep_w1 GRU std < 0.8 × none | 0.7 | yes |
| C5d | jepa_w10 HURTS | 0.3 | yes |
| C5d | jepa_w100 HURTS | 0.55 | yes (borderline: bootstrap-seed dependent) |
| C5d | jepa_w100 OOD reward < 0.05 on ≥ 5/10 seeds | 0.35 | no |

## 4. Discussion

**What the evidence supports.** On this agent and task, standard shared-loss auxiliaries had no detectable effect on OOD reward (|Δ| ≲ 0.025 on the 3-set mean; about 10–13% on the informative set). This held across weights 0.01–1.0 for jepa and 0.1–1.0 for the others, and across four objective types. The earlier collapse is reproduced by the r11 #5 training bundle and is a policy collapse. The bundle is sufficient for the collapse; which of its components is needed (separate moments, extra aux steps after PPO, the separate clip) is not separated. §3.3 shows that nominal shared weight up to 100 is not sufficient: w = 10 costs about 0.02 reward, w = 100 is borderline, and neither collapses the policy.

**Relation to prior work.**
- **2606.30068:** reward-free JEPA objectives drop an unpredictable, reward-relevant feature when the representation is trained by the auxiliary alone and then probed.
  - Our agents are always trained jointly with PPO, which supplies reward-driven gradients to the same encoder and GRU. So rew differs from their reward-grounded variant: here, reward grounding is already present through RL.
  - Our probe decodes OOD-set identity, not an exogenous feature, so it cannot test their claim. We report a difference in setting, not a contradiction.
- **SPR (Schwarzer et al. 2021) and UNREAL (Jaderberg et al. 2017)** add auxiliaries to the RL loss, as our shared path does. **Stooke et al. 2021** and **Kwon et al. (2402.07102)** decouple representation learning from RL. Kwon et al. also vary the representation-to-RL update ratio and find a slow representation update (0.03:1) works best in one task (Delayed Catch). That bears on our bundle: the r11 #5 protocol is not decoupling, since it updates the same modules the policy uses with extra full-rate steps.
- **Voelcker et al. (2406.17718)** find latent self-prediction is a useful auxiliary on many MinAtar games, with environment-dependent effects. Our null is one more environment-specific data point.

**Limitations.**
- **Scope.** One environment family (the zoo), one agent (PPO + GRU-128), one observation size (22 features), one budget (50M steps), and 10 seeds per arm.
- **The primary** is dominated by one OOD set.
- **The probe** is a coarse set-identity probe at ceiling.
- **rssm** is a minimal RSSM-style auxiliary, not DreamerV3 and not model-based imagination.
- **Hardware.** The r11 #5 runs used a different GPU and code path, but C5c removes that confound for the collapse itself. The GPU type of the C5–C5d runs is recorded in the released kernel logs, not in `log.json`.

## 5. Reproducibility

- **Numbers:** run from `repro/`. `python c5_numbers.py` computes every value from the per-seed `eval.json` and `log.json` files in `repro/runs/` (numpy; scipy for one Welch p-value), and `python paper_c5/render.py` fills `paper_src.md` (any unknown label fails) and writes `trace.md`, which lists every value with its label and line.
- **Training** needs a CUDA GPU. The Kaggle kernels in `repro/kaggle_c5/` embed the exact code of each study byte-for-byte (`MANIFEST.json`), and their logs are included.
- **Shared modules** (`zoo_ref.py`, `gvox/`, `train_m1.py`, `eval_m1.py`) are embedded in each kernel's `FILES`. `python extract_kernel_files.py kaggle_c5/c5d/kernel.py out/` (from `repro/`) writes them out, after which `score_c5d.py` and the training code run.

## References

- Jaderberg, M. et al. (2017). Reinforcement learning with unsupervised auxiliary tasks (UNREAL). ICLR. arXiv:1611.05397.
- Kwon, J., Yang, L., Nowak, R., Hanna, J. (2024). An empirical study on the power of future prediction in partially observable environments. arXiv:2402.07102.
- Schwarzer, M. et al. (2021). Data-efficient reinforcement learning with self-predictive representations (SPR). ICLR. arXiv:2007.05929.
- Stooke, A., Lee, K., Abbeel, P., Laskin, M. (2021). Decoupling representation learning from reinforcement learning. ICML. arXiv:2009.08319.
- Voelcker, C. et al. (2024). When does self-prediction help? RLC. arXiv:2406.17718.
- Pendharkar (2026). Predictive objectives discard exogenous control-relevant features. arXiv:2606.30068.
