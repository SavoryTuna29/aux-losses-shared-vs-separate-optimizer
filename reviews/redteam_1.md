# Red team: paper 8, draft 1 (C5 / C5b / C5c)

**Verdict: SOUND WITH FIXES.** Every printed number reproduces, and the shared-optimizer null survives a paired re-analysis. Three things are oversold: the causal headline ("the optimizer protocol decides"), the meaning of the primary and the probe, and how far the preregistration can be verified. All three can be fixed with wording and analysis. Only one optional claim needs new runs.

**Numbers checked.** `c5_numbers.py` regenerates `paper_numbers.json` byte-identically, and an independent recomputation from `eval.json` (own bootstrap, different seed) matches every cell: the 14 diffs and CIs, the [−0.022, +0.020] envelope (−0.0218 jepa_w001, +0.0200 vic_w1), 140/140 seeds, probe ±0.004, port check 0.005 / −0.003, and sep − shared. `arms_b/none` and `arms_c/none` are byte-identical copies of `arms/none`.

## Ranked issues

### 1. BLOCKER (wording): "the optimizer protocol decides between total collapse and no effect" is a bundle contrast, and it is confounded with how strong the auxiliary is
`--sep_opt` (`train_c5.py:128-137, 167-170, 183-184`) differs from the shared path in at least seven ways:
1. A second Adam over the encoder and GRU, with its own moments, so the aux step is about lr whatever w is.
2. 8 extra trunk steps per rollout on top of PPO's 16 (+50%).
3. Sequential order: aux steps after PPO move the policy **outside PPO's clip/trust region**.
4. A separate 0.5 clip on the aux gradient, instead of one joint clip.
5. 8 EMA updates per rollout instead of 16.
6. `jepa` only (`assert`, line 168).
7. A different RNG stream (trivial).

In the shared path, w only scales the aux's pull on the trunk; the aux-only heads get w-independent Adam steps anyway. As far as the code shows, `sep_opt` mirrors `train_jepa.py:78-99` (same clip set, eps, epochs and EMA). `train_m1.update` is not shipped, so it cannot be diffed.

The main confound is aux strength. Under its own Adam the aux acts at roughly full strength (the paper says so itself: "Adam normalises the gradient scale"). Under the shared loss, its pull on the trunk at w ≤ 1 was never measured: aux-to-PPO gradient norms are not logged in `train_c5.py`, though `train_jepa.py:97` logged them. "Shared at w = 1 is inert, separate collapses" fits "the aux was simply much weaker in the shared arms" just as well. The paper's own r11 arm with aux lr × 0.1 (partial collapse, 0.041, 3/10 seeds) points to step size and step count, not to whether the optimizer is separate. Kwon et al.'s finding that the representation:RL update ratio matters points the same way.

**Fixes (wording, now):**
- Title, abstract, §3.2 and §4: replace "optimizer protocol decides" or "attributes ... to the optimizer protocol" with "the r11 #5 training protocol (own Adam + 2 extra unclipped-by-PPO trunk epochs), as a bundle, produces the collapse; under a shared loss at w ≤ 1 the same objective does not".
- Move the "names a bundle" sentence from §4 into the abstract and §3.2.
- §4 says "shared clip set", which is wrong. The aux clip is **separate**.
- Add "larger shared weights (w ≫ 1) not run, so the strength confound is open" to the causal paragraph, not only to the Limitations.

**Fix (cheap analysis):** if gradient norms can be recovered, report them. Otherwise state that they were not logged.

**Fix (new runs, optional):** to keep a causal claim, run shared Adam + 2 extra aux epochs, separate Adam with no extra epochs (interleaved), and shared w = 10 / 100.

### 2. MAJOR: the primary is essentially one OOD set; two of the three are inert
Per-set results computed from eval.json (the `none` baseline and all 140 shared-arm seeds):

| set | none mean | sd over seeds |
|---|---|---|
| held_family | 0.494 | 0.047 |
| held_combo | −0.0135 | 0.0013 |
| regional_comp | 0.345 | 0.0016 |

- **99.1%** of the primary's variance across the 150 seeds of `none` plus the 14 shared arms comes from held_family. held_combo is a floor that every agent fails. regional_comp is constant to 3 decimals.
- So "CIs exclude ±0.02 ≈ 7% of baseline" really means about ±0.04–0.06 on held_family, roughly **10–12%** of the only informative set.
- held_family diffs: jepa_w1 −0.021 [−0.066, 0.023]; rew_w1 −0.019; rssm_w1 −0.020. Pooling those three w = 1 arms gives −0.020 [−0.052, +0.013]. vic_w1 +0.019 [−0.023, +0.059]. None is significant, but each is about 4% of baseline, with the sign set by kind.
- held_combo shows *nominally significant* gains for jepa_w1, rew_w1 and vic_w1 (+0.0013 to +0.0014, CI > 0, uncorrected). These are trivial in size.
- The collapsed sep arms *improve* held_combo, +0.013 (CI > 0), because always waiting (reward 0) beats the baseline's negative reward.
- The mean hides no hurt effect, but it hides how little of the primary can move at all.

**Fix (cheap):** add a per-set table. Say plainly that two sets have no headroom, and restate the detectable effect size on held_family.

### 3. MAJOR: the "probe of the hidden system class" is a probe of which OOD set an instance came from
`eval_jepa.label` (`eval_jepa.py:25-26`) gives 3 classes: counter, gate(cyclic, cooldown) and gate(cyclic, regional). Those are exactly the three OOD sets, so the probe is a coarse set-identity decoder. It sits at ceiling by construction, and it is not the exogenous feature that 2606.30068 studies. "Chance 0.33" also assumes balanced sets. regional_comp has 256 instances and the other two set sizes are not shipped, so the majority-class rate may be higher.

**Fix (cheap):** rename it "OOD-set identity probe" and report the majority-class baseline. Drop "OOD system inference" from the title, or define it as "free-play reward, dominated by the held-out counter family".

### 4. MAJOR: the "collapse" is a general RL failure, not an OOD-inference failure, and the representation signature may follow from behaviour
- **Training reward collapses too.** In `log.json`, final training reward is 0.124 for `none`, 0.123 for jepa_w1, 0.039 for sep_w1 and 0.037 for sep_w01. Value loss falls to about 0.1, against 2.0 for `none`.
- **OOD reward of exactly 0.000 is the always-wait policy.** held_combo moves to about 0.
- **The probe and GRU statistics are collected while the agent runs its own policy** (`eval_c5.py:17-24`, `eval_jepa.states`). A policy that rarely engages sees few outcomes, so a lower probe (0.71) and a narrower GRU (0.104) can be *consequences* of the behavioural collapse, not its cause.
- **The signature matches r11 "almost exactly"** (0.71/0.71, 0.104/0.104). Any route to the same degenerate policy would be expected to give that, so it is weak evidence of a shared mechanism.
- **"Weight is irrelevant" is inferred from two arms that both sit at a floor of 0.**

**Fix (cheap):** report training reward. Call it a policy collapse. Drop or caveat the causal reading of the GRU std, and the "weight irrelevant" reading.

### 5. MAJOR: the preregistration can only be verified for C5
- `prereg_r11_c5b.sha` and `prereg_r11_c5c.sha` carry **no timestamps**. Only C5 has one (2026-12-02T16:20, "after the pilot").
- Each log records a pre-run hash (11084…, d05bb…, 83ed…) and a post-result hash. Only the post-result texts are shipped: the current files hash to ac03…, 9ebb… and 2853…, the last line of each log. Nothing a reader can check shows that C5b or C5c predictions were fixed before the runs.
- The C5 header says "Written before any training", but the freeze came after the pilot.
- Shipped `train_c5.py` is 8c01… (the C5c version). C5 trained with 28f2…, which is not shipped, and C5b logged no `train_c5.py` hash.
- `kaggle_c5/` and `MANIFEST.json`, cited in §5, are not in the release.
- The predictions in §3.3 do match the prereg text.

**Fix (cheap):** ship the pre-run prereg texts (they should hash to the first line of each log), the C5/C5b `train_c5.py`, and the kernels, plus Kaggle kernel-version timestamps. Until then, write "preregistered (hash-logged; C5b/C5c timestamps not recorded)".

### 6. MAJOR: the abstract and the VICReg sentence state a null as a fact
- "No arm changed OOD reward" should read "no arm changed it detectably (|Δ| ≲ 0.02 on the 3-set mean)".
- "VICReg ... with no behavioural effect" ignores that vic is the only kind that is positive at every weight (+0.003, +0.003, +0.007), with a monotone trend.
- Effective rank is computed sensibly (`eval_c5.py:27-29`: entropy of normalised singular values, Roy & Vetterli, centred final GRU state). But vic *directly optimises* per-dimension std and decorrelation, so a higher rank mostly shows its own loss being satisfied.
- §3.1 says jepa and rew at w = 1 "narrowed" the GRU. The std drops are not significant (jepa −0.010 [−0.031, 0.008]), but **rank rose significantly** (jepa_w1 +1.8 [0.6, 3.0], rew_w1 +2.9 [1.9, 3.9], rssm_w1 +1.2 [0.07, 2.3]). The text reports only the narrowing.

**Fix (cheap):** soften the wording and report the rank increases.

### 7. MINOR: statistics
- The 14 contrasts share one baseline, so their errors are correlated. 11/11 non-vic arms are negative, partly because `none` drew high (0.275, against r11 PPO 0.270 and r11 aux0path 0.266, which differ only by RNG). Pooled non-vic arms minus `none` = −0.0038 [−0.013, +0.006]. Report it.
- Seeds are **paired** across arms (same `seed0 + s`; the update-1 logs are bit-identical across arms). A paired bootstrap tightens the CIs (seed correlation r ≈ 0.45). For example, rssm_w1 is −0.0059 [−0.0148, +0.0022], and every CI still contains 0, so the null *strengthens*. Add it as an exploratory sensitivity analysis.
- A percentile bootstrap undercovers at n = 10. Welch t intervals widen the envelope to ±0.024. Say "about ±0.025".
- The separate-minus-shared contrast is labelled confirmatory, but the C5c scorer only contrasts against `none`. Label it exploratory.

### 8. MINOR: baseline reuse is valid, but say why
- The update-1 PPO losses of `none` (C5 code) and sep_w1 (C5c code) are bit-identical to every printed digit (−0.011088069…, 9.0414848…). That is strong evidence the default path is unchanged and deterministic. Cite it.
- The GPU type is **not** in any `log.json`. The G17 device line went to stdout only, so "same GPU type" rests on unshipped kernel output. Ship it or soften the claim.

### 9. MINOR: the r11 stop-gradient control is identical to the w = 0 arm
`eval_controls.json`: aux1sg equals aux0path seed for seed, and the probe matches too. That is mechanically expected: no trunk gradient either way, and the same RNG use. "Stop-gradient removed the harm exactly" is therefore a tautology about one policy, not an independent replicate. Say so. Separately, the paper says 22 observation features while the C5 and C5b preregs say 30. Reconcile them (`OBS_F` is not shipped).

### 10. MINOR: related work
- The 2606.30068 contrast (aux-only and frozen, versus joint) is fair as a difference in setting. But calling `rew` "their" grounding is misleading, since joint PPO training already supplies the reward gradient. "Consistent with RL grounding" also leans on the set-identity probe (issue 3).
- The Kwon bullet omits the update-ratio finding, which bears on issue 1.
- Cite SPR, Stooke et al. and UNREAL; G25 names them.
- "100× weight range": only jepa spans 100×.

## Claims that survive
- Every number printed in the paper reproduces from the shipped eval.json files (byte-identical regeneration and an independent recomputation).
- Port check passes: 0.275 vs 0.270, probe 0.977 vs 0.98.
- Under one shared Adam at w = 0.01–1 (jepa) or 0.1–1 (vic, rew, rssm), no auxiliary changes the 3-set OOD reward by more than about ±0.02–0.025. That holds unpaired, paired and pooled. No seed collapsed (140/140 > 0.05).
- Inside `train_c5.py`, the r11 #5 separate-optimizer *bundle* collapses the same JEPA objective to the always-wait policy at w = 1 and w = 0.1, on 10/10 seeds each, reproducing r11's numbers. The shared-loss version at the same weights does not collapse.
- VICReg significantly raises GRU std and rank with no detectable reward change.
- The preregistered predictions are reported faithfully against the shipped prereg text, including the misses.
