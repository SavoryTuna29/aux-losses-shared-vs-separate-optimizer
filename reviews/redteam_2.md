# Red team 2: paper 8, final draft (C5 / C5b / C5c / C5d)

**Verdict: READY WITH FIXES.** Every number reproduces. Both regeneration steps are byte-identical (`c5_numbers.py` → `paper_numbers.json`, then `render.py` → `paper.md` and `trace.md`). Red team 1's fixes are almost all in the text. Two problems remain:
- The new C5d "small cost at w ≥ 10" is weaker than the abstract says. The w = 100 HURTS depends on the bootstrap's random seed.
- Several file paths in §2, §3.3 and §5 are broken.

Everything can be fixed in wording. No new runs are needed.

## What I ran (all under 30 s, analysis only)
- **Regeneration.** Backed up the outputs, re-ran `c5_numbers.py` and `render.py`, then ran `cmp`. `paper_numbers.json`, `paper.md` and `trace.md` are all identical.
- **Independent recomputation.** My own vectorised bootstrap (rng 12345, 20,000 resamples), a proper Welch–Satterthwaite interval, a paired bootstrap, and scipy tests. Covers all 18 arms, every per-set value, rank, std and training reward. Every printed cell matches to the printed precision. Examples:
  - jepa_w10: −0.0200 [−0.0357, −0.0041]
  - held_family share of variance: 0.991
  - vic_w1 rank: 30.96
  - w = 100 GRU std ratio: 0.760
  - w = 100 probe: −0.041 [−0.050, −0.032]
- **Shared baseline.** `arms_{b,c,d}/none/{eval,log}.json` are byte-identical to `arms/none` (sha256 4b9162… and 7c838b…).
- **Kernels.** Decoded all 7 kernels' embedded `FILES`. Every file matches its `MANIFEST.json`. In c5c and c5d, `train_c5.py` is byte-identical to the shipped `train_c5.py` (8c01…). The C5 version (28f2…, from full1) differs from it only by the `--sep_opt` branch, so the default path is unchanged.
- **C5d run.** `ARMS_RUN = ["jepa_w10", "jepa_w100"]` with no `--sep_opt`. The Kaggle log shows a Tesla T4, rc 0, and 6174 s (1.71 h).
- **Preregistrations.** The `pre_run/` texts hash to the first entry of each log (83ed…, 1108…, d05b…, 8cea…). The predictions in §3.4 match the pre-run texts word for word.
- **Paper facts.** OBS_F = 9 + 2 + 6 + 3 + 1 + 1 = 22 (embedded `gvox/zoo_t.py`). The OOD sets are 500 / 500 / 256 (`zoo_ref.generate(7771)`), so the majority-class rate 0.398 is right.

## Ranked issues

### 1. MAJOR: the w = 100 "HURTS" is a bootstrap-RNG coin flip, and the abstract builds on it
The frozen scorer (seed 1) gives an upper bound of −0.0003. I re-ran the identical rule, 4000 resamples each:
- with seeds 0–199, the upper bound is < 0 only **28%** of the time (range −0.0005 to +0.0010, median +0.0002);
- with `eval_c5.diff_ci`'s own `g.choice` method and seeds 1–40, only 37.5% of the time.

Other tests of w = 100 agree:
- Welch with proper df: [−0.034, +0.003], p = 0.093;
- Mann–Whitney U: p = 0.12;
- held_family: [−0.096, +0.0017] (the paper prints the upper bound as "0.000").

w = 10 is robust: 200/200 seeds give HURTS, Welch p = 0.033. The paired bootstrap does exclude 0 for both arms (w = 100: [−0.029, −0.003]).

Calling it HURTS is procedurally correct, since the frozen scorer says so. But the abstract's "both preregistered HURTS" and "a small cost appears at w ≥ 10" (`paper.md:20`) rest on one significant arm and one arm on the boundary. Both are compared against a baseline that drew high (all 11 non-vic shared arms sit below it). And they are contrasts 15 and 16 against that same baseline.

**Fix.** Keep HURTS as the frozen-rule decision, and add one sentence to §3.3 and to the abstract: "w = 100 is on the decision boundary (HURTS under the frozen scorer's RNG; NO CLEAR EFFECT under ~70% of other bootstrap seeds; Welch p = 0.09; paired bootstrap excludes 0)." In the abstract, change "a small cost appears at w ≥ 10" to "a possible small cost at w ≥ 10 (clear at w = 10, borderline at 100)". Mark the §3.4 row "jepa_w100 HURTS: yes" as "yes (borderline)".

### 2. MAJOR: broken file references in the paper itself
- `paper.md:169`: `skills/PREREG_r11_c5d.md`. The file is `prereg/PREREG_r11_c5d.md`.
- `paper.md:95` and §5 (`paper.md` final lines): `repro/c5_numbers.py`, `repro/paper_c5/render.py` and `repro/kaggle_c5/`. There is no `repro/` folder. These files are at the release root.
- Provenance (`paper.md:7`): `reviews/` and `trace.md` are actually at `paper_c5/reviews/` and `paper_c5/trace.md`.
- `paper.md:28` cites `gvox/zoo_t.py`, and `score_c5d.py` and `train_c5.py` import `zoo_ref`, `gvox`, `train_m1` and `eval_m1`. None of these ship standalone. They exist only base64-encoded inside the kernels, so `python score_c5d.py runs/r11/c5/arms_d` fails with `ModuleNotFoundError: zoo_ref`.

**Fix.** Use the real paths, or package the release under `repro/` consistently. Add a 5-line `extract_kernel_files.py`, or a sentence in §5 saying the dependencies are inside `kernel.py` `FILES`.

### 3. MAJOR: the title still states the null as fact and frames the cause as "separate-optimizer"
Red team 1 #6 asked for "detectably". The abstract now has it; the title still says "**do not change** out-of-distribution reward". Red team 1 #1 asked for "training protocol (bundle)". The title says "came from a **separate-optimizer** training protocol". That puts the unseparated optimizer component back in the headline. "Self-prediction auxiliaries" also covers rssm, which the paper itself calls *generative*, not latent self-prediction.

The "at weights up to 1" qualifier is correct, since w = 10 is HURTS, and it is necessary. It is not sufficient.

**Fix.** Suggested title: "Auxiliary losses added to the PPO loss at weights up to 1 cause no detectable change in out-of-distribution reward in a recurrent agent; an earlier collapse came from a separate training protocol (own optimizer + extra aux epochs)."

### 4. MINOR–MAJOR: "the collapse needs the bundle, not strength alone up to 100×" (`paper.md:20`) overreaches
- C5d shows that shared weight ≤ 100 is not *sufficient* for collapse. It does not show that the full bundle is *necessary*.
- "Strength" is measured as nominal w, because aux/PPO gradient norms were again not logged.

Two things support the reading:
- At w = 100 the trunk visibly changed: GRU std 0.76× none, probe −0.041, rank +4.5. So the arm was not inert.
- Under one Adam with a joint clip, a w = 100 aux likely dominates the trunk update (aux term ≈ 100 × 0.013 ≈ 1.3, against PPO ≈ 1, from `log.json`).

Note too that in the shared path PPO's ratio clip does not constrain the aux gradient either. "Outside PPO's trust region" differs only in that no PPO minibatch follows the aux steps.

**Fix.** Write: "the bundle is sufficient; shared weights up to 100 are not; which bundle component is needed is untested". In §4, drop "sheer strength" from the unseparated list, or reconcile it with "§3.3 bounds the strength explanation" (`paper.md:218`), since those two statements currently contradict each other.

### 5. MINOR: "the cost sits in held_family" is nearly tautological
held_family carries 0.99 of the primary's variance, and the other two sets cannot move. So any primary shift *must* show up there. And at w = 100 the held_family interval includes 0 (+0.0017 at 4 dp). **Fix:** "as expected given its variance share; significant at w = 10 only".

### 6. MINOR: training reward framing is asymmetric
§3.3 says "Training reward is unchanged". At w = 100 it rose: +0.0047, bootstrap [+0.0002, +0.0091], Welch p = 0.068. Yet that interval is no more borderline than the OOD drop the paper calls HURTS. A higher training reward with a lower OOD reward is itself informative: it looks like specialisation, not generic damage. **Fix:** report it ("+0.005, borderline") instead of "unchanged".

### 7. MINOR: preregistration timing wording
- C5's freeze is 2026-12-02T16:20:26−06:00, which is 22:20:26Z. full1's kernel `lastRunTime` is 22:20:25Z, **1 s before** the freeze, and full2's is 22:20:28Z. "Before the full runs" (`paper.md:94`) should read "at the moment the full runs were pushed (within seconds)". No result could exist then, so this is wording only.
- The C5d freeze line is typed at minute resolution (`06:46Z`), and the push was at 06:46:11Z. §2 describes this correctly.
- `kaggle_versions.txt` gives `lastRunTime` only, so earlier versions of a kernel would not appear. Say so.

### 8. MINOR: code and docstring hygiene (no effect on results)
- `score_c5d.py:1-3`: the docstring says "the 2 C5c arms" and "python score_c5b.py runs/r11/c5/arms_b", copy-pasted from the C5b scorer.
- The `c5_numbers.py` docstring omits `arms_d`.
- `welch()` in `c5_numbers.py` uses fixed df = 18 and t = 2.101, which is a pooled-df t, not Welch. A true Welch interval gives [−0.0242, +0.0224], the same at 3 dp. Rename it, or use the Satterthwaite df.
- Source docstrings cite `skills/PREREG_*`.

### 9. MINOR: related work and G25
- There is no reference list. SPR, UNREAL and Stooke et al. appear only as author-year, and G25 marks them "cited without re-reading".
- G25 (dated 2026-12-02) is stale. Its verdict still says the result "flips ... to no effect (shared loss) across a 100× weight range", and it predates C5d. Update it, or don't ship it as current.
- The Kwon et al. line "find that the representation-to-RL update ratio matters" is stronger than G25's own note ("0.03:1 was used in one task"). Soften it to "use a low update ratio", unless the paper shows the ratio was varied.
- The 2606.30068 and Voelcker summaries are faithful to G25.

### 10. MINOR: release embarrassment
There is no email or personal path anywhere, including in the decoded kernels. But the hashed preregistrations contain household operational detail:
- `prereg/pre_run/PREREG_r11_c5.md:39`: "Not PIT's GPU while the user is gaming; not the laptop, whose GPU belongs to E2v3"
- `PREREG_r11_jepa.md:36`: "PIT is shared with Ollama"

"PIT" is unexplained in `paper.md:39`. The pre-run texts cannot be edited without breaking their hashes. Either accept this, or redact and publish the redaction alongside the original hash. Also define "PIT" as "a local workstation" in the paper. Header says "v1 (draft 2)": update it for the release.

## Red team 1 issues

| # | Issue | Status | Evidence in paper.md |
|---|---|---|---|
| 1 | "Optimizer decides" is a confounded bundle contrast | **Partly** | Bundle defined (l.20, l.165); grad norms "not logged" (l.165); C5d run. But the title still says "separate-optimizer", and "needs the bundle" overreaches (#3, #4) |
| 2 | Primary is one OOD set | Fixed | per-set table l.131–137; "about 10–13%" l.140 |
| 3 | Probe = set identity | Fixed | l.37 "majority-class rate is 0.40 … coarse set-identity probe" |
| 4 | Policy collapse; signature may follow behaviour | Fixed | l.156–161 |
| 5 | Prereg verifiable only for C5 | Fixed (wording nit #7) | l.92–95; hashes verified |
| 6 | Null stated as fact; rank rises unreported | **Partly** | Abstract "detectably" (l.18); rank CIs (l.144). Title still "do not change" |
| 7 | Stats: pooled, paired, Welch, labels | Fixed (Welch mislabel #8) | l.123–127, l.163 "exploratory" |
| 8 | Baseline reuse; GPU in logs | Fixed | l.77; l.232; T4 is in the kernel logs |
| 9 | Stop-grad tautology; 22 vs 30 | Fixed | l.51; l.28; 22 verified |
| 10 | Related work | Fixed (nits #9) | l.220–225 |

## Claims that survive
- Every printed number regenerates byte-identically and matches an independent recomputation.
- In the shared loss at w ≤ 1 (jepa 0.01–1; vic, rew and rssm 0.1–1), no arm changes the 3-set OOD reward detectably. Every interval contains 0, within about ±0.025, under unpaired, paired, pooled and Welch analyses. That is about ±13% on held_family. 140/140 seeds stay above 0.05.
- The r11 #5 separate-optimizer bundle, inside the same code and on T4, collapses JEPA at w = 1 and w = 0.1 to the always-wait policy on 10/10 seeds each. Training reward also collapses (0.124 → 0.039).
- Shared JEPA at w = 10 and 100 does not collapse (20/20 seeds > 0.05, minimum 0.219), while measurably altering the GRU state. Nominal weight up to 100 is therefore not sufficient for collapse.
- w = 10 costs about 0.02 OOD reward (robust to the bootstrap seed). w = 100 is borderline.
- VICReg raises GRU rank (+6.8 [5.6, 8.1]) with no detectable reward change. jepa, rew and rssm at w = 1 raise rank slightly.
- The preregistered predictions are reported faithfully against the hash-verified pre-run texts, misses included. C5d's outcome matched neither preregistered branch, and the paper says so plainly (l.177).
