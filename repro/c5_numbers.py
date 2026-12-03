"""Paper 8 numbers: every value the paper prints, computed from the per-seed evaluation files (no model calls, no training).
  r11 #5 (separate aux optimizer, train_jepa.py, PIT RTX 5070 Ti): runs/r11/jepa/{eval_controls,probe_controls,collapse,collapse_controls}.json
  C5 / C5b / C5c / C5d (train_c5.py, Kaggle T4):                   runs/r11/c5/{arms,arms_b,arms_c,arms_d}/<arm>/eval.json
  python c5_numbers.py -> runs/r11/c5/paper_numbers.json (flat labels; paper_c5/render.py fills paper_src.md from it)
Bootstrap: eval_c5.diff_ci (4000 resamples of seeds, seed 1) for arm − none; seed-level 95% percentile CI for single arms."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True

R = "runs/r11"; OUT = f"{R}/c5/paper_numbers.json"; N = {}


def diff_ci(a, b, n=4000, seed=1):           # identical to eval_c5.diff_ci (copied so this script needs numpy only)
    g = np.random.default_rng(seed); a, b = np.array(a), np.array(b)
    bs = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(a.mean() - b.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]


def put(k, v):
    N[k] = v


# ---- r11 #5: separate-optimizer protocol (closed result, motivating) ----
EV = json.load(open(f"{R}/jepa/eval_controls.json")); PR = json.load(open(f"{R}/jepa/probe_controls.json"))
CO = {**json.load(open(f"{R}/jepa/collapse.json")), **json.load(open(f"{R}/jepa/collapse_controls.json"))}
R11 = {"ppo": "ppo", "aux1": "aux1", "aux01": "aux01", "aux1lr01": "aux1lr01", "aux0path": "aux0path", "aux1sg": "aux1sg"}
for arm in R11:
    p = [x["mean"] for x in EV[arm]]
    put(f"r11.{arm}.primary", round(float(np.mean(p)), 3)); put(f"r11.{arm}.n", len(p)); put(f"r11.{arm}.seeds_gt", int(sum(x > 0.05 for x in p)))
    put(f"r11.{arm}.probe", round(float(np.mean(PR[arm])), 3))
    if arm in CO:
        put(f"r11.{arm}.gru_std", round(float(np.mean([c["gru"]["mean_std"] for c in CO[arm]])), 3))
        put(f"r11.{arm}.gru_rank", round(float(np.mean([c["gru"]["eff_rank"] for c in CO[arm]])), 1))
    if arm != "ppo":
        put(f"r11.{arm}.minus_ppo", diff_ci(p, [x["mean"] for x in EV["ppo"]]))

# ---- C5 / C5b / C5c: shared optimizer (and C5c: separate optimizer inside the C5 code path) ----
DIRS = {"arms": ["none", "jepa_w001", "jepa_w003", "jepa_w01", "vic_w01", "rew_w01", "rssm_w01"],
        "arms_b": ["jepa_w03", "jepa_w1", "vic_w03", "vic_w1", "rew_w03", "rew_w1", "rssm_w03", "rssm_w1"],
        "arms_c": ["sep_w1", "sep_w01"], "arms_d": ["jepa_w10", "jepa_w100"]}
rows = {}
for d, arms in DIRS.items():
    for arm in arms:
        f = f"{R}/c5/{d}/{arm}/eval.json"
        if os.path.exists(f):
            rows[arm] = json.load(open(f))
none = rows["none"]; P0 = [r["primary"] for r in none]; Q0 = [r["probe_union"] for r in none]
for arm, rs in rows.items():
    P = [r["primary"] for r in rs]; Q = [r["probe_union"] for r in rs]
    put(f"c5.{arm}.n", len(rs)); put(f"c5.{arm}.primary", round(float(np.mean(P)), 3)); put(f"c5.{arm}.primary_sd", round(float(np.std(P)), 3))
    put(f"c5.{arm}.seeds_gt", int(sum(p > 0.05 for p in P))); put(f"c5.{arm}.probe", round(float(np.mean(Q)), 3))
    put(f"c5.{arm}.gru_std", round(float(np.mean([r["gru"]["mean_std"] for r in rs])), 3)); put(f"c5.{arm}.gru_rank", round(float(np.mean([r["gru"]["eff_rank"] for r in rs])), 1))
    put(f"c5.{arm}.enc_rank", round(float(np.mean([r["enc"]["eff_rank"] for r in rs])), 1))
    if arm != "none":
        put(f"c5.{arm}.minus_none", diff_ci(P, P0)); put(f"c5.{arm}.probe_minus_none", diff_ci(Q, Q0))
        put(f"c5.{arm}.gru_std_ratio", round(N[f"c5.{arm}.gru_std"] / N["c5.none.gru_std"], 2))

SHARED = [a for a in DIRS["arms"] + DIRS["arms_b"] if a != "none"]
put("X.n_shared_arms", len(SHARED)); put("X.n_shared_seeds", sum(N[f"c5.{a}.n"] for a in SHARED))
put("X.shared_seeds_gt", sum(N[f"c5.{a}.seeds_gt"] for a in SHARED))
d = [N[f"c5.{a}.minus_none"][0] for a in SHARED]; lo = [N[f"c5.{a}.minus_none"][1] for a in SHARED]; hi = [N[f"c5.{a}.minus_none"][2] for a in SHARED]
put("X.shared_diff_min", round(min(d), 3)); put("X.shared_diff_max", round(max(d), 3))
put("X.shared_ci_lo_min", round(min(lo), 3)); put("X.shared_ci_hi_max", round(max(hi), 3))
put("X.shared_hurts", sum(h < 0 and x <= -0.01 for x, h in zip(d, hi))); put("X.shared_helps", sum(l > 0 and x >= 0.01 for x, l in zip(d, lo)))
pd = [N[f"c5.{a}.probe_minus_none"][0] for a in SHARED]; put("X.shared_probe_diff_min", round(min(pd), 3)); put("X.shared_probe_diff_max", round(max(pd), 3))
put("X.port_diff", round(N["c5.none.primary"] - N["r11.ppo.primary"], 3)); put("X.port_probe_diff", round(N["c5.none.probe"] - N["r11.ppo.probe"], 3))
put("X.w_min", 0.01); put("X.w_max", 1.0)
if "sep_w1" in rows:
    put("X.sep_w1_minus_jepa_w1", diff_ci([r["primary"] for r in rows["sep_w1"]], [r["primary"] for r in rows["jepa_w1"]]))
    put("X.sep_w01_minus_jepa_w01", diff_ci([r["primary"] for r in rows["sep_w01"]], [r["primary"] for r in rows["jepa_w01"]]))

# ---- red team 1 additions (exploratory analyses, labelled in the paper) ----
SETS = ["held_family", "held_combo", "regional_comp"]
for st in SETS:
    v = [r[st] for r in none]; put(f"set.none.{st}", round(float(np.mean(v)), 4)); put(f"set.none.{st}.sd", round(float(np.std(v)), 4))
allP = [r["primary"] for a in ["none"] + SHARED for r in rows[a]]
fam = [r["held_family"] for a in ["none"] + SHARED for r in rows[a]]; rest = [r["primary"] - r["held_family"] / 3 for a in ["none"] + SHARED for r in rows[a]]
put("set.var_share_family", round(float(np.var(np.array(fam) / 3) / np.var(allP)), 3))
for a in SHARED + [x for x in ("sep_w1", "sep_w01", "jepa_w10", "jepa_w100") if x in rows]:
    for st in SETS:
        put(f"set.{a}.{st}.minus_none", diff_ci([r[st] for r in rows[a]], [r[st] for r in none]))
fd = [N[f"set.{a}.held_family.minus_none"] for a in SHARED]
put("set.family_ci_lo_min", round(min(x[1] for x in fd), 3)); put("set.family_ci_hi_max", round(max(x[2] for x in fd), 3))
put("set.family_halfwidth_pct", round(100 * max(max(abs(x[1]), abs(x[2])) for x in fd) / N["set.none.held_family"], 0))
# pooled non-vic shared arms vs none (correlated contrasts share one baseline)
nv = [a for a in SHARED if not a.startswith("vic")]
put("X.pooled_nonvic", diff_ci([np.mean([rows[a][s]["primary"] for a in nv]) for s in range(10)], P0)); put("X.n_nonvic", len(nv))
# paired bootstrap over seeds (seeds share seed0+s across arms) and Welch t intervals
def paired(a, b, n=4000, seed=1):
    g = np.random.default_rng(seed); d = np.array(a) - np.array(b); bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]
def t18(a, b):     # pooled-df t interval (df = 18, t = 2.101); NOT Welch-Satterthwaite (red team 2 #8), same at 3 dp here
    a, b = np.array(a), np.array(b); se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)); df = 18; t = 2.101
    return [round(float(a.mean() - b.mean()), 4), round(float(a.mean() - b.mean() - t * se), 4), round(float(a.mean() - b.mean() + t * se), 4)]
pc = [paired([r["primary"] for r in rows[a]], P0) for a in SHARED]; wc = [t18([r["primary"] for r in rows[a]], P0) for a in SHARED]
put("X.paired_lo_min", round(min(x[1] for x in pc), 3)); put("X.paired_hi_max", round(max(x[2] for x in pc), 3)); put("X.paired_all_contain0", all(x[1] <= 0 <= x[2] for x in pc))
put("X.welch_lo_min", round(min(x[1] for x in wc), 3)); put("X.welch_hi_max", round(max(x[2] for x in wc), 3)); put("X.welch_all_contain0", all(x[1] <= 0 <= x[2] for x in wc))
# representation: rank and std differences with CIs
for a in SHARED + [x for x in ("sep_w1", "sep_w01", "jepa_w10", "jepa_w100") if x in rows]:
    put(f"c5.{a}.rank_minus_none", diff_ci([r["gru"]["eff_rank"] for r in rows[a]], [r["gru"]["eff_rank"] for r in none]))
    put(f"c5.{a}.std_minus_none", diff_ci([r["gru"]["mean_std"] for r in rows[a]], [r["gru"]["mean_std"] for r in none]))
put("X.vic_diffs_positive", all(N[f"c5.{a}.minus_none"][0] > 0 for a in ("vic_w01", "vic_w03", "vic_w1")))
# training reward at the end of training (mean of the last 10 updates, per seed) from log.json
for d_, arms in DIRS.items():
    for a in arms:
        f = f"{R}/c5/{d_}/{a}/log.json"
        if os.path.exists(f) and a in rows:
            L = json.load(open(f))["log"]; tr = np.array([x["train_reward"] for x in L[-10:]]).mean(0)
            put(f"c5.{a}.train_reward", round(float(tr.mean()), 3))
# red team 2: C5d robustness (exploratory). Share of bootstrap seeds 0..199 (4000 resamples each, the frozen scorer's method) whose
# upper bound is < 0; Welch-Satterthwaite p; paired bootstrap; training-reward difference.
from scipy import stats
for a in ("jepa_w10", "jepa_w100"):
    if a not in rows:
        continue
    P = [r["primary"] for r in rows[a]]
    put(f"c5d.{a}.hurts_seed_share", round(float(np.mean([diff_ci(P, P0, seed=s)[2] < 0 for s in range(200)])), 2))
    put(f"c5d.{a}.welch_p", round(float(stats.ttest_ind(P, P0, equal_var=False).pvalue), 3))
    put(f"c5d.{a}.paired", paired(P, P0))
    tr = lambda d_, a_: np.array([x["train_reward"] for x in json.load(open(f"{R}/c5/{d_}/{a_}/log.json"))["log"][-10:]]).mean(0)
    put(f"c5d.{a}.train_minus_none", diff_ci(tr("arms_d", a), tr("arms", "none")))
# probe chance: majority class of the 3 OOD sets (500 / 500 / 256)
put("X.probe_majority", round(500 / 1256, 3))
json.dump(N, open(OUT, "w", newline="\n"), indent=1, sort_keys=True)   # LF on every OS (byte-identical rebuilds)
print(len(N), "labels ->", OUT, "| C5c present:", "sep_w1" in rows)
