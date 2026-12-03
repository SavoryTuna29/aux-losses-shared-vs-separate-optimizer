"""r11 C5 evaluation + scripted scorer (skills/PREREG_r11_c5.md). LAST checkpoints only, same fresh OOD sets as r11 #5 (eval_jepa.ood_sets).
  eval:  python eval_c5.py eval <arm_dir> [...]   -> <arm_dir>/eval.json  (per seed: PRIMARY free-play reward on the 3 OOD sets,
         union probe (3 classes), encoder/GRU mean per-dim std and effective rank)
  score: python eval_c5.py score <root>           -> <root>/score.json; arm - none contrasts (bootstrap over seeds) and decision rules.
         Exits non-zero if any frozen arm is missing an eval.json with 10 seeds."""
import json, os, sys
import numpy as np, torch
sys.dont_write_bytecode = True
import eval_jepa as E
from gvox.zoo_env import ZooPool, ZooEnv
from eval_m1 import freeplay

FROZEN = ["none", "jepa_w001", "jepa_w003", "jepa_w01", "vic_w01", "rew_w01", "rssm_w01"]


@torch.no_grad()
def collect(agent, insts, T=40):
    n = len(insts); env = ZooEnv(n, ZooPool(insts), E=100, seed=41); o = env.new_systems(torch.arange(n, device="cuda"))
    g = torch.Generator(device="cuda"); g.manual_seed(6101); st = agent.init_state(n); Zs = []
    for t in range(T):
        if t % 4 == 0:
            Zs.append(agent.pol.enc(o).reshape(n, -1).cpu())
        a, _, _, _, st = agent.act(o, st, "stochastic", g); o2, e = env.step(a); st = agent.observe(st, a, e, o2); o = o2
    return torch.cat(Zs).numpy(), st["h"][0].cpu().numpy()


def stats(X):
    X = X - X.mean(0); s = np.linalg.svd(X, compute_uv=False); p = s / s.sum(); p = p[p > 0]
    return dict(mean_std=float(X.std(0).mean()), eff_rank=float(np.exp(-(p * np.log(p)).sum())))


def evaluate(d):
    sets = E.ood_sets(); allx = [x for k in sets for x in sets[k]]; y = np.array([E.label(x) for x in allx]); rows = []
    for f in sorted((x for x in os.listdir(d) if x.startswith("net_s") and x.endswith("_last.pt")), key=lambda s: int(s[5:-8])):
        ag = E.make("gru").cuda().eval(); ag.load_state_dict(torch.load(f"{d}/{f}", map_location="cuda"))
        r = {k: float(freeplay(ag, xs).mean()) for k, xs in sets.items()}; r["primary"] = float(np.mean([r[k] for k in sets]))
        r["probe_union"] = E.probe(E.states(ag, allx), y)
        Zm, Hm = collect(ag, allx); r["enc"] = stats(Zm); r["gru"] = stats(Hm); r["ckpt"] = f
        rows.append(r); print(os.path.basename(d.rstrip("/")), f, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    json.dump(rows, open(f"{d}/eval.json", "w"), indent=1)


def diff_ci(a, b, n=4000, seed=1):
    g = np.random.default_rng(seed); a, b = np.array(a), np.array(b)
    bs = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(a.mean() - b.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]


def score(root):
    res = {}; missing = []
    for arm in FROZEN:
        f = f"{root}/{arm}/eval.json"
        if not os.path.exists(f) or len(json.load(open(f))) != 10:
            missing.append(arm); continue
        res[arm] = json.load(open(f))
    out = {"arms": {}}
    for arm, rows in res.items():
        P = [r["primary"] for r in rows]; Q = [r["probe_union"] for r in rows]
        out["arms"][arm] = dict(primary=round(float(np.mean(P)), 4), primary_sd=round(float(np.std(P)), 4), seeds_gt_005=int(sum(p > 0.05 for p in P)),
                                probe=round(float(np.mean(Q)), 4), gru_std=round(float(np.mean([r["gru"]["mean_std"] for r in rows])), 4),
                                gru_rank=round(float(np.mean([r["gru"]["eff_rank"] for r in rows])), 2))
        if arm != "none" and "none" in res:
            out["arms"][arm]["primary_minus_none"] = diff_ci(P, [r["primary"] for r in res["none"]])
            out["arms"][arm]["probe_minus_none"] = diff_ci(Q, [r["probe_union"] for r in res["none"]])
    # decision rules (prereg)
    dec = {}
    for arm, v in out["arms"].items():
        if arm == "none":
            continue
        d = v["primary_minus_none"]; p = v["probe_minus_none"]
        dec[arm] = ("HELPS" if d[0] >= 0.01 and d[1] > 0 else "HURTS" if d[0] <= -0.01 and d[2] < 0 else "NO CLEAR EFFECT") + \
                   (" | probe gain" if p[0] >= 0.05 and p[1] > 0 else "")
    out["decision"] = dec; json.dump(out, open(f"{root}/score.json", "w"), indent=1); print(json.dumps(out, indent=1))
    if missing:
        sys.exit("MISSING FROZEN READOUTS: " + ", ".join(missing))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.9) if torch.cuda.is_available() else None
    if sys.argv[1] == "eval":
        for d in sys.argv[2:]:
            evaluate(d)
    else:
        score(sys.argv[2])
