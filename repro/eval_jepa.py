"""r11 #5 evaluation (skills/PREREG_r11_jepa.md). LAST checkpoints (no selection) of each arm, on FRESH out-of-distribution
instances never used for training or selection: zoo generate(seed 7771) held_family + held_combo splits, and fresh gate(cyclic, regional)
composites (rng 7772).
  PRIMARY  free-play mean extrinsic reward per encounter (stochastic, E = 100, 4 reps), mean over the three OOD sets.
  SYSTEM INFERENCE  linear probe (5-fold CV logistic regression) decoding the system's family from the GRU state after 40 steps,
                    on the held_family and held_combo systems (families/combos never trained on).
  python eval_jepa.py runs/r11/jepa/ppo runs/r11/jepa/aux1 ...   -> runs/r11/jepa/eval.json
"""
import json, os, sys
import numpy as np
import torch
sys.dont_write_bytecode = True
import zoo_ref as Z
from gvox.zoo_env import ZooPool, ZooEnv
from gvox.m1_agents import make
from eval_m1 import freeplay


def ood_sets():
    insts = Z.generate(7771, n=4000); rng = np.random.default_rng(7772)
    return {"held_family": [x for x in insts if x["split"] == "held_family"], "held_combo": [x for x in insts if x["split"] == "held_combo"],
            "regional_comp": [Z.make_instance(rng, None, "eval", 0.8, compose=("cyclic", "regional")) for _ in range(256)]}


def label(x):
    return "gate({},{})".format(*x["compose"]) if x.get("compose") else x["family"]


@torch.no_grad()
def states(agent, insts, T=40, env_seed=41, act_seed=6101):
    n = len(insts); env = ZooEnv(n, ZooPool(insts), E=100, seed=env_seed); o = env.new_systems(torch.arange(n, device="cuda"))
    g = torch.Generator(device="cuda"); g.manual_seed(act_seed); st = agent.init_state(n)
    for t in range(T):
        a, _, _, _, st = agent.act(o, st, "stochastic", g); o2, e = env.step(a); st = agent.observe(st, a, e, o2); o = o2
    return st["h"][0].cpu().numpy()


def probe(H, y, folds=5, seed=0):
    """5-fold CV multinomial logistic regression (torch, L2 1e-3, standardised features, full-batch Adam 300 steps)."""
    cls = sorted(set(y)); Y = torch.tensor([cls.index(v) for v in y]); X = torch.tensor(H, dtype=torch.float32)
    if len(cls) < 2:
        return float("nan")
    idx = torch.randperm(len(Y), generator=torch.Generator().manual_seed(seed)); acc = []
    for f in range(folds):
        te = idx[f::folds]; tr = torch.tensor([i for i in idx.tolist() if i not in set(te.tolist())])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        W = torch.zeros(X.shape[1], len(cls), requires_grad=True); b = torch.zeros(len(cls), requires_grad=True); opt = torch.optim.Adam([W, b], 0.05)
        for _ in range(300):
            l = torch.nn.functional.cross_entropy(Xtr @ W + b, Y[tr]) + 1e-3 * (W ** 2).sum(); opt.zero_grad(); l.backward(); opt.step()
        acc.append(float(((Xte @ W + b).argmax(1) == Y[te]).float().mean()))
    return float(np.mean(acc))


def main():
    torch.cuda.set_per_process_memory_fraction(0.45); sets = ood_sets(); res = {}
    for d in sys.argv[1:]:
        arm = os.path.basename(d.rstrip("/")); rows = []
        for f in sorted(x for x in os.listdir(d) if x.startswith("net_s") and x.endswith("_last.pt")):
            ag = make("gru").cuda().eval(); ag.load_state_dict(torch.load(f"{d}/{f}", map_location="cuda"))
            r = {k: float(freeplay(ag, xs).mean()) for k, xs in sets.items()}; r["mean"] = float(np.mean([r[k] for k in sets]))
            for k in ("held_family", "held_combo"):
                r[f"probe_{k}"] = probe(states(ag, sets[k]), np.array([label(x) for x in sets[k]]))
            rows.append(r); print(arm, f, {k: round(v, 4) for k, v in r.items()}, flush=True)
        res[arm] = rows
    json.dump(res, open("runs/r11/jepa/eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
