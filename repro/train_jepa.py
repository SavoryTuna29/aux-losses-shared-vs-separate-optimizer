"""r11 #5 (skills/PREREG_r11_jepa.md): JEPA/SPR-style latent-prediction auxiliary loss on the M1 GRU zoo agent vs plain PPO.
Identical code for both arms (train_m1.rollout/update, same seeds, same budget); --aux 0 is plain PPO.
Aux (Schwarzer et al. 2021 SPR; LeCun 2022 JEPA): from the GRU state y_t and the actions a_t..a_{t+k-1}, a per-horizon MLP predicts
the latent of observation o_{t+k} under a target encoder (EMA copy of the online encoder, tau 0.99), k = 1..3; loss = 1 - cosine,
stop-gradient on the target. Aux epochs run after the PPO epochs on the same rollout and share the optimizer's encoder+GRU params.
The aux head lives outside the agent (saved as aux_s{s}.pt) so checkpoints load into the plain GRUArm for evaluation.
  python train_jepa.py --aux 1.0 --out runs/r11/jepa/aux1 --seeds 10 --steps 50e6
  python train_jepa.py --aux 0   --out runs/r11/jepa/ppo  --seeds 10 --steps 50e6
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.dont_write_bytecode = True
import zoo_ref as Z
from gvox.zoo_env import ZooPool, ZooEnv
from gvox.m1_agents import make
from train_m1 import rollout, update
from eval_m1 import tune_score

KH = 3


class Aux(nn.Module):
    def __init__(self, enc, h=128):          # GRUAgent H = 128
        super().__init__()
        self.tgt = copy.deepcopy(enc)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.pred = nn.ModuleList([nn.Sequential(nn.Linear(h + 2 * k, h), nn.ReLU(), nn.Linear(h, h)) for k in range(1, KH + 1)])

    @torch.no_grad()
    def ema(self, enc, tau=0.99):
        for pt, po in zip(self.tgt.parameters(), enc.parameters()):
            pt.mul_(tau).add_(po.detach(), alpha=1 - tau)


def aux_loss(agent, aux, obs, act, sg=False):
    pol = agent.pol; x = pol.enc(obs); y, _ = pol.gru(x)                 # [T, n, h]
    if sg:                                                                 # amendment 2 control: no aux gradient into encoder/GRU
        y = y.detach()
    with torch.no_grad():
        z = aux.tgt(obs)
    oh = F.one_hot(act, 2).float(); T = obs.shape[0]; L = 0.0
    for k in range(1, KH + 1):
        acts = torch.cat([oh[j:T - k + j] for j in range(k)], -1)          # a_t .. a_{t+k-1}
        p = aux.pred[k - 1](torch.cat([y[:T - k], acts], -1))
        L = L + (1 - F.cosine_similarity(p, z[k:], dim=-1)).mean()
    return L / KH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--steps", type=float, default=50e6); ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--E", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.95); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=256); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=40); ap.add_argument("--mem_frac", type=float, default=0.45)
    ap.add_argument("--aux_epochs", type=int, default=2)
    ap.add_argument("--aux_path", type=int, default=0)      # amendment 2: run the aux code path even when --aux 0
    ap.add_argument("--aux_sg", type=int, default=0)        # amendment 2: stop-gradient from the aux heads into the GRU/encoder
    ap.add_argument("--aux_lr_mult", type=float, default=1.0)  # amendment 2: aux optimizer lr multiplier (Adam is loss-scale invariant)
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/log.json") or os.path.exists(f"{a.out}/RUNNING"):   # finished or in progress: a queued duplicate is a no-op
        print("already done or running:", a.out); return
    os.makedirs(a.out, exist_ok=True); open(f"{a.out}/RUNNING", "w").write(str(os.getpid())); torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    S, N = a.seeds, a.N
    train = [x for x in Z.generate(1, n=4000) if x["split"] == "train"]
    env = ZooEnv(S * N, ZooPool(train), E=a.E, seed=a.seed0)
    gen = torch.Generator(device="cuda"); gen.manual_seed(a.seed0 + 1000)
    agents, opts, auxs, aopts = [], [], [], []
    for s in range(S):
        torch.manual_seed(a.seed0 + s)
        ag = make("gru").cuda(); agents.append(ag)
        opts.append(torch.optim.Adam([p for p in ag.parameters() if p.requires_grad], lr=a.lr, eps=1e-5))
        if a.aux > 0 or a.aux_path:
            ax = Aux(ag.pol.enc).cuda(); auxs.append(ax)
            aopts.append(torch.optim.Adam(list(ag.pol.enc.parameters()) + list(ag.pol.gru.parameters()) + list(ax.pred.parameters()), lr=a.lr * a.aux_lr_mult, eps=1e-5))
    print("G17", json.dumps(dict(args=vars(a), params=sum(p.numel() for p in agents[0].parameters()))), flush=True)
    t0 = time.time(); steps = 0; upd = 0; log = []
    while steps < a.steps:
        for ag in agents:
            ag.eval()
        B = rollout(env, agents, N, gen); torch.cuda.empty_cache(); inds = []
        for s, (ag, op) in enumerate(zip(agents, opts)):
            ag.train(); sl = slice(s * N, (s + 1) * N); ind = update(ag, op, B, sl, a)
            if a.aux > 0 or a.aux_path:
                obs, act = B["obs"][:, sl], B["a"][:, sl]
                for ep in range(a.aux_epochs):
                    perm = torch.randperm(N, device="cuda")
                    for s0 in range(0, N, a.mb):
                        m = perm[s0:s0 + a.mb]; raw = aux_loss(ag, auxs[s], obs[:, m], act[:, m], sg=bool(a.aux_sg)); l = a.aux * raw
                        aopts[s].zero_grad(); l.backward()
                        gn = torch.norm(torch.stack([p.grad.norm() for g_ in aopts[s].param_groups for p in g_["params"] if p.grad is not None]))   # aux-only grad norm (pre-clip)
                        torch.nn.utils.clip_grad_norm_(list(ag.pol.parameters()) + list(auxs[s].pred.parameters()), 0.5)
                        aopts[s].step(); auxs[s].ema(ag.pol.enc)
                ind["aux_loss"] = float(raw.detach()); ind["aux_gradnorm"] = float(gn)
            inds.append(ind)
        torch.cuda.empty_cache(); upd += 1; steps += a.E * N
        rec = dict(upd=upd, steps_per_seed=steps, sec=round(time.time() - t0, 1),
                   train_reward=[round(float(B["r"][:, s * N:(s + 1) * N].mean()), 4) for s in range(S)],
                   aux_loss=[i.get("aux_loss") for i in inds], aux_gradnorm=[i.get("aux_gradnorm") for i in inds],
                   policy_loss=[round(i.get("policy_loss", float("nan")), 5) for i in inds], value_loss=[round(i.get("value_loss", float("nan")), 5) for i in inds])
        if upd % a.eval_every == 0 or steps >= a.steps:
            for s, ag in enumerate(agents):
                torch.save(ag.state_dict(), f"{a.out}/net_s{s}_last.pt")
                if a.aux > 0:
                    torch.save(auxs[s].state_dict(), f"{a.out}/aux_s{s}.pt")
            rec["tune"] = [tune_score(ag)["mean"] for ag in agents]
        log.append(rec); print(json.dumps(rec), flush=True)
    json.dump(dict(log=log, wall_s=round(time.time() - t0, 1)), open(f"{a.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
