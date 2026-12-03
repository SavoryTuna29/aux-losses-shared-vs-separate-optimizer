"""r11 C5 (skills/PREREG_r11_c5.md): predictive auxiliary losses on the M1 GRU zoo agent, trained in the SAME optimizer as PPO
(one loss = PPO + w * aux per minibatch), unlike r11 #5 where the aux had its own Adam (which made the weight irrelevant and wrecked the policy).
Kinds (--kind):
  none : plain PPO through this code path (the baseline; G22)
  jepa : SPR/JEPA latent prediction as in r11 #5: from GRU state y_t + actions a_t..a_{t+k-1}, per-horizon MLP predicts the EMA target
         encoder latent of o_{t+k}, k = 1..3, loss 1 - cos, stop-grad target (tau 0.99)
  vic  : jepa + VICReg-style variance hinge (target std 0.3, ~ppo's GRU spread) and covariance penalty (x0.04) on the GRU states
  rew  : jepa + reward grounding (2606.30068): a linear head on each predicted latent regresses the reward r_{t+k-1} (MSE)
  rssm : Dreamer-style generative world-model aux (plain PyTorch; DreamerV3 itself is not used: JAX download, pixel-sized machinery):
         prior p(z_{t+1} | y_t, a_t), posterior q(z_{t+1} | y_t, a_t, enc(o_{t+1})), diagonal Gaussian z (32-d); decoder from (y_t, z)
         reconstructs o_{t+1} (MSE) and r_t (MSE); KL balancing 0.8/0.2 with 1-nat free bits. No imagination/actor-critic in latent space.
  python train_c5.py --kind jepa --w 0.1 --out runs/r11/c5/jepa_w01 --seeds 10 --steps 50e6
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.dont_write_bytecode = True
import zoo_ref as Z
from gvox.zoo_env import ZooPool, ZooEnv
from gvox.zoo_t import OBS_F
from gvox.m1_agents import make
from train_m1 import rollout
from eval_m1 import tune_score

KH = 3; H = 128; ZD = 32


class AuxJ(nn.Module):
    def __init__(self, enc, kind):
        super().__init__()
        self.kind = kind
        self.tgt = copy.deepcopy(enc)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.pred = nn.ModuleList([nn.Sequential(nn.Linear(H + 2 * k, H), nn.ReLU(), nn.Linear(H, H)) for k in range(1, KH + 1)])
        if kind == "rew":
            self.rhead = nn.ModuleList([nn.Linear(H, 1) for _ in range(KH)])

    @torch.no_grad()
    def ema(self, enc, tau=0.99):
        for pt, po in zip(self.tgt.parameters(), enc.parameters()):
            pt.mul_(tau).add_(po.detach(), alpha=1 - tau)

    def loss(self, x, y, obs, act, r):
        with torch.no_grad():
            z = self.tgt(obs)
        oh = F.one_hot(act, 2).float(); T = obs.shape[0]; Lj = 0.0; Lr = 0.0; parts = {}
        for k in range(1, KH + 1):
            acts = torch.cat([oh[j:T - k + j] for j in range(k)], -1)
            p = self.pred[k - 1](torch.cat([y[:T - k], acts], -1))
            Lj = Lj + (1 - F.cosine_similarity(p, z[k:], dim=-1)).mean()
            if self.kind == "rew":
                rr = self.rhead[k - 1](p).squeeze(-1)                       # reward of action a_{t+k-1}
                Lr = Lr + F.mse_loss(rr, r[k - 1:T - 1])
        Lj = Lj / KH; L = Lj; parts["jepa"] = Lj.item()
        if self.kind == "rew":
            Lr = Lr / KH; L = L + Lr; parts["rew"] = Lr.item()
        if self.kind == "vic":
            Y = y.reshape(-1, y.shape[-1]); Y = Y - Y.mean(0); sd = torch.sqrt(Y.var(0) + 1e-4)
            var = F.relu(0.3 - sd).mean(); C = (Y.T @ Y) / (Y.shape[0] - 1); off = C - torch.diag(torch.diag(C))
            cov = (off ** 2).sum() / Y.shape[1]; L = L + var + 0.04 * cov; parts.update(var=var.item(), cov=cov.item())
        return L, parts


class AuxRSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = nn.Sequential(nn.Linear(H + 2, H), nn.ELU(), nn.Linear(H, 2 * ZD))
        self.post = nn.Sequential(nn.Linear(H + 2 + H, H), nn.ELU(), nn.Linear(H, 2 * ZD))
        self.dec = nn.Sequential(nn.Linear(H + ZD, H), nn.ELU(), nn.Linear(H, OBS_F + 1))

    def ema(self, enc):
        pass

    @staticmethod
    def _dist(h):
        mu, ls = h.chunk(2, -1); return mu, ls.clamp(-5, 2)

    @staticmethod
    def _kl(m1, l1, m2, l2):                                               # KL(N1 || N2), diagonal, summed over dims
        return (l2 - l1 + (torch.exp(2 * l1) + (m1 - m2) ** 2) / (2 * torch.exp(2 * l2)) - 0.5).sum(-1)

    def loss(self, x, y, obs, act, r):
        oh = F.one_hot(act, 2).float(); T = obs.shape[0]
        ya = torch.cat([y[:T - 1], oh[:T - 1]], -1)
        pm, pl = self._dist(self.prior(ya)); qm, ql = self._dist(self.post(torch.cat([ya, x[1:]], -1)))
        z = qm + torch.exp(ql) * torch.randn_like(qm)
        out = self.dec(torch.cat([y[:T - 1], z], -1))
        rec = F.mse_loss(out[..., :OBS_F], obs[1:]); rew = F.mse_loss(out[..., OBS_F], r[:T - 1])
        kl_dyn = self._kl(qm.detach(), ql.detach(), pm, pl); kl_rep = self._kl(qm, ql, pm.detach(), pl.detach())
        kl = (0.8 * kl_dyn.clamp(min=1.0) + 0.2 * kl_rep.clamp(min=1.0)).mean()
        return rec + rew + kl, dict(rec=rec.item(), rew=rew.item(), kl=(0.8 * kl_dyn + 0.2 * kl_rep).mean().item())


def update(agent, aux, opt, B, sl, a):
    T = B["r"].shape[0]
    obs, act, r = B["obs"][:, sl], B["a"][:, sl], B["r"][:, sl]; N = r.shape[1]
    v_old, lp_old, own = B["v"][:, sl], B["logp"][:, sl], B["own"][:, sl].float()
    with torch.no_grad():
        adv = torch.zeros(T, N, device="cuda"); g = torch.zeros(N, device="cuda")
        for t in reversed(range(T)):
            nv = v_old[t + 1] if t < T - 1 else torch.zeros(N, device="cuda")
            g = r[t] + a.gamma * nv - v_old[t] + a.gamma * 0.95 * g; adv[t] = g
        ret = adv + v_old; advn = (adv - adv.mean()) / (adv.std() + 1e-8)
    pol = agent.pol; parts = {}
    params = [p for p in agent.parameters() if p.requires_grad] + ([p for p in aux.parameters() if p.requires_grad] if aux is not None else [])
    for ep in range(a.epochs):
        perm = torch.randperm(N, device="cuda")
        for s0 in range(0, N, a.mb):
            m = perm[s0:s0 + a.mb]
            x = pol.enc(obs[:, m]); y, _ = pol.gru(x)                      # the same forward feeds PPO heads and the aux
            lg, v = pol.pi(y), pol.v(y).squeeze(-1)
            lpa = torch.log_softmax(lg, -1); lp = lpa.gather(-1, act[:, m].unsqueeze(-1)).squeeze(-1)
            ratio = (lp - lp_old[:, m]).exp(); A = advn[:, m]; w_ = own[:, m]
            pl = -(torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A) * w_).sum() / w_.sum().clamp(min=1)
            vl = F.mse_loss(v, ret[:, m]); ent = -(lpa.exp() * lpa).sum(-1).mean()
            loss = pl + 0.5 * vl - a.ent * ent
            if aux is not None:
                al, parts = aux.loss(x, y, obs[:, m], act[:, m], r[:, m]); loss = loss + a.w * al; parts["aux"] = al.item()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 0.5); opt.step()
            if aux is not None:
                aux.ema(pol.enc)
    return dict(policy_loss=float(pl), value_loss=float(vl), entropy=float(ent), **parts)


def sep_aux_step(ag, aux, aop, B, sl, a):
    """r11 #5 protocol (train_jepa.py): 2 aux epochs, loss = w * jepa, own Adam over enc + GRU + predictor, clip 0.5, EMA target."""
    obs, act, r = B["obs"][:, sl], B["a"][:, sl], B["r"][:, sl]; N = obs.shape[1]; pol = ag.pol
    for ep in range(2):
        perm = torch.randperm(N, device="cuda")
        for s0 in range(0, N, a.mb):
            m = perm[s0:s0 + a.mb]; x = pol.enc(obs[:, m]); y, _ = pol.gru(x)
            al, parts = aux.loss(x, y, obs[:, m], act[:, m], r[:, m]); l = a.w * al
            aop.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(list(pol.parameters()) + list(aux.pred.parameters()), 0.5); aop.step(); aux.ema(pol.enc)
    return dict(aux=float(al), **parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["none", "jepa", "vic", "rew", "rssm"]); ap.add_argument("--w", type=float, default=0.0)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--steps", type=float, default=50e6); ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--E", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.95); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=256); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=40); ap.add_argument("--mem_frac", type=float, default=0.9)
    ap.add_argument("--max_updates", type=int, default=0)               # determinism check: stop after this many updates
    ap.add_argument("--sep_opt", type=int, default=0)   # C5c (PREREG_r11_c5c.md): r11 #5 protocol - aux trained by its OWN Adam over enc+GRU+predictor,
                                                        # 2 aux epochs after the PPO update (train_jepa.py), instead of one shared loss
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/log.json"):
        print("already done:", a.out); return
    os.makedirs(a.out, exist_ok=True); torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    S, N = a.seeds, a.N
    train = [x for x in Z.generate(1, n=4000) if x["split"] == "train"]
    env = ZooEnv(S * N, ZooPool(train), E=a.E, seed=a.seed0)
    gen = torch.Generator(device="cuda"); gen.manual_seed(a.seed0 + 1000)
    agents, auxs, opts, aopts = [], [], [], []
    for s in range(S):
        torch.manual_seed(a.seed0 + s)
        ag = make("gru").cuda(); agents.append(ag)
        ax = None if a.kind == "none" else (AuxRSSM() if a.kind == "rssm" else AuxJ(ag.pol.enc, a.kind)).cuda(); auxs.append(ax)
        ps = [p for p in ag.parameters() if p.requires_grad] + ([p for p in ax.parameters() if p.requires_grad] if ax is not None else [])
        if a.sep_opt:
            assert a.kind == "jepa"
            opts.append(torch.optim.Adam([p for p in ag.parameters() if p.requires_grad], lr=a.lr, eps=1e-5))
            aopts.append(torch.optim.Adam(list(ag.pol.enc.parameters()) + list(ag.pol.gru.parameters()) + list(ax.pred.parameters()), lr=a.lr, eps=1e-5))
        else:
            opts.append(torch.optim.Adam(ps, lr=a.lr, eps=1e-5))
    print("G17", json.dumps(dict(args=vars(a), params=sum(p.numel() for p in agents[0].parameters()),
                                 aux_params=sum(p.numel() for p in auxs[0].parameters()) if auxs[0] is not None else 0,
                                 device=torch.cuda.get_device_name(0), torch=torch.__version__)), flush=True)
    t0 = time.time(); steps = 0; upd = 0; log = []
    while steps < a.steps:
        for ag in agents:
            ag.eval()
        B = rollout(env, agents, N, gen); torch.cuda.empty_cache(); inds = []
        for s, (ag, op) in enumerate(zip(agents, opts)):
            ag.train(); sl = slice(s * N, (s + 1) * N)
            if a.sep_opt:
                ind = update(ag, None, op, B, sl, a); ind.update(sep_aux_step(ag, auxs[s], aopts[s], B, sl, a)); inds.append(ind)
            else:
                inds.append(update(ag, auxs[s], op, B, sl, a))
        torch.cuda.empty_cache(); upd += 1; steps += a.E * N
        rec = dict(upd=upd, steps_per_seed=steps, sec=round(time.time() - t0, 1),
                   train_reward=[round(float(B["r"][:, s * N:(s + 1) * N].mean()), 4) for s in range(S)], ind=inds)
        if upd % a.eval_every == 0 or steps >= a.steps:
            for s, ag in enumerate(agents):
                torch.save(ag.state_dict(), f"{a.out}/net_s{s}_last.pt")
            rec["tune"] = [tune_score(ag)["mean"] for ag in agents]
        log.append(rec); print(json.dumps(rec), flush=True)
        if a.max_updates and upd >= a.max_updates:
            break
    json.dump(dict(log=log, wall_s=round(time.time() - t0, 1)), open(f"{a.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
