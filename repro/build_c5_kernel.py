"""Build self-contained Kaggle kernel scripts for r11 C5 (skills/PREREG_r11_c5.md): the code files are embedded (base64) and unpacked into
/kaggle/working at start, so the kernel needs no dataset. One script per phase:
  pilot : determinism check (none, 2 seeds x 3 updates, twice) + G17 pilot (every arm, 2 seeds x 5M) -> pilot_summary.json
  full1 : none, jepa_w001, jepa_w003, jepa_w01 (10 seeds x 50M each) + eval
  full2 : vic_w01, rew_w01, rssm_w01 (10 seeds x 50M each) + eval
  python build_c5_kernel.py -> kaggle_c5/<phase>/kernel.py (+ MANIFEST of embedded file hashes)"""
import base64, hashlib, json, os

FILES = ["zoo_ref.py", "gvox/__init__.py", "gvox/zoo_env.py", "gvox/zoo_t.py", "gvox/m1_agents.py", "gvox/f2_agents.py",
         "train_m1.py", "eval_m1.py", "eval_jepa.py", "train_c5.py", "eval_c5.py"]
ARMS = {"none": ("none", 0.0), "jepa_w001": ("jepa", 0.01), "jepa_w003": ("jepa", 0.03), "jepa_w01": ("jepa", 0.1),
        "vic_w01": ("vic", 0.1), "rew_w01": ("rew", 0.1), "rssm_w01": ("rssm", 0.1),
        "jepa_w03": ("jepa", 0.3), "jepa_w1": ("jepa", 1.0), "vic_w03": ("vic", 0.3), "vic_w1": ("vic", 1.0),
        "rew_w03": ("rew", 0.3), "rew_w1": ("rew", 1.0), "rssm_w03": ("rssm", 0.3), "rssm_w1": ("rssm", 1.0),
        "sep_w1": ("jepa", 1.0, 1), "sep_w01": ("jepa", 0.1, 1),
        "jepa_w10": ("jepa", 10.0), "jepa_w100": ("jepa", 100.0)}   # C5d (skills/PREREG_r11_c5d.md): shared loss, large weights   # C5c (skills/PREREG_r11_c5c.md): separate aux optimizer   # C5b (skills/PREREG_r11_c5b.md)
PHASES = {"pilot": list(ARMS), "full1": ["none", "jepa_w001", "jepa_w003", "jepa_w01"], "full2": ["vic_w01", "rew_w01", "rssm_w01"],
          "b1": ["jepa_w03", "jepa_w1", "vic_w03", "vic_w1"], "b2": ["rew_w03", "rew_w1", "rssm_w03", "rssm_w1"], "c5c": ["sep_w1", "sep_w01"], "c5d": ["jepa_w10", "jepa_w100"]}

DRIVER = r'''
import base64, json, os, subprocess, sys, time, hashlib
W = "/kaggle/working"; os.chdir(W)
for p, b in FILES.items():
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True); open(p, "wb").write(base64.b64decode(b))
print("unpacked", {p: hashlib.sha256(base64.b64decode(b)).hexdigest()[:12] for p, b in FILES.items()}, flush=True)
subprocess.run(["nvidia-smi"]); R = "runs/r11/c5"; os.makedirs(R, exist_ok=True)
def sh(args, log):
    t = time.time(); r = subprocess.run([sys.executable] + args, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    print(" ".join(args), "rc", r.returncode, round(time.time() - t), "s", flush=True); return r.returncode
def logrows(d):
    return json.load(open(f"{d}/log.json"))["log"] if os.path.exists(f"{d}/log.json") else []
if PHASE == "pilot":
    summ = {"det": {}, "g17": {}}
    for rep in (1, 2):
        sh(["train_c5.py", "--kind", "none", "--out", f"{R}/det{rep}", "--seeds", "2", "--steps", "1e9", "--max_updates", "3", "--eval_every", "1000"], f"{R}/det{rep}.log")
    a, b = logrows(f"{R}/det1"), logrows(f"{R}/det2")
    if a and b:
        da = [x for r1, r2 in zip(a, b) for x in [abs(u - v) for u, v in zip(r1["train_reward"], r2["train_reward"])] +
              [abs(i1["policy_loss"] - i2["policy_loss"]) for i1, i2 in zip(r1["ind"], r2["ind"])]]
        summ["det"] = dict(identical=max(da) == 0.0, max_abs_diff=max(da))
    for arm in ARMS_RUN:
        kind, w = ARMS[arm][:2]; d = f"{R}/pilot_{arm}"
        rc = sh(["train_c5.py", "--kind", kind, "--w", str(w), "--out", d, "--seeds", "2", "--steps", "5e6", "--eval_every", "1000"], f"{d}.log")
        L = logrows(d); g = dict(rc=rc, updates=len(L))
        if L:
            tr = [sum(x["train_reward"]) / 2 for x in L]; g.update(train_first5=sum(tr[:5]) / 5, train_last5=sum(tr[-5:]) / 5, wall_s=L[-1]["sec"])
            g["nan"] = any(v != v for x in L for i in x["ind"] for v in i.values() if isinstance(v, float))
            if kind != "none":
                al = [sum(i["aux"] for i in x["ind"]) / 2 for x in L]; g.update(aux_first5=sum(al[:5]) / 5, aux_last5=sum(al[-5:]) / 5)
            g["extrap_10x50M_h"] = round(L[-1]["sec"] / 3600 * 10 * 5 / 2 * (50e6 / 5e6) / 5, 2)   # time scales ~linearly in seeds x steps
        summ["g17"][arm] = g; print(arm, json.dumps(g), flush=True)
    json.dump(summ, open(f"{R}/pilot_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
else:
    for arm in ARMS_RUN:
        kind, w = ARMS[arm][:2]; extra = ["--sep_opt", "1"] if len(ARMS[arm]) > 2 else []
        sh(["train_c5.py", "--kind", kind, "--w", str(w), "--out", f"{R}/{arm}", "--seeds", "10", "--steps", "50e6"] + extra, f"{R}/{arm}.log")
        sh(["eval_c5.py", "eval", f"{R}/{arm}"], f"{R}/{arm}_eval.log")
    for arm in ARMS_RUN:                                   # keep outputs small: drop all but the last checkpoints (already last-only)
        pass
print("PHASE DONE", PHASE, flush=True)
'''


def main():
    here = os.path.dirname(os.path.abspath(__file__)); enc = {}; man = {}
    for f in FILES:
        b = open(os.path.join(here, f), "rb").read(); enc[f] = base64.b64encode(b).decode(); man[f] = hashlib.sha256(b).hexdigest()
    for ph, arms in PHASES.items():
        if len(__import__("sys").argv) > 1 and ph not in __import__("sys").argv[1:]:
            continue
        d = os.path.join(here, "kaggle_c5", ph); os.makedirs(d, exist_ok=True)
        src = (f"# r11 C5 Kaggle kernel, phase {ph} (generated by build_c5_kernel.py; skills/PREREG_r11_c5.md)\n"
               f"PHASE = {ph!r}\nARMS = {json.dumps(ARMS)}\nARMS_RUN = {json.dumps(arms)}\nFILES = {json.dumps(enc)}\n" + DRIVER)
        open(os.path.join(d, "kernel.py"), "w", newline="\n").write(src)
        json.dump(man, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
        print(ph, "kernel.py", len(src) // 1024, "KB", hashlib.sha256(src.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
