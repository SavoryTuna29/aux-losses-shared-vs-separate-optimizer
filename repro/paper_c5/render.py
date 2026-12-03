"""Render paper_src.md -> paper.md, filling every {{label}} from runs/r11/c5/paper_numbers.json (written by c5_numbers.py).
Syntax:  {{label}}          value (floats to 2 dp, lists as [a, b])
         {{label:3}}        floats to 3 dp
         {{=a - b}}         difference of two labels, signed, 2 dp
Any unknown label is an error, so no number in the paper can be hand-typed through this path.
Also writes trace.md: every label used, its value, and the line it appears on."""
import json, os, re, sys

H = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(H, "..", "runs", "r11", "c5", "paper_numbers.json")))


def fmt(v, dp=2):
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x, dp) for x in v) + "]"
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v.is_integer() and dp == 0:
            return str(int(v))
        s = f"{v:.{dp}f}"
        return "0." + "0" * dp if s in ("-0." + "0" * dp,) else s
    return str(v)


used = []


def sub(m):
    body = m.group(1).strip()
    if body.startswith("="):
        a, b = [x.strip() for x in body[1:].split(" - ")]
        for k in (a, b):
            if k not in N:
                sys.exit(f"unknown label: {k}")
        v = N[a] - N[b]; used.append((body, round(v, 4)))
        return ("+" if v > 0 else "") + fmt(float(v))
    dp = 2
    if re.search(r":\d$", body):
        body, dp = body[:-2], int(body[-1])
    v = N.get(body)
    if body not in N:
        m = re.match(r"^(.*)\[(\d+)\]$", body)
        if not (m and isinstance(N.get(m.group(1)), list)):
            sys.exit(f"unknown label: {body}")
        v = N[m.group(1)][int(m.group(2))]
    used.append((body, v))
    return fmt(v, dp)


src = open(os.path.join(H, "paper_src.md"), encoding="utf-8").read()
out_lines, trace = [], []
for i, line in enumerate(src.split("\n"), 1):
    used.clear()
    out_lines.append(re.sub(r"\{\{(.+?)\}\}", sub, line))
    trace += [(lab, val, len(out_lines)) for lab, val in used]
open(os.path.join(H, "paper.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out_lines))
with open(os.path.join(H, "trace.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("| label | value | paper.md line |\n|---|---|---|\n")
    for lab, val, ln in trace:
        f.write(f"| `{lab}` | {val} | {ln} |\n")
print(f"rendered; {len(trace)} traced values")
