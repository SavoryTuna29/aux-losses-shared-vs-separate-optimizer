# Auxiliary losses added to the PPO loss at weights up to 1 cause no detectable change in out-of-distribution reward in a recurrent agent; an earlier collapse came from a separate training protocol

Paper, data, code, preregistrations and reviews for a small reinforcement-learning study: four preregistered studies (C5, C5b, C5c and C5d) of auxiliary self-prediction losses in a recurrent PPO agent on a hidden-rule task. One earlier result (r11 #5) motivates them.

**Authors:** Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle).
**License:** CC BY 4.0 (`LICENSE`).
**Status:** AI-generated, preregistered (internally hash-logged), internally red-teamed twice, not peer-reviewed.
Anthropic was not involved in this work and does not endorse it; 'Claude' names the model used.

## Contents
- `paper.md` / `paper.pdf`: the paper.
- `trace.md`: every number in the paper, with its label and line.
- `repro/`:
  - `c5_numbers.py` computes every number from the per-seed files in `repro/runs/`.
  - `paper_c5/render.py` fills `paper_c5/paper_src.md` to give `paper.md`.
  - The frozen scorers are `score_c5b.py`, `score_c5c.py` and `score_c5d.py`.
  - The training and evaluation code is `train_c5.py`, `eval_c5.py`, `train_jepa.py` and `eval_jepa.py`.
  - `kaggle_c5/<phase>/` holds the exact Kaggle kernels, with `MANIFEST.json` hashes and run logs.
  - `extract_kernel_files.py` writes out the shared modules that are embedded in those kernels.
- `repro/runs/r11/`:
  - per-seed `eval.json` and `log.json` for every arm (`c5/arms*/`; `none` is the shared baseline);
  - the r11 #5 result files (`jepa/`).
- `prereg/`:
  - the preregistrations, with results appended after scoring, and their hash logs;
  - `pre_run/`: the texts as frozen, each hashing to the first entry of its log;
  - `kaggle_versions.txt`: kernel push times.
- `reviews/`:
  - the related-work check;
  - the two red-team reviews (draft 1 and the final draft), with our responses.
- `build/`: how the PDF was made.

## Reproduce the numbers (no GPU)
```
cd repro
python c5_numbers.py
python paper_c5/render.py
```
