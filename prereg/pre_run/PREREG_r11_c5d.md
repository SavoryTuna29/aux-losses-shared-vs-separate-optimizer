# PREREG r11 C5d: shared-loss JEPA at large weights (paper 8, red team 1 issue 1). Written before any C5d training

## Why
Red team 1 noted that "shared at w ≤ 1 is inert, separate optimizer collapses" is confounded with auxiliary STRENGTH. Under its own Adam, the aux acts at full step size whatever w is. Under the shared loss, its pull on the trunk scales with w, and w ≤ 1 may simply be weak. C5d raises the shared weight to 10 and 100.

## Arms (train_c5.py as in C5c, default shared path; kind jepa; 10 seeds × 50M; Kaggle; kernel savorytuna/r11-c5d)
- **jepa_w10:** w 10.
- **jepa_w100:** w 100.
- The baseline is the C5 `none` arm. The embedded code is identical to C5c (MANIFEST diff).

## Scorer and decision
`score_c5d.py` (= eval_c5.score, FROZEN none + both arms). HURTS / NO CLEAR EFFECT / HELPS, with the C5 rules.
- **If jepa_w100 (or w10) HURTS with a policy collapse (OOD < 0.05 on most seeds):**
  - the paper states that a strong enough shared-loss aux also collapses the policy;
  - the separate-optimizer protocol is then one route to an over-strong aux, not a unique cause.
- **If both are NO CLEAR EFFECT:**
  - even a 100× shared weight does not reproduce the collapse;
  - the bundle (own Adam + extra epochs outside PPO's clipping) is the operative difference, with the strength confound bounded at 100×.

## Predictions (G24-shaded)
- jepa_w10 HURTS: 0.3.
- jepa_w100 HURTS: 0.55.
- jepa_w100 OOD reward < 0.05 on ≥ 5/10 seeds: 0.35.
