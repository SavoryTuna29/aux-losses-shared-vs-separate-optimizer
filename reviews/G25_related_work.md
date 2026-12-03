# G25 related-work check for paper 8 (C5 + C5b + C5c), 2026-12-02

Queries were run by the Applied session itself, using alphaXiv paper search (embedding search) plus full-text reads.

| # | Query | Top hits read |
|---|---|---|
| 1 | Self-predictive / latent-prediction auxiliary losses (SPR, JEPA, world model, reward prediction) in RL: when they help or hurt OOD generalisation, representation collapse, separate vs shared optimiser | 2406.17718, 2402.07102, 2206.05266, 2102.13089, 2210.06041, 1612.07307, 2608.05720, 2610.00727 |
| 2 | (prereg C5, same day) Predictive objectives and exogenous control-relevant features; variance terms; JEPA vs RSSM | 2606.30068, 2611.34830, 2602.19373, 2610.32630 |

## Full text read
- **2606.30068** (Pendharkar 2026), "Predictive objectives discard exogenous control-relevant features".
  - Reward-free JEPA-style objectives leave an unpredictable but reward-relevant feature at chance (probe about 0.51) without collapsing.
  - Reward grounding retains the feature.
  - **Their setting:** representations trained by the auxiliary objective alone, then frozen and probed. No RL gradient reaches the encoder.
  - **Our setting:** every auxiliary is trained jointly with PPO, so the policy and value gradients keep reward-relevant features in the shared encoder and GRU. That is consistent with our probe staying at ceiling in every shared-optimizer arm.
- **2406.17718** (Voelcker et al., RLC 2024), "When does self-prediction help?".
  - Distinguishes the auxiliary-task setup (aux + TD gradients both reach the encoder) from the stand-alone setup.
  - Latent self-prediction is a good auxiliary but a poor stand-alone feature learner.
  - On MinAtar, "using an auxiliary loss performs no worse (and often better) than vanilla DQN". Effects vary by environment.
- **2402.07102** (Kwon et al.), "Future prediction in POMDPs".
  - Decoupling representation learning from RL (gradient blocked) helps in long-memory tasks.
  - It slightly underperforms end-to-end training when short-term memory suffices.
  - The representation-to-RL update ratio matters (0.03:1 was used in one task).
  - **Contrast:** their decoupled representation is not also trained by RL, whereas in r11 #5 the separate aux optimizer updates the *same* encoder/GRU the policy uses, with extra full-learning-rate steps.

## Known from the literature, cited without re-reading today
- SPR (Schwarzer et al. 2021).
- Stooke et al. 2021, decoupling representation learning from RL.
- Jaderberg et al. 2017, UNREAL auxiliary tasks.
- DreamerV3 (Hafner et al. 2023).
- VICReg (Bardes et al. 2022).

## Verdict: partially novel; a small, controlled negative result
- That auxiliary losses often give no gain on some tasks is not new: see 2406.17718's MinAtar mix, and 2206.05266.
- What we did not find in prior work:
  - The same JEPA auxiliary, on the same recurrent agent, flips from total OOD collapse (own optimizer, extra steps) to no effect (shared loss) across a 100× weight range.
  - Matched variance-, reward-grounded and generative (RSSM-style) auxiliaries, all scored on OOD inference of a hidden system type.
- 2606.30068's failure mode does not appear here. The likely reason is that the RL gradient grounds the shared representation, which is a testable difference in setting rather than a contradiction.

## Update 2026-12-03 (after C5d and red team 2)
- **The weight range is now 0.01 to 100 for shared JEPA.** At w ≤ 1 there is no detectable effect.
- **At w = 10 there is a small cost** (−0.02, robust). w = 100 is borderline (bootstrap-seed dependent). Neither collapses.
- **The earlier verdict should be read accordingly:** "no effect across a 100× range" holds only for w = 0.01–1.
- **Kwon et al. (2402.07102)**, re-read 2026-12-03: they decouple representation learning (DRL²) and do vary the update ratio. In Delayed Catch, 0.03:1 (prediction to RL) works best. The paper cites exactly that.
