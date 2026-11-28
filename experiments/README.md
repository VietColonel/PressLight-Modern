# 🔬 Ongoing Experiments & Future Improvements (`experiments/`)

This directory is dedicated to **our ongoing and upcoming research extensions** built on top of the verified PressLight baseline.

## Contents
- `reproduce_presslight_experiments.py` — Automated runner for the 5 benchmark suites defined in the KDD 2019 PressLight paper (Synthetic $1 \times 6$, Real-World New York $16 \times 1$, Ablation Study, Scalability, GreenWave).

## Planned Improvement Directions
1. **Temporal-Context PressLight (History Stacking & GRU):**
   - Preserve the max-pressure reward while feeding a short sequence of recent observations $H_t = [o_{t-h+1}, \ldots, o_t]$ ($h \in \{2, 4, 8\}$) into the DQN or a GRU encoder.
   - Hypothesis: Distinguishes growing vs. clearing queues that share identical instantaneous vehicle counts.
2. **Generalized Phase Pressure (G2P) on Real-World Corridors:**
   - Extend our `--g2p` implementation to the 16-intersection Manhattan avenues (especially high-saturation 8th and 10th Avenues) to evaluate whether truncated queue pressure further improves trip completion rates.
3. **Lightweight Neighbor Communication:**
   - Investigate attention-based message passing between adjacent intersections to mitigate upstream spillback under extreme demand.
