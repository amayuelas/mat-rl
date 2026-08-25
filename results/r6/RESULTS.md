### Held-out judges (orb-mpa / eqv3), n=800 per cell

| Track | Metric | SFT | RL | Change |
|---|---|---|---|---|
| ID (MP-20) | S.U.N. rate | 0.100 / 0.100 | 0.165 / 0.158 | **+65% / +57%** |
| ID (MP-20) | Stable /800 | 279 / 299 | 283 / 280 | **+1% / −6%** |
| ID (MP-20) | Unique /800 | 96 / 95 | 148 / 145 | **+54% / +53%** |
| ID (MP-20) | S∩U∩N /800 | 80 / 80 | 132 / 126 | **+65% / +57%** |
| OOD (WBM) | S.U.N. rate | 0.100 / 0.084 | 0.121 / 0.113 | **+21% / +34%** |
| OOD (WBM) | Stable /800 | 227 / 234 | 245 / 246 | **+8% / +5%** |
| OOD (WBM) | Unique /800 | 82 / 71 | 99 / 92 | **+21% / +30%** |
| OOD (WBM) | S∩U∩N /800 | 80 / 67 | 97 / 90 | **+21% / +34%** |
| Unconditional | S.U.N. rate | 0.100 / 0.116 | 0.090 / 0.116 | **−10% / 0%** |
| Unconditional | Stable /800 | 349 / 392 | 271 / 310 | **−22% / −21%** |
| Unconditional | Unique /800 | 99 / 116 | 81 / 104 | **−18% / −10%** |
| Unconditional | S∩U∩N /800 | 80 / 93 | 72 / 93 | **−10% / 0%** |
| Band-gap target | S.U.N. rate | 0.120 / 0.130 | 0.117 / 0.115 | **−2% / −12%** |
| Band-gap target | Stable /800 | 380 / 386 | 337 / 334 | **−11% / −13%** |
| Band-gap target | Unique /800 | 142 / 153 | 106 / 105 | **−25% / −31%** |
| Band-gap target | S∩U∩N /800 | 96 / 104 | 94 / 92 | **−2% / −12%** |
| Bulk-modulus target | S.U.N. rate | 0.168 / 0.191 | 0.209 / 0.228 | **+25% / +19%** |
| Bulk-modulus target | Stable /800 | 318 / 346 | 301 / 327 | **−5% / −5%** |
| Bulk-modulus target | Unique /800 | 174 / 195 | 184 / 204 | **+6% / +5%** |
| Bulk-modulus target | S∩U∩N /800 | 134 / 153 | 167 / 182 | **+25% / +19%** |

### Reward model (equflashv2 — what RL trained against), n=800

| Track | Metric | SFT | RL | Change |
|---|---|---|---|---|
| ID (MP-20) | Stability reward | 0.069 | 0.112 | **+63%** |
| ID (MP-20) | Validity | 0.931 | 0.985 | **+6%** |
| ID (MP-20) | Novelty | 0.895 | 0.981 | **+10%** |
| ID (MP-20) | Total reward | 2.294 | 2.601 | **+13%** |
| OOD (WBM) | Stability reward | 0.073 | 0.126 | **+74%** |
| OOD (WBM) | Validity | 0.943 | 0.990 | **+5%** |
| OOD (WBM) | Novelty | 0.935 | 0.990 | **+6%** |
| OOD (WBM) | Total reward | 2.324 | 2.646 | **+14%** |
| Unconditional | Stability reward | 0.188 | 0.223 | **+19%** |
| Unconditional | Validity | 0.980 | 0.980 | **0%** |
| Unconditional | Novelty | 0.892 | 0.947 | **+6%** |
| Unconditional | Total reward | 2.913 | 3.068 | **+5%** |
| Band-gap target | Stability reward | 0.179 | 0.287 | **+60%** |
| Band-gap target | Validity | 0.969 | 0.988 | **+2%** |
| Band-gap target | Novelty | 0.863 | 0.973 | **+13%** |
| Band-gap target | Total reward | 2.937 | 3.425 | **+17%** |
| Bulk-modulus target | Stability reward | 0.189 | 0.263 | **+39%** |
| Bulk-modulus target | Validity | 0.971 | 0.984 | **+1%** |
| Bulk-modulus target | Novelty | 0.888 | 0.959 | **+8%** |
| Bulk-modulus target | Total reward | 3.081 | 3.417 | **+11%** |

### Property targeting (self-judged — no held-out predictor exists), n=800

| Target | Metric | SFT | RL | Change |
|---|---|---|---|---|
| Band gap (±0.2 eV) | Hit@tol (base rate 2.7%) | 0.116 | 0.089 | **−24%** |
| Band gap (±0.2 eV) | Lift over base rate | 4.31 | 3.29 | **−24%** |
| Band gap (±0.2 eV) | Tool calls / rollout | 1.04 | 1.65 | **+59%** |
| Bulk modulus (±10%) | Hit@tol (base rate 8.9%) | 0.186 | 0.186 | **0%** |
| Bulk modulus (±10%) | Lift over base rate | 2.09 | 2.09 | **0%** |
| Bulk modulus (±10%) | Tool calls / rollout | 1.19 | 1.46 | **+22%** |
