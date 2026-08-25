### Table 1 — S.U.N. rate, held-out judges

| | ID (MP-20) | OOD (WBM) | Uncond. | Band gap | Bulk mod. |
|---|---|---|---|---|---|
| **orb-mpa · SFT** | 0.100 | 0.100 | 0.100 | 0.120 | 0.168 |
| **orb-mpa · RL** | 0.165 | 0.121 | 0.090 | 0.117 | 0.209 |
| **orb-mpa · Change** | **+65%** | **+21%** | **-10%** | **-2%** | **+25%** |
| **eqv3 · SFT** | 0.100 | 0.084 | 0.116 | 0.130 | 0.191 |
| **eqv3 · RL** | 0.158 | 0.113 | 0.116 | 0.115 | 0.228 |
| **eqv3 · Change** | **+57%** | **+34%** | **0%** | **-12%** | **+19%** |

### Table 2 — S / U / N under orb-mpa (of 800)

| | ID (MP-20) | OOD (WBM) | Uncond. | Band gap | Bulk mod. |
|---|---|---|---|---|---|
| **Stable · SFT** | 279 | 227 | 349 | 380 | 318 |
| **Stable · RL** | 283 | 245 | 271 | 337 | 301 |
| **Stable · Change** | **+1%** | **+8%** | **-22%** | **-11%** | **-5%** |
| **Unique · SFT** | 96 | 82 | 99 | 142 | 174 |
| **Unique · RL** | 148 | 99 | 81 | 106 | 184 |
| **Unique · Change** | **+54%** | **+21%** | **-18%** | **-25%** | **+6%** |
| **Stable+Unique+Novel · SFT** | 80 | 80 | 80 | 96 | 134 |
| **Stable+Unique+Novel · RL** | 132 | 97 | 72 | 94 | 167 |
| **Stable+Unique+Novel · Change** | **+65%** | **+21%** | **-10%** | **-2%** | **+25%** |

### Table 3 — S / U / N under eqv3 (of 800)

| | ID (MP-20) | OOD (WBM) | Uncond. | Band gap | Bulk mod. |
|---|---|---|---|---|---|
| **Stable · SFT** | 299 | 234 | 392 | 386 | 346 |
| **Stable · RL** | 280 | 246 | 310 | 334 | 327 |
| **Stable · Change** | **-6%** | **+5%** | **-21%** | **-13%** | **-5%** |
| **Unique · SFT** | 95 | 71 | 116 | 153 | 195 |
| **Unique · RL** | 145 | 92 | 104 | 105 | 204 |
| **Unique · Change** | **+53%** | **+30%** | **-10%** | **-31%** | **+5%** |
| **Stable+Unique+Novel · SFT** | 80 | 67 | 93 | 104 | 153 |
| **Stable+Unique+Novel · RL** | 126 | 90 | 93 | 92 | 182 |
| **Stable+Unique+Novel · Change** | **+57%** | **+34%** | **0%** | **-12%** | **+19%** |

### Table 4 — Reward model (equflashv2 — what RL trained on)

| | ID (MP-20) | OOD (WBM) | Uncond. | Band gap | Bulk mod. |
|---|---|---|---|---|---|
| **Stability · SFT** | 0.069 | 0.073 | 0.188 | 0.179 | 0.189 |
| **Stability · RL** | 0.112 | 0.126 | 0.223 | 0.287 | 0.263 |
| **Stability · Change** | **+63%** | **+74%** | **+19%** | **+60%** | **+39%** |
| **Validity · SFT** | 0.931 | 0.943 | 0.980 | 0.969 | 0.971 |
| **Validity · RL** | 0.985 | 0.990 | 0.980 | 0.988 | 0.984 |
| **Validity · Change** | **+6%** | **+5%** | **0%** | **+2%** | **+1%** |
| **Novelty · SFT** | 0.895 | 0.935 | 0.892 | 0.863 | 0.888 |
| **Novelty · RL** | 0.981 | 0.990 | 0.947 | 0.973 | 0.959 |
| **Novelty · Change** | **+10%** | **+6%** | **+6%** | **+13%** | **+8%** |
| **Total reward · SFT** | 2.294 | 2.324 | 2.913 | 2.937 | 3.081 |
| **Total reward · RL** | 2.601 | 2.646 | 3.068 | 3.425 | 3.417 |
| **Total reward · Change** | **+13%** | **+14%** | **+5%** | **+17%** | **+11%** |

### Table 5 — Property targeting (self-judged)

| | Band gap (±0.2 eV) | Bulk modulus (±10%) |
|---|---|---|
| **Base rate** | 0.027 | 0.089 |
| **Hit@tol · SFT** | 0.116 | 0.186 |
| **Hit@tol · RL** | 0.089 | 0.186 |
| **Hit@tol · Change** | **-24%** | **0%** |
| **Lift · SFT** | 4.31 | 2.09 |
| **Lift · RL** | 3.29 | 2.09 |
| **Tool calls · SFT** | 1.04 | 1.19 |
| **Tool calls · RL** | 1.65 | 1.46 |
