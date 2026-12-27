# Full test year 2023 (E-031)

## ieee33

Clairvoyant: linear bound 6,121.3, plan on AC 6,422.4 EUR/day, AC violating steps 0.

| method | cost EUR/day | gap to plan % | gap to bound % | violating steps % | fallback steps | latency ms | seed range |
|---|---|---|---|---|---|---|---|
| rule | 8,251.4 | 28.48 | 34.80 | 0.000 | 0.0 | 0.2 |  |
| myopic | 6,694.9 | 4.24 | 9.37 | 0.000 | 0.0 | 31.2 |  |
| mpc8 | 6,396.4 | -0.40 | 4.49 | 0.000 | 0.0 | 179.7 |  |
| gat | 6,585.5 | 2.54 | 7.58 | 0.000 | 0.0 | 1.6 | 6,545-6,621 |
| mlp | 6,589.9 | 2.61 | 7.65 | 0.000 | 0.0 | 0.3 | 6,552-6,606 |

| A - B | mean EUR/day | 95 % CI | Wilcoxon p |
|---|---|---|---|
| gat - mpc8 | +189.1 | [+171.2, +207.7] | 1.4e-61 |
| gat - myopic | -109.4 | [-128.8, -89.9] | 2.2e-36 |
| gat - rule | -1665.9 | [-1761.7, -1563.5] | 1.5e-61 |
| gat - mlp | -4.4 | [-15.6, +5.2] | 0.75 |
| mlp - myopic | -105.0 | [-125.7, -83.3] | 2.2e-33 |
| myopic - mpc8 | +298.5 | [+281.8, +315.7] | 1.4e-61 |

## ieee69

Clairvoyant: linear bound 5,518.3, plan on AC 5,933.8 EUR/day, AC violating steps 0.

| method | cost EUR/day | gap to plan % | gap to bound % | violating steps % | fallback steps | latency ms | seed range |
|---|---|---|---|---|---|---|---|
| rule | 8,204.1 | 38.26 | 48.67 | 0.011 | 34.0 | 0.3 |  |
| myopic | 6,188.7 | 4.29 | 12.15 | 0.023 | 45.0 | 45.1 |  |
| mpc8 | 5,882.6 | -0.86 | 6.60 | 0.000 | 3.0 | 305.7 |  |
| gat | 6,175.7 | 4.08 | 11.91 | 0.002 | 5.0 | 2.7 | 6,156-6,190 |
| mlp | 6,249.5 | 5.32 | 13.25 | 0.000 | 4.0 | 0.7 | 6,213-6,311 |

| A - B | mean EUR/day | 95 % CI | Wilcoxon p |
|---|---|---|---|
| gat - mpc8 | +293.1 | [+266.4, +322.5] | 1.4e-61 |
| gat - myopic | -12.9 | [-43.0, +20.0] | 1e-05 |
| gat - rule | -2028.3 | [-2152.4, -1895.6] | 1.4e-61 |
| gat - mlp | -73.8 | [-98.7, -51.5] | 1.8e-21 |
| mlp - myopic | +60.9 | [+12.9, +114.6] | 0.93 |
| myopic - mpc8 | +306.1 | [+291.3, +320.9] | 1.4e-61 |
