# 141-bus, 92 days, one-step filter

days with a clairvoyant value: 92/92; bound mean 37,082

| method | cost EUR/day | gap to bound % | violating steps % | fallback steps % |
|---|---|---|---|---|
| rule | 44,549 | 20.13 | 0.770 | 3.351 |
| myopic | 40,320 | 8.73 | 3.034 | 4.303 |
| mpc8 | 38,817 | 4.68 | 0.815 | 2.219 |
| gat | 39,609 | 6.81 | 1.159 | 1.576 |
| mlp | 40,087 | 8.10 | 0.996 | 1.667 |

| A - B | mean EUR/day | 95 % CI |
|---|---|---|
| gat - mpc8 | +793 | [+713, +871] |
| gat - myopic | -711 | [-818, -608] |
| gat - mlp | -478 | [-564, -396] |
