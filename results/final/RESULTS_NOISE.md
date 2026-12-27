# Forecast-error robustness (E-036), 92 days, no re-tuning

| feeder | method | errors | cost EUR/day | violating steps % | fallback steps % | lowest voltage |
|---|---|---|---|---|---|---|
| ieee33 | Rule | i.i.d. | 8,433 | 0.000 | 0.000 |  |
| ieee33 | Rule | correlated | 8,427 | 0.000 | 0.000 | 0.9519 |
| ieee33 | Rule | correlated, out of set | 8,421 | 1.268 | 0.000 | 0.9494 |
| ieee33 | Myopic | i.i.d. | 6,816 | 0.000 | 0.000 |  |
| ieee33 | Myopic | correlated | 6,826 | 0.000 | 0.000 | 0.9597 |
| ieee33 | Myopic | correlated, out of set | 6,836 | 1.359 | 0.000 | 0.9583 |
| ieee33 | MPC-8 | i.i.d. | 6,516 | 0.000 | 0.000 |  |
| ieee33 | MPC-8 | correlated | 6,527 | 0.000 | 0.000 | 0.9539 |
| ieee33 | MPC-8 | correlated, out of set | 6,539 | 1.223 | 0.000 | 0.9526 |
| ieee33 | GAT | i.i.d. | 6,694 | 0.000 | 0.000 |  |
| ieee33 | GAT | correlated | 6,688 | 0.000 | 0.000 | 0.9538 |
| ieee33 | GAT | correlated, out of set | 6,690 | 0.851 | 0.000 | 0.9521 |
| ieee33 | MLP | i.i.d. | 6,693 | 0.000 | 0.000 |  |
| ieee33 | MLP | correlated | 6,687 | 0.000 | 0.000 | 0.9567 |
| ieee33 | MLP | correlated, out of set | 6,691 | 0.906 | 0.000 | 0.9552 |
| ieee69 | Rule | i.i.d. | 8,462 | 0.000 | 0.226 |  |
| ieee69 | Rule | correlated | 8,464 | 0.000 | 0.226 | 0.9511 |
| ieee69 | Rule | correlated, out of set | 8,479 | 0.498 | 0.226 | 0.9482 |
| ieee69 | Myopic | i.i.d. | 6,349 | 0.000 | 0.362 |  |
| ieee69 | Myopic | correlated | 6,350 | 0.000 | 0.362 | 0.9514 |
| ieee69 | Myopic | correlated, out of set | 6,378 | 0.226 | 0.362 | 0.9500 |
| ieee69 | MPC-8 | i.i.d. | 6,042 | 0.000 | 0.000 |  |
| ieee69 | MPC-8 | correlated | 6,049 | 0.000 | 0.000 | 0.9525 |
| ieee69 | MPC-8 | correlated, out of set | 6,082 | 0.226 | 0.000 | 0.9502 |
| ieee69 | GAT | i.i.d. | 6,334 | 0.000 | 0.036 |  |
| ieee69 | GAT | correlated | 6,339 | 0.000 | 0.036 | 0.9526 |
| ieee69 | GAT | correlated, out of set | 6,364 | 0.399 | 0.036 | 0.9496 |
| ieee69 | MLP | i.i.d. | 6,429 | 0.000 | 0.036 |  |
| ieee69 | MLP | correlated | 6,434 | 0.000 | 0.036 | 0.9520 |
| ieee69 | MLP | correlated, out of set | 6,458 | 0.272 | 0.045 | 0.9488 |
