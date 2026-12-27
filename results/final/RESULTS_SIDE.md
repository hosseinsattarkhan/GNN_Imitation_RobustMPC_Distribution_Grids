# Filter ablation and zero-shot transfer (E-032), 92 days

| setting | cost EUR/day | minus native | violating steps % | fallback steps |
|---|---|---|---|---|
| ieee33 proposed filter | 6,694 |  | 0.000 | 0.0 |
| ieee33 network-only projection then clipping | 6,687 | -7 | 0.000 | 0.0 |
| ieee33 device clipping only | 6,616 | -78 | 0.670 | 0.0 |
| ieee33 policy trained on ieee69 | 6,751 | +57 | 0.000 | 0.0 |
| ieee69 proposed filter | 6,334 |  | 0.000 | 0.8 |
| ieee69 network-only projection then clipping | 6,302 | -33 | 0.326 | 0.0 |
| ieee69 device clipping only | 6,100 | -235 | 7.120 | 0.0 |
| ieee69 policy trained on ieee33 | 7,207 | +873 | 0.000 | 1.6 |
