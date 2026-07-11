| model | mae | rmse | mape | pinball_q10 | pinball_q50 | pinball_q90 | pi_coverage | crps | train_time_sec_total | train_time_sec_mean | deploy_complexity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM-quantile | 968.7 | 1250.1 | 1.9 | 215.9 | 484.4 | 222.6 | 70.3% | 562.9 | 6.8 | 0.9 | Low (CPU, single binary) |
| DeepAR | 4238.4 | 4880.1 | 8.2 | 1883.5 | 2119.2 | 775.3 | 41.1% | 2758.9 | 8518.0 | 1064.7 | Medium (PyTorch + GluonTS) |
| N-HiTS | 3723.3 | 4265.6 | 7.1 | 997.2 | 1861.7 | 984.4 | 52.1% | 2282.0 | 9468.8 | 1183.6 | Medium (PyTorch + Darts) |
| N-BEATS (point) | 3930.6 | 4371.8 | 7.6 | 2379.7 | 1965.3 | 1550.8 | 0.0% | 3144.5 | 6566.7 | 820.8 | Medium (PyTorch + Darts; reference only) |
