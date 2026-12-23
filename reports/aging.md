# Does the model get worse with age?

## Share of frauds caught (5% false alarms), models trained on one month each

| trained_on | in_month_1 | in_month_2 | in_month_3 | in_month_4 | in_month_5 |
|---|---|---|---|---|---|
| month 0 | 0.5317 | 0.5184 | 0.5661 | 0.5406 | 0.5266 |
| month 1 |  | 0.5100 | 0.5603 | 0.5434 | 0.5216 |
| month 2 |  |  | 0.5625 | 0.5468 | 0.5131 |
| month 3 |  |  |  | 0.5441 | 0.5181 |
| month 4 |  |  |  |  | 0.5223 |

## The oldest model against the freshest, same amount of data

| month | months_older | old | fresh | gain_of_fresh | low | high |
|---|---|---|---|---|---|---|
| 2 | 1 | 0.5184 | 0.5100 | -0.0083 | -0.0284 | 0.0117 |
| 3 | 2 | 0.5661 | 0.5625 | -0.0036 | -0.0223 | 0.0144 |
| 4 | 3 | 0.5406 | 0.5441 | 0.0034 | -0.0158 | 0.0213 |
| 5 | 4 | 0.5266 | 0.5223 | -0.0043 | -0.0220 | 0.0099 |

## Four strategies, months 3-5 together (one missed fraud = 20 honest customers)

| strategy | cost_per_1000 | saving | low | high |
|---|---|---|---|---|
| never retrain | 150.6069 | 0.0000 | 0.0000 | 0.0000 |
| retrain, latest month only | 150.4284 | 0.1784 | -2.3488 | 2.7056 |
| retrain, all known months | 146.2470 | 4.3598 | 2.3520 | 6.3677 |
| retrain, if answers came at once | 144.0231 | 6.5837 | 4.5036 | 8.6639 |

## Month by month

| strategy | month | tpr_at_5fpr | cost_per_1000 | expected_frauds | real_frauds | expected_by_real |
|---|---|---|---|---|---|---|
| never retrain | 3 | 0.5661 | 137.4357 | 2663.2774 | 1392 | 1.9133 |
| never retrain | 4 | 0.5406 | 156.3070 | 2381.5828 | 1452 | 1.6402 |
| never retrain | 5 | 0.5266 | 161.1676 | 1672.4478 | 1411 | 1.1853 |
| retrain, latest month only | 3 | 0.5603 | 130.5586 | 2094.7573 | 1392 | 1.5049 |
| retrain, latest month only | 4 | 0.5468 | 153.2919 | 1758.4797 | 1452 | 1.2111 |
| retrain, latest month only | 5 | 0.5181 | 172.4982 | 846.7788 | 1411 | 0.6001 |
| retrain, all known months | 3 | 0.5826 | 131.3537 | 2392.8824 | 1392 | 1.7190 |
| retrain, all known months | 4 | 0.5702 | 150.1124 | 1994.5257 | 1452 | 1.3736 |
| retrain, all known months | 5 | 0.5294 | 160.9497 | 1152.2852 | 1411 | 0.8166 |
| retrain, if answers came at once | 3 | 0.5869 | 128.9421 | 2228.4030 | 1392 | 1.6009 |
| retrain, if answers came at once | 4 | 0.5682 | 147.3087 | 1659.7475 | 1452 | 1.1431 |
| retrain, if answers came at once | 5 | 0.5393 | 159.5837 | 1103.9291 | 1411 | 0.7824 |
