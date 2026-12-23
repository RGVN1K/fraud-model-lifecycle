# Baselines (months 3-5, each trained on all earlier months)

## Average of the test months

| model | tpr_at_5fpr | auc | avg_precision |
|---|---|---|---|
| bank score | 0.2167 | 0.6846 | 0.0301 |
| two-way table | 0.3160 | 0.8012 | 0.0440 |
| logistic regression | 0.5262 | 0.8950 | 0.1477 |

## Per test month

| model | month | tpr_at_5fpr | low | high | auc | avg_precision |
|---|---|---|---|---|---|---|
| bank score | 3 | 0.2329 | 0.2129 | 0.2550 | 0.7063 | 0.0269 |
| bank score | 4 | 0.2202 | 0.1962 | 0.2422 | 0.6884 | 0.0319 |
| bank score | 5 | 0.1971 | 0.1768 | 0.2182 | 0.6592 | 0.0315 |
| logistic regression | 3 | 0.5352 | 0.5100 | 0.5604 | 0.9036 | 0.1373 |
| logistic regression | 4 | 0.5337 | 0.5103 | 0.5572 | 0.8987 | 0.1481 |
| logistic regression | 5 | 0.5096 | 0.4869 | 0.5288 | 0.8828 | 0.1578 |
| two-way table | 3 | 0.3160 | 0.2963 | 0.3374 | 0.8080 | 0.0385 |
| two-way table | 4 | 0.2873 | 0.2721 | 0.3063 | 0.8109 | 0.0451 |
| two-way table | 5 | 0.3447 | 0.3211 | 0.3674 | 0.7847 | 0.0483 |

## Past months only, or rows mixed from all months?

| month | past_only | mixed | gain | low | high |
|---|---|---|---|---|---|
| 3 | 0.5417 | 0.5560 | 0.0144 | 0.0000 | 0.0330 |
| 4 | 0.5275 | 0.5344 | 0.0069 | -0.0042 | 0.0152 |
| 5 | 0.5000 | 0.5028 | 0.0028 | -0.0028 | 0.0099 |
