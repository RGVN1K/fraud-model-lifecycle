# Gradient boosting (each month predicted from all earlier months)

## Against logistic regression

| month | used_for | logistic | boosting | low | high | gain | gain_low | gain_high |
|---|---|---|---|---|---|---|---|---|
| 3 | tuning | 0.5352 | 0.5833 | 0.5595 | 0.6121 | 0.0481 | 0.0308 | 0.0690 |
| 4 | tuning | 0.5337 | 0.5833 | 0.5578 | 0.6068 | 0.0496 | 0.0282 | 0.0675 |
| 5 | check | 0.5096 | 0.5443 | 0.5230 | 0.5684 | 0.0347 | 0.0184 | 0.0496 |

## Without the calendar columns

| month | all_columns | without_calendar | gain | low | high |
|---|---|---|---|---|---|
| 3 | 0.5833 | 0.5855 | 0.0022 | -0.0086 | 0.0115 |
| 4 | 0.5833 | 0.5764 | -0.0069 | -0.0158 | 0.0028 |
| 5 | 0.5443 | 0.5443 | 0.0000 | -0.0114 | 0.0099 |

## Past months only, or rows mixed from all months?

| month | past_only | mixed | gain | low | high |
|---|---|---|---|---|---|
| 3 | 0.5704 | 0.5747 | 0.0043 | -0.0158 | 0.0244 |
| 4 | 0.6006 | 0.5854 | -0.0152 | -0.0317 | 0.0042 |
| 5 | 0.5184 | 0.5297 | 0.0113 | -0.0029 | 0.0255 |

## Are the probabilities true? (month 5)

| model | predicted_average | real_average | expected_frauds | real_frauds | calibration_error | tpr_at_5fpr |
|---|---|---|---|---|---|---|
| raw | 0.0087 | 0.0118 | 1034.7967 | 1411 | 0.0036 | 0.5443 |
| corrected | 0.0086 | 0.0118 | 1020.8326 | 1411 | 0.0033 | 0.5396 |

## Raw model by risk group (month 5)

| group | applicants | predicted | real |
|---|---|---|---|
| 1 | 11933 | 0.0004 | 0.0002 |
| 2 | 11932 | 0.0008 | 0.0001 |
| 3 | 11932 | 0.0012 | 0.0008 |
| 4 | 11932 | 0.0016 | 0.0011 |
| 5 | 11933 | 0.0022 | 0.0020 |
| 6 | 11932 | 0.0030 | 0.0030 |
| 7 | 11932 | 0.0042 | 0.0052 |
| 8 | 11932 | 0.0063 | 0.0081 |
| 9 | 11932 | 0.0113 | 0.0198 |
| 10 | 11933 | 0.0557 | 0.0780 |
