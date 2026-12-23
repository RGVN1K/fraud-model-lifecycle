# What the model looks at, and who pays for its mistakes

## What the model looks at

| column | average_push | lost_tpr |
|---|---|---|
| device_os | 0.3755 | 0.0687 |
| phone_home_valid | 0.3301 | 0.0489 |
| has_other_cards | 0.3182 | 0.0468 |
| prev_address_months_count | 0.2900 | 0.0213 |
| housing_status | 0.2807 | 0.0744 |
| keep_alive_session | 0.2320 | 0.0177 |
| name_email_similarity | 0.2249 | 0.0319 |
| current_address_months_count | 0.2205 | 0.0227 |
| income | 0.1906 | 0.0163 |
| email_is_free | 0.1793 | 0.0106 |

## One threshold, by age

| group | applicants | fraud_rate | false_alarms | low | high | caught | fraud_among_stopped |
|---|---|---|---|---|---|---|---|
| 10s | 2730 | 0.0029 | 0.0059 | 0.0030 | 0.0087 | 0.3750 | 0.1579 |
| 20s | 30471 | 0.0058 | 0.0092 | 0.0081 | 0.0103 | 0.2147 | 0.1199 |
| 30s | 34659 | 0.0099 | 0.0215 | 0.0199 | 0.0230 | 0.3837 | 0.1519 |
| 40s | 30738 | 0.0134 | 0.0340 | 0.0320 | 0.0361 | 0.3932 | 0.1357 |
| 50s | 15813 | 0.0192 | 0.0578 | 0.0542 | 0.0615 | 0.5809 | 0.1640 |
| 60s | 3833 | 0.0321 | 0.1086 | 0.0986 | 0.1186 | 0.7236 | 0.1809 |
| 70+ | 1079 | 0.0408 | 0.1382 | 0.1171 | 0.1592 | 0.6136 | 0.1588 |

## Three rules (month 5, one missed fraud = 20 honest customers)

| rule | false_alarms_50plus | false_alarms_under_50 | times_higher | frauds_caught | honest_stopped | cost_per_1000 | extra_cost | low | high |
|---|---|---|---|---|---|---|---|---|---|
| one threshold | 0.0712 | 0.0211 | 3.3708 | 627 | 3507 | 160.7988 | 0.0000 | 0.0000 | 0.0000 |
| model without age | 0.0549 | 0.0217 | 2.5300 | 610 | 3234 | 161.3603 | 0.5615 | -1.9106 | 3.0336 |
| threshold per group | 0.0250 | 0.0317 | 0.7893 | 585 | 3604 | 168.6515 | 7.8526 | 3.4340 | 12.2713 |

## Threshold per group, in detail

| group | applicants | fraud_rate | false_alarms | low | high | caught | fraud_among_stopped |
|---|---|---|---|---|---|---|---|
| 50 and older | 20725 | 0.0227 | 0.0250 | 0.0229 | 0.0272 | 0.3894 | 0.2652 |
| under 50 | 98598 | 0.0095 | 0.0317 | 0.0306 | 0.0328 | 0.4272 | 0.1149 |

## One threshold, in detail

| group | applicants | fraud_rate | false_alarms | low | high | caught | fraud_among_stopped |
|---|---|---|---|---|---|---|---|
| 50 and older | 20725 | 0.0227 | 0.0712 | 0.0677 | 0.0748 | 0.6213 | 0.1683 |
| under 50 | 98598 | 0.0095 | 0.0211 | 0.0202 | 0.0220 | 0.3560 | 0.1396 |
