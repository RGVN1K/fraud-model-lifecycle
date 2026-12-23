# Do the alarms ring at the right time?

## Real months: what the alarms say and what was really wrong

| month | most_changed_column | input_psi | score_psi | stopped | stopped_change | input_alarm | score_alarm | stopped_alarm | expected_by_real | fresh_model_gain | low | high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | proposed_credit_limit | 0.0776 | 0.0031 | 0.0462 | 0.0100 | False | False | False | 1.4239 | -0.0083 | -0.0284 | 0.0117 |
| 3 | credit_risk_score | 0.3860 | 0.0240 | 0.0763 | 0.6661 | True | False | True | 1.9133 | -0.0036 | -0.0223 | 0.0144 |
| 4 | credit_risk_score | 0.3312 | 0.0326 | 0.0827 | 0.8059 | True | False | True | 1.6402 | 0.0034 | -0.0158 | 0.0213 |
| 5 | credit_risk_score | 0.4543 | 0.0047 | 0.0544 | 0.1880 | True | False | False | 1.1853 | -0.0043 | -0.0220 | 0.0099 |

## Columns the model does not use, month 1 to month 5

| column | psi |
|---|---|
| velocity_4w | 5.2599 |
| velocity_24h | 1.1653 |
| velocity_6h | 0.5503 |

## When the stopped alarm rings: keep the share of stopped applicants fixed

| month | stopped_by_probability | stopped_by_share | cost_by_probability | cost_by_share | saving | low | high |
|---|---|---|---|---|---|---|---|
| 2 | 0.0462 | 0.0458 | 131.1515 | 130.6989 | 0.4526 | 0.3400 | 0.5653 |
| 3 | 0.0763 | 0.0458 | 137.4357 | 128.5180 | 8.9177 | 5.5707 | 12.2647 |
| 4 | 0.0827 | 0.0458 | 156.3070 | 155.1166 | 1.1904 | -3.4474 | 5.8282 |
| 5 | 0.0544 | 0.0458 | 161.1676 | 161.1927 | -0.0251 | -2.3814 | 2.3311 |

## Faults we built into month 5: alarms without answers

| what_happened | most_changed_column | input_psi | score_psi | stopped | stopped_change | input_alarm | score_alarm | stopped_alarm | tpr_at_5fpr | caught | honest_stopped | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nothing (the real month 5) | name_email_similarity | 0.0794 | 0.0193 | 0.0357 | -0.3560 | False | False | True | 0.5294 | 0.4479 | 0.0307 | 160.9497 |
| broken column | phone_home_valid | 3.5221 | 0.0572 | 0.0501 | -0.0949 | True | False | False | 0.5245 | 0.5032 | 0.0447 | 161.6872 |
| harmless campaign | name_email_similarity | 0.0767 | 0.0344 | 0.0309 | -0.4416 | False | False | True | 0.5263 | 0.4254 | 0.0268 | 146.7244 |
| new fraud tactic | name_email_similarity | 0.0792 | 0.0228 | 0.0331 | -0.4034 | False | False | True | 0.2842 | 0.2261 | 0.0307 | 213.4123 |

## The same faults once the answers have arrived

| what_happened | caught_month_4 | caught_month_5 | change | low | high | chance_alarm | ranking_change | ranking_alarm |
|---|---|---|---|---|---|---|---|---|
| nothing (the real month 5) | 0.5675 | 0.4479 | -0.1196 | -0.1560 | -0.0832 | True | -0.0388 | False |
| broken column | 0.5675 | 0.5032 | -0.0643 | -0.1008 | -0.0278 | True | -0.0437 | False |
| harmless campaign | 0.5675 | 0.4254 | -0.1421 | -0.1772 | -0.1069 | True | -0.0419 | False |
| new fraud tactic | 0.5675 | 0.2261 | -0.3414 | -0.3750 | -0.3079 | True | -0.2840 | True |
