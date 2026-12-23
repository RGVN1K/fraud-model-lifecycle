# Final exam on months 6 and 7

Rules fixed in commit 511d58e, 2026-12-23, see FINAL_PLAN.md. Taken once.

## Were we right?

| expectation | measured | right |
|---|---|---|
| 1. boosting beats logistic regression | lowest gain_low 0.0076 | True |
| 2. the ranking does not age | month 0 at most 0.0124 behind | True |
| 3. retraining saves cost | 0.17 (-3.23 to 3.57) per 1,000 | False |
| 4. older honest customers are stopped more often | 2.62 times | True |

## Share of frauds caught at 5% false alarms

| month | frauds | boosting | low | high | logistic | gain | gain_low | gain_high | month_0_only | newest_month_only | expected_by_real |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1450 | 0.5228 | 0.5013 | 0.5462 | 0.5000 | 0.0228 | 0.0076 | 0.0372 | 0.5007 | 0.5131 | 0.7937 |
| 7 | 1428 | 0.5805 | 0.5539 | 0.6023 | 0.5294 | 0.0511 | 0.0308 | 0.0693 | 0.5546 | 0.5455 | 0.6680 |

## Decisions, both months together

| rule | stopped | frauds_caught | honest_stopped | cost_per_1000 | saving | low | high |
|---|---|---|---|---|---|---|---|
| never retrained | 12517 | 1563 | 10954 | 181.7171 | 0.0000 | 0.0000 | 0.0000 |
| retrained on all known months | 8093 | 1354 | 6739 | 181.5464 | 0.1707 | -3.2306 | 3.5720 |
| retrained, riskiest 5% stopped | 10252 | 1521 | 8731 | 174.9711 | 6.7460 | 3.6386 | 9.8534 |
| nobody stopped | 0 | 0 | 0 | 280.7654 | -99.0483 | -106.6617 | -91.4350 |

## False alarms by age, both months together

| group | applicants | fraud_rate | false_alarms | low | high | caught | fraud_among_stopped |
|---|---|---|---|---|---|---|---|
| 50 and older | 33779 | 0.0293 | 0.0691 | 0.0664 | 0.0719 | 0.5743 | 0.2004 |
| under 50 | 171232 | 0.0110 | 0.0264 | 0.0256 | 0.0272 | 0.4161 | 0.1495 |
