# After the exam: why did retraining not pay?

Written after the result was known. An explanation, not a second exam.

## Two models, two ways to decide (months 6 and 7)

| model | decision | stopped | frauds_caught | expected_by_real | cost_per_1000 |
|---|---|---|---|---|---|
| never retrained | by probability | 12517 | 1563 | 1.0694 | 181.7171 |
| never retrained | riskiest 5% | 10252 | 1440 | 1.0694 | 183.2682 |
| retrained | by probability | 8093 | 1354 | 0.7313 | 181.5464 |
| retrained | riskiest 5% | 10252 | 1521 | 0.7313 | 174.9711 |

## What makes the difference?

| question | saving | low | high |
|---|---|---|---|
| does retraining pay, deciding by probability? | 0.1707 | -3.2306 | 3.5720 |
| does retraining pay, deciding riskiest 5%? | 8.2971 | 5.2806 | 11.3136 |
| does deciding by share pay, model never retrained? | -1.5511 | -3.7174 | 0.6151 |
| does deciding by share pay, model retrained? | 6.5753 | 4.0679 | 9.0826 |
