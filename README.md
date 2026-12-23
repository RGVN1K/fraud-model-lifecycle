# Fraud model lifecycle

[![tests](https://github.com/RGVN1K/fraud-model-lifecycle/actions/workflows/tests.yml/badge.svg)](https://github.com/RGVN1K/fraud-model-lifecycle/actions/workflows/tests.yml)

**What happens to a fraud model after it goes live?** This project trains a model on one million bank account applications, then follows it month by month: when does it get worse, would anybody notice, and does retraining help?

## Short answer

- **The ranking did not age, the probabilities did.** A model trained on the first month alone sorted applicants about as well five months later as a fresh one. But it expected up to 1.9 times the real number of frauds.
- **Retraining helps only together with a new decision limit.** In the final exam the retrained model saved nothing with a fixed limit. With the same number of people stopped it caught 81 more frauds.
- **Alarms that need no answers can miss the worst case.** When we made half of the fraudsters imitate honest customers, no such alarm could tell the month from a normal one, while the share of frauds caught fell from 45% to 23%.
- **Hiding the customer's age did not make the model fair.** Honest people aged 50 and older were still stopped 2.6 times as often as younger ones.

## Final exam

Months 6 and 7 stayed locked until the model, the rules and four expectations were [written down and committed](FINAL_PLAN.md). The exam was taken once.

| Expectation | Result | |
|---|---|---|
| Gradient boosting beats logistic regression | +2.3 points in month 6 (0.8 to 3.7), +5.1 in month 7 (3.1 to 6.9) | right |
| The ranking does not age | a model of month 0 is at most 1.2 points behind a fresh one of the same size | right |
| Retraining on all known months saves cost | 0.1%, not distinguishable from zero | **wrong** |
| Honest customers aged 50 and older are stopped at least twice as often | 2.6 times | right |

The model caught 52.3% of the frauds in month 6 and 58.1% in month 7, with 5% false alarms.

**Why the third expectation was wrong** (analysis after the exam): the retrained model ranks applicants better, but it understated the risk and expected only 73% of the real frauds. A fixed probability limit therefore stopped too few people and wasted the gain. When both models stop the riskiest 5% instead, retraining catches 81 more frauds with the same number of people stopped and saves 4.5% (interval of the saving above zero). Lesson: a retrained model needs a new decision rule too. This would have to be confirmed on new months.

## How it was built

Months 0-5 only. Every month is predicted from earlier months, never from a random split. "Caught" means the share of frauds caught when 5% of honest applicants are stopped by mistake.

| Step | Question | Finding |
|---|---|---|
| [Exploration](reports/explore.md) | What is in the data? | "Unknown" is a signal: fraud is 4.7 times as common where the time at the previous address is missing |
| [Baselines](reports/baselines.md) | What has to be beaten? | Logistic regression catches 51-54%. Accuracy would prefer a model that stops nobody (98.8% right) |
| [Boosting](reports/boosting.md) | Is a stronger model better? | 54.4% against 51.0% in month 5 (+1.8 to +5.0 points); large trees were worse |
| [Threshold](reports/threshold.md) | Whom to stop? | It depends on the cost ratio. If a missed fraud is worth 5 honest customers, the usual 5% rule is worse than doing nothing |
| [Fairness](reports/fairness.md) | Who pays for the mistakes? | Equal false alarms for all ages cost about 5% more, and then a stop is no longer equally justified |
| [Aging](reports/aging.md) | Does the model get worse? | Not its ranking. More data helped, newer data alone did not |
| [Monitoring](reports/monitoring.md) | Would anybody notice? | The usual limit for score drift (PSI 0.1) never rang; the share of stopped people did |

![Honest customers stopped per fraud caught, for each further 1% of applicants: about 2 in the first slice, 20 in the fifth](reports/slices.png)

One assumption runs through the results: a missed fraud is worth 20 honest customers stopped. The data has no amounts of money, so [the threshold step](reports/threshold.md) shows ratios from 5 to 100.

## Web service

```bash
python -m lifecycle.release    # trains the live model and sets its limit
uvicorn api:app                # then open http://127.0.0.1:8000/docs
```

`POST /decide` takes one application and returns `accept` or `review`, the score and the strongest reasons. It never says "refuse", because most people above the limit are honest. It does not accept the customer's age, it takes unknown values as `null`, and it reports categories it has never seen. `GET /monitoring` watches the share of reviews and rings when it changes by more than a quarter.

## Limits

- The data is synthetic and covers eight months. Real fraudsters adapt, so a real model may age faster. The method carries over, the numbers do not.
- In reality, nobody learns whether a stopped applicant was honest. Here every answer is known.
- The answers are assumed to arrive exactly one month late.
- I tried one setting of the boosting model by hand on month 5 before the tuning, so month 5 was not a perfectly clean check. Months 6 and 7 were.

## Data

[Bank Account Fraud](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) (Base variant), from [Jesus et al., NeurIPS 2022](https://arxiv.org/abs/2211.13358). One million bank account applications over eight months. The rows are synthetic: a generative model learned them from real, anonymized applications.

The data is licensed under CC BY-NC-ND 4.0 according to its [datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf), so it is not in this repository, and neither are samples of it. The authors also say that models trained on it should not be used for real decisions.

## Run it

```bash
pip install -r requirements.txt
python -m pytest               # random data, no download needed
# download Base.csv from Kaggle into data/raw/
python -m lifecycle.data       # check and convert the file
python -m lifecycle.explore    # each step writes its report into reports/
python -m lifecycle.baselines
python -m lifecycle.boosting   # the slowest one, 5-10 minutes
python -m lifecycle.threshold
python -m lifecycle.fairness
python -m lifecycle.aging
python -m lifecycle.monitoring
```

`python -m lifecycle.final_exam` refuses to run a second time. `--rehearsal` runs the same program on months 4 and 5.

The code is under the MIT license. The data is not, see above.
