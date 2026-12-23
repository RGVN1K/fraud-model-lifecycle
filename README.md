# Fraud model lifecycle

Work in progress. The question: **how fast does a model that catches fraudulent bank account applications get worse over time, and when is it worth retraining?**

## Plan

- [x] 1. Load and check the data
- [x] 2. Explore the data
- [x] 3. Simple baselines and an honest way to measure
- [x] 4. Gradient boosting, calibrated probabilities
- [x] 5. A decision threshold based on the cost of mistakes
- [x] 6. Explanations and fairness between age groups
- [x] 7. Months in production: never retrain, retrain on schedule, or retrain on an alarm
- [x] 8. Monitoring: does a drift alarm come before the score drops?
- [x] Final exam on months 6 and 7, with [rules fixed beforehand](FINAL_PLAN.md)
- [ ] 9. Web service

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

## Results on months 0-5

Share of frauds caught when 5% of honest applicants are stopped by mistake. Each month is predicted by a model trained on all earlier months.

| Model | Month 3 | Month 4 | Month 5 |
|---|---|---|---|
| Credit risk score alone | 23.3% | 22.0% | 19.7% |
| Fraud rate per housing status and operating system | 31.6% | 28.7% | 34.5% |
| Logistic regression | 53.5% | 53.4% | 51.0% |
| Gradient boosting (LightGBM) | **58.3%** | **58.3%** | **54.4%** |

The settings of the boosting model were chosen on months 3 and 4, so month 5 is the fairer comparison: +3.5 points over logistic regression, 95% interval +1.8 to +5.0.

- **Accuracy would mislead.** In month 5, a model that stops nobody is right 98.8% of the time. The logistic regression, which catches half of the frauds, is right 94.5% of the time.
- **Unknown values are a signal.** Fraud is 4.7 times as common where the time at the previous address is unknown (1.32% against 0.28%).
- **The application-speed columns work like a calendar.** They change most over time but say little about fraud. Without them the boosting model scores the same, so they are left out from here on.
- **The ranking holds up better than the probabilities.** In month 5 the model expected 1,035 frauds and 1,411 came. A correction learned on month 4 did not fix this.
- **The right threshold depends on what a missed fraud costs.** If it is worth 5 honest customers, stopping 5% of them is worse than stopping nobody. If it is worth 100, a threshold based on cost is 39% cheaper than the 5% rule (month 5). The data has no amounts of money, so results are given for ratios from 5 to 100.
- **The threshold learned on month 4 was too lenient in month 5** for every ratio, because the scores of that month understated the risk. At a ratio of 20 this cost only 2% extra.
- **With one threshold, honest people aged 50 and older are stopped 3.4 times as often** as younger ones (7.1% against 2.1%, month 5). Hiding the age from the model costs nothing measurable, but only lowers this to 2.5 times: other columns still carry it.
- **Equal false alarms have a price.** One threshold per age group removes the extra burden on older customers (2.5% against 3.2%), costs about 5% more, and then a stop is no longer equally justified: 27% of the stopped older people are frauds, 11% of the younger ones. Which of the two is fair is a decision for people, not for the model.
- **The ranking does not age, the probabilities do.** A model trained on month 0 alone is as good in month 5 as one trained on month 4 alone (52.7% against 52.2%, difference within noise). But the same probability means something else every month: without retraining, the model expected 1.9 times the real number of frauds in month 3 and 1.2 times in month 5.
- **Retraining pays because of more data, not because of newer data.** With answers arriving one month late, retraining on all known months saves 2.9% of the cost over months 3-5. Retraining on the latest month only saves nothing.
- **Alarms without answers see a broken form, but not a new kind of fraud.** We built faults into month 5. A broken column rang the input alarm at once. When half of the fraudsters copied honest applicants, every alarm looked the same as in the untouched month, while the share of frauds caught fell from 45% to 23%. Only the late answers show that.
- **The usual limit for score drift (PSI 0.1) never rang** in months 2-5, although the model expected up to 1.9 times the real number of frauds. The share of stopped applicants noticed it in months 3 and 4. Keeping that share fixed instead of retraining saved 6.5% in month 3 and made no measurable difference in months 4 and 5.
- **Mixing months in training did not clearly raise the score** of the logistic regression (+0.3 to +1.4 points, all three intervals reach zero). The boosting model shows no clear effect either. The split by time stays, because that is how the model would be used.

Details: [exploration](reports/explore.md), [baselines](reports/baselines.md), [settings tried](reports/tuning.md), [boosting](reports/boosting.md), [threshold](reports/threshold.md), [explanations and fairness](reports/fairness.md), [aging and retraining](reports/aging.md), [monitoring](reports/monitoring.md), [final exam](reports/final_exam.md), [after the exam](reports/after_exam.md).

## Data

[Bank Account Fraud](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) (Base variant), from [Jesus et al., NeurIPS 2022](https://arxiv.org/abs/2211.13358). One million bank account applications over eight months. The rows are synthetic: a generative model learned them from real, anonymized applications.

The data is licensed under CC BY-NC-ND 4.0 according to its [datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf), so it is not in this repository, and neither are samples of it. The authors also say that models trained on it should not be used for real decisions.

## Run it

```bash
pip install -r requirements.txt
# download Base.csv from Kaggle into data/raw/
python -m lifecycle.data       # check and convert the file
python -m lifecycle.explore    # writes reports/explore.md
python -m lifecycle.baselines  # writes reports/baselines.md, about a minute
python -m lifecycle.boosting   # writes reports/boosting.md, 5-10 minutes
python -m lifecycle.threshold  # writes reports/threshold.md, about a minute
python -m lifecycle.fairness   # writes reports/fairness.md, about two minutes
python -m lifecycle.aging      # writes reports/aging.md, about two minutes
python -m lifecycle.monitoring # writes reports/monitoring.md, about a minute
python -m lifecycle.final_exam --rehearsal
python -m pytest
```

Months 6 and 7 were used once, for the final exam. The program refuses to take it a second time.
