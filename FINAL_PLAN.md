# Final exam: rules written before months 6 and 7 were opened

Everything so far was built and chosen on months 0-5. Months 6 and 7 were locked. This page fixes what will be measured and what counts as right or wrong. It is committed before the exam, and `lifecycle/final_exam.py` refuses to run if it is not, or if the exam has already been taken.

## What is tested

- **Model:** gradient boosting with the settings in `lifecycle/boosting.py`, without the customer's age and without the three application-speed columns.
- **Training:** answers arrive one month late, so month 6 is predicted from months 0-4 and month 7 from months 0-5.
- **Decision:** one missed fraud counts as 20 honest customers stopped. Everybody with a risk above 1/21 is stopped.

## Expectations

| # | Expectation | Counts as right if |
|---|---|---|
| 1 | Boosting beats logistic regression | the 95% interval of the gain is above zero in both months |
| 2 | The ranking does not age | a model trained on month 0 alone is at most 3 points behind one trained on the newest known month alone, in both months |
| 3 | Retraining on all known months saves cost | the 95% interval of the saving is above zero, both months together |
| 4 | Honest customers aged 50 and older are still stopped more often | at least twice as often, both months together |

The program was rehearsed on months 4 and 5 before this page was committed. There, expectations 2, 3 and 4 were right and expectation 1 was not: in month 5 the gain was 1.6 points with an interval from -0.3 to +3.3. The rule was not made easier because of that.

Reported without an expectation: stopping the riskiest 5% of applicants instead of using the probability, and expected against real frauds.

## Guesses for the share of frauds caught at 5% false alarms

- Bartu: above 59%, higher than in any month so far
- Claude: about 54%, close to months 4 and 5

Whatever comes out is published, also if an expectation turns out wrong.
