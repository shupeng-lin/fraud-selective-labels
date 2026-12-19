# Credit Card Fraud Detection under Extreme Class Imbalance & Selective Labels

[![Tests](https://github.com/shupeng-lin/fraud-selective-labels/actions/workflows/tests.yml/badge.svg)](https://github.com/shupeng-lin/fraud-selective-labels/actions/workflows/tests.yml)

Only 0.17% of the 275,663 de-duplicated transactions in this dataset are fraudulent. The project asks two questions a fraud team faces: which model and alert policy to use when frauds are this rare, and how to evaluate a new model fairly when an existing rule blocks transactions whose true labels are then never observed.

Why this dataset. The selective-labels question cannot be studied on real production data, because the labels of blocked transactions are exactly what is missing. This public dataset has a known label for every transaction, so a legacy blocking rule can be simulated and the true recall compared with what an approved-only evaluation would report. The goal is to test the evaluation method, not to build production features: the inputs are anonymised principal components (`V1` to `V28`), the data covers two days, and the "legacy rule" is a simple proxy built on a few of those components.

Key results:

- LightGBM raised test PR-AUC from 0.70 (logistic regression) to 0.82; the paired bootstrap 95% CI for the gain is 0.06 to 0.20.
- At a review cost of 5 per alert, the default 0.5 threshold cut total test cost (review fees plus missed fraud) by 70%, from 10,358 to 3,082. A threshold tuned on validation did worse on test.
- The model's probabilities were already close to calibrated, and Platt or isotonic calibration did not improve alert decisions. On a larger out-of-fold sample (220,530 transactions, 379 frauds), flagging a transaction when probability × amount ≥ review cost cut cost by a further 33% against the 0.5 threshold (95% CI 9% to 54%); its loss on the 94-fraud test set is consistent with chance.
- If a new model is meant to replace a legacy rule that blocks 58.6% of fraud, judging it only on approved transactions understates its recall by 15 percentage points (74% vs. a true 89%).
- Checking a random 5% of blocked transactions and weighting them by 1/0.05 brings that bias down to 0.3 points. Retraining on approved transactions alone lowers PR-AUC by 3.9 points.

![Selective-label recall bias and IPW recovery](reports/figures/selective_labels_bias_and_ipw.png)

Notebooks: [`fraud_detection.ipynb`](notebooks/fraud_detection.ipynb) (model comparison, cost-based alert policies, SHAP) and [`selective_labels_evaluation.ipynb`](notebooks/selective_labels_evaluation.ipynb) (selective-label bias, IPW correction, exploration cost, retraining).

## Part 1: Model comparison and alert policies

Test set: 55,133 transactions, 94 of them fraud. Model choices were made on a separate validation set; the test set was used once.

| Model | PR-AUC (95% CI) | ROC-AUC (95% CI) |
|---|---|---|
| Logistic regression (baseline) | 0.699 (0.606–0.791) | 0.973 (0.955–0.989) |
| LightGBM (gradient-boosted trees) | 0.824 (0.749–0.888) | 0.982 (0.967–0.993) |

Confidence intervals come from 1,000 stratified bootstrap resamples of the test set.

![Precision-recall and ROC curves](reports/figures/pr_roc_curves.png)

Alert policies (LightGBM; a review costs 5 units, a missed fraud loses its full amount):

| Policy | Alerts | Frauds caught | False alarms | Total cost (test) | Cost vs default (95% CI) |
|---|---|---|---|---|---|
| Flag nothing | 0 | 0 | 0 | 10,358 | — |
| Default threshold 0.5 | 71 | 67 | 4 | 3,082 | — |
| Threshold tuned on validation (0.005) | 253 | 81 | 172 | 3,948 | +865 (+726 to +1,002) |
| Amount-aware rule (flag if p × amount ≥ review cost) | 99 | 41 | 58 | 3,249 | +167 (+79 to +250) |

Main findings:

1. Accuracy is not informative here. Predicting "never fraud" is 99.83% accurate. PR-AUC separates the models much more clearly than ROC-AUC.
2. Gradient boosting beats logistic regression on PR-AUC (0.824 vs 0.699; paired bootstrap lift +0.125, 95% CI [0.058, 0.200]), mainly by keeping precision high up to about 80% recall.
3. Class weighting did not help the logistic regression (validation PR-AUC fell from 0.72 to 0.68) and distorted its calibration.
4. At a review cost of 5, cost-based refinements did not carry over from validation to test. Both the tuned threshold and the amount-aware rule beat the default 0.5 threshold on validation but lost to it on test; with fewer than 100 frauds per set, a single large fraud can flip the ranking. No policy wins at every review cost: the amount-aware rule is cheapest at review costs of 1, 25 and 50, and the default threshold at 2 to 10. The calibration check below tested whether miscalibrated probabilities explain this; they do not, and a larger out-of-fold sample reverses the ranking.
5. Most of the remaining loss comes from a few large frauds the model scores as almost certainly legitimate. No threshold fixes that; it needs more informative data (card history, merchant, device).

### Calibration and a larger-sample check

Script: [`scripts/calibration.py`](scripts/calibration.py) (about one minute; reproduces Part 1's test PR-AUC of 0.824 and default-threshold cost of 3,082 before running). Results: [`results/calibration_metrics.json`](results/calibration_metrics.json).

The amount-aware rule is only cost-optimal if `p` is a true probability, so the first question was whether LightGBM's scores are calibrated. Two calibrators, Platt scaling (a logistic regression on the log-odds, 2 parameters) and isotonic regression, were each fitted two ways: on the validation set (95 frauds), and on 5-fold out-of-fold scores from train + validation (379 frauds). None of them touched the test set.

| Test set | Brier | Log loss | Mean predicted vs observed fraud rate | PR-AUC |
|---|---|---|---|---|
| Uncalibrated | 0.00049 | 0.00299 | 0.145% vs 0.170% | 0.824 |
| Platt (out-of-fold fit) | 0.00049 | 0.00293 | 0.152% vs 0.170% | 0.824 |
| Isotonic (out-of-fold fit) | 0.00048 | 0.00292 | 0.160% vs 0.170% | 0.803 |

![Reliability on the test set and out-of-fold cost change](reports/figures/calibration_reliability.png)

1. The raw scores are close to calibrated. They understate risk in the middle of the range (score band 0.1–0.5: mean prediction 0.26, observed 8 frauds in 20 transactions), and calibration lowers log loss by about 2%. Isotonic regression lowers PR-AUC because it turns scores into steps with ties.
2. Calibration did not rescue the amount-aware rule on the test set. At review cost 5 it raised the rule's cost from 3,249 to between 3,349 and 3,449, still above the 3,082 of the default threshold.
3. The test-set loss is a small-sample effect. At review cost 5, the amount-aware rule dropped 28 alerts on tiny transactions (26 frauds worth 27 in total) and added 56 alerts on larger ones (median amount 2,040). The model expected those 56 to contain about 1.7 frauds worth about 1,515; they contained none, which happens about 18% of the time under a Poisson approximation.
4. On a larger sample the ranking reverses. On the out-of-fold scores of train + validation (220,530 transactions, 379 frauds), the amount-aware rule with raw probabilities beats the default 0.5 threshold at every review cost tested:

| Review cost | Default 0.5 | Amount-aware rule | Relative change (95% CI) | Absolute difference (95% CI) |
|---|---|---|---|---|
| 1 | 14,974 | 5,765 | −61.5% (−78.6% to −37.9%) | −9,209 (−15,756 to −3,762) |
| 5 | 16,214 | 10,905 | −32.7% (−53.9% to −9.3%) | −5,309 (−10,862 to −1,034) |
| 10 | 17,764 | 11,829 | −33.4% (−52.8% to −12.7%) | −5,935 (−11,527 to −1,627) |
| 50 | 30,164 | 20,122 | −33.3% (−43.1% to −25.3%) | −10,042 (−13,112 to −7,620) |

Both intervals come from 1,000–2,000 bootstrap resamples of transactions. The relative interval recomputes both policies' costs on every resample and takes their ratio, because the two costs move together when a large fraud is drawn or left out; dividing the absolute interval by the fixed default cost would give a wrong, wider range.

The rule has no parameter tuned on data, so this check cannot overfit a threshold. One caveat: the number of trees was chosen on the validation set, which is part of this sample. The practical conclusion is that the amount-aware rule is the better default policy, and that a test set with 94 frauds is too small to rank alert policies whose costs differ by a few hundred units.

### Data

[Credit Card Fraud Detection](https://www.openml.org/d/1597) (OpenML dataset 1597, version 1): 284,807 transactions by European cardholders over two days in September 2013, 492 of them fraudulent. Features `V1`–`V28` are anonymised principal components; `Amount` is the transaction amount; `Class` is 1 for fraud. Unlike the Kaggle copy, the OpenML copy has no `Time` column.

The data was collected and analysed by Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB). Requested citation:

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence and Data Mining (CIDM), 2015.

The notebook downloads the data from OpenML on first run; it is not stored in this repository. Check the licence terms on the source page before redistributing the data.

### Method

1. Data check: class balance, amount distribution, the accuracy trap.
2. Cleaning: 9,144 exact duplicate rows removed before splitting, so no transaction appears in both training and test. Stratified 60/20/20 train/validation/test split.
3. Baseline: logistic regression on standardised features, with and without class weights.
4. Main model: LightGBM, with the number of trees set by early stopping on validation PR-AUC.
5. Evaluation: PR-AUC and ROC-AUC with stratified and paired bootstrap confidence intervals; precision at fixed recall levels.
6. Decision policy: a cost model (review cost per alert, full loss per missed fraud); a calibration check; three alert policies compared on test with paired bootstrap intervals; sensitivity of the result to the review cost.
7. Explainability: LightGBM gain importance and SHAP values.

### Limitations

- Random split. There is no time column, so the model is tested on transactions from the same period it was trained on. Real fraud patterns drift; results are likely optimistic.
- Deduplication trade-off. Without a `Time` column, removing 9,144 exact duplicate rows prevents train/test leakage but may also drop genuinely distinct transactions with identical amounts and PCA vectors (e.g., recurring billing).
- Few frauds. About 95 frauds each in validation and test, hence the wide confidence intervals and threshold sensitivity.
- Anonymised features. The PCA components cannot be interpreted in business terms or used for feature engineering.
- Simplified costs. Real costs include chargebacks, recovery and customer friction from blocked cards.
- Old data. Two days from 2013; a benchmark for methods, not a picture of current fraud.

### Part 1 conclusions

Unweighted LightGBM is the stronger model here, lifting test PR-AUC from 0.699 to 0.824 (paired bootstrap difference +0.125, 95% CI 0.058–0.200) while keeping scores interpretable as probabilities (`class_weight="balanced"` lowered logistic-regression validation PR-AUC from 0.724 to 0.676 and distorted calibration). At the baseline review cost of 5, neither the validation-tuned threshold (0.0051) nor the amount-aware rule beat the default 0.5 threshold on the test set. Across the sensitivity grid, default 0.5 is cheapest for intermediate review costs (2–10), while the amount-aware rule wins at the extremes (1, 25, and 50). With fewer than 100 frauds in validation, finer threshold search mainly overfits. The calibration check then showed that the scores are already close to calibrated and that, on 379 out-of-fold frauds, the amount-aware rule beats the default threshold at every review cost (−33% at review cost 5), so it is the recommended policy; richer features (card history, merchant, device) remain the main way to catch the large frauds the model misses.

Cost analysis also highlights a blind spot in pure PR-AUC. PR-AUC weighs every detected or missed fraud equally by count, whereas financial exposure is governed by right-tailed transaction amounts. Under the default 0.5 threshold, just four missed frauds scored between 0.0001 and 0.0021 account for 85% of total missed loss. Moving such a model to production would still require three things missing from this benchmark: pricing customer friction and churn alongside direct review cost, using chronological (out-of-time) splits to measure adversarial drift, and adding behavioural features such as card history, merchant, and device signals.

Even with better features and time-ordered splits, the baseline analysis still assumes every transaction's true label is observed. In a real card system, transactions blocked by an existing rule never settle and never generate chargebacks. Part 2 examines how much that missing-label problem distorts evaluation and how to correct it.

## Part 2: Evaluation under selective labels

In a card system, only approved transactions settle and later reveal whether they were fraud (through chargebacks). Blocked transactions never settle, so their labels stay unknown. Some legitimate customers complain after a false decline, but many simply switch cards, and fraudsters never call. A new model can therefore only be checked against the transactions the current rule approved.

This matters when the new model is meant to replace the current rule, because the target is then its recall on all transactions, including those blocked today. If the new model only scores traffic the old rule has already approved, approved-only recall is the right metric and there is no bias.

Setup. Both models are scored out-of-fold on the same stratified 5-fold split of the 275,663 transactions (473 frauds). A logistic regression on `Amount` and `V1` to `V3` plays the legacy rule and blocks the top 1% (2,757 transactions), catching 58.6% of all frauds. This rule was chosen to give a capture rate inside an assumed 30%–60% range, not taken from a real system. The challenger is the Part 1 LightGBM with 300 trees (Part 1 early-stopped at 311; cross-fitting leaves no separate fold for early stopping), evaluated at a 1% alert rate.

### Bias and correction

| Estimator (1,000 simulation runs) | Recall at 1% alerts | Recall bias | SD |
|---|---:|---:|---:|
| True recall (all 473 frauds) | 0.890 | — | — |
| Approved transactions only (196 frauds) | 0.740 | −15.0 pp (95% CI −19.2 to −11.0) | — |
| IPW with 5% random exploration of blocked transactions | 0.887 | −0.3 pp | 0.020 |

Why the bias is negative. LightGBM catches 99.6% (276/277) of the frauds the legacy rule blocks but only 74.0% (145/196) of the frauds left in the approved pool, because the rule removes the easier ones. True recall is the fraud-weighted average of the two, so the bias is −(share of frauds blocked) × (recall on blocked − recall on approved) = −0.586 × (0.996 − 0.740) = −0.150. Apparent precision also falls from 15.3% to 6.3%. Across 12 legacy-rule settings the bias ranges from −12.0 to −28.8 pp, and across five LightGBM seeds from −14.7 to −15.9 pp; every 95% CI excludes zero.

How IPW fixes it. If each blocked transaction is checked with known probability ε, each checked fraud stands in for 1/ε frauds (20 at ε = 5%). At ε = 5% (about 69 checked transactions a day) the recall bias falls to −0.3 pp. Smaller rates leave too few explored frauds: ε = 1% gives about 3 and a bias of −1.4 pp. Confidence intervals that resample only the exploration draw cover the true recall on this dataset 94% of the time; an ordinary bootstrap that pools all rows gives wider intervals, which over-cover for this fixed dataset but are closer to right if the target is recall on future traffic. Full tables are in the notebook.

### Cost of exploration

Exploring blocked transactions can be done by releasing them at random (extra fraud gets through) or by holding them for manual review (each review costs `c_r`, including customer friction). Here the two cost the same at `c_r` = 8.85 per blocked transaction, which is simply total blocked fraud amount (24,411) divided by the number of blocked transactions (2,757). At `c_r` = 5 and ε = 5%, review costs 345 a day against 610 for random release. The comparison leaves out one benefit of release: the roughly 2,480 legitimate transactions in the blocked pool also get through.

![Exploration cost trade-off](reports/figures/selective_labels_cost_tradeoff.png)

### Retraining without exploration

Without exploration, the next model can only be trained on approved transactions. To test this without leakage, each training fold refits the legacy rule internally, drops the transactions it blocks, and retrains LightGBM on the rest. Bootstrap CIs come from [`scripts/feedback_loop_bootstrap.py`](scripts/feedback_loop_bootstrap.py) (300 resamples, model scores held fixed, so retraining variance is not included); results in [`results/feedback_loop_bootstrap.json`](results/feedback_loop_bootstrap.json).

| Metric | Full-data model | Approved-only model | Difference (95% CI) |
|---|---:|---:|---:|
| Out-of-fold PR-AUC | 0.845 | 0.805 | −3.9 pp (−5.4 to −2.3) |
| Recall at top 0.15% (413 alerts) | 0.805 | 0.763 | −4.2 pp (−6.9 to −2.1) |
| False alarms at p ≥ 0.5 | 20 | 51 | +31 (+21 to +42) |

Ranking quality and false alarms get worse. The two-day cost at p ≥ 0.5 rises by 1,343, but its CI (+4 to +3,362) almost touches zero, so it is not a firm result. At the wide 1% alert budget the difference disappears, because extreme blocked frauds still land in the top 1%.

![Retraining on approved transactions only](reports/figures/selective_labels_feedback_loop.png)

### Part 2 limitations

- The legacy rule is a proxy built from anonymised PCA features, not a production rule using card history, merchant or device.
- Without timestamps, the analysis cannot show how drift over weeks widens the blind spot.
- Real verification is noisy (unanswered calls, wrong answers); the simulation assumes checked labels are correct.
- Exploration is uniform; concentrating it near the legacy cut-off would be cheaper.
- With 473 frauds over two days, exploration rates below 5% leave very few explored frauds.

### Part 2 conclusions

When a new model is meant to replace a blocking rule, evaluating it only on approved transactions makes it look much worse than it is: recall is understated by 15 percentage points here. A small random exploration slice with IPW removes almost all of that bias, and whether to explore by review or by release depends on whether review costs less than about 8.85 per transaction. Skipping exploration also hurts the next model, mainly at high-precision operating points. This is a benchmark of the evaluation method on a public dataset, not a deployable policy: applying it would need time-ordered logs, real rule-engine features and measured customer-friction costs.

## Possible extensions

- Use the Kaggle copy of the dataset, which includes `Time`, and split chronologically (train on earlier transactions, test on later ones).
- Concentrate exploration near the legacy decision boundary (stratified propensities) and test doubly robust estimators alongside IPW.
- Try `scale_pos_weight` in LightGBM, or resampling (for example SMOTE inside the training folds only), and compare PR-AUC with the unweighted model.

## How to run

Tested with Python 3.12 and 3.13 (pandas 3 needs Python 3.11 or later).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/fraud_detection.ipynb
jupyter lab notebooks/selective_labels_evaluation.ipynb
```

Run all cells in either notebook. The first run downloads about 70 MB from OpenML into `data/` (not stored in the repository); later runs read from the local cache. Figures are written to `reports/figures/` and summary metrics to `results/metrics.json` and `results/selective_labels_metrics.json`.

Unit tests, the retraining bootstrap check and the calibration check:

```bash
pytest tests
python scripts/feedback_loop_bootstrap.py
python scripts/calibration.py
```

## Project structure

```
├── notebooks/
│   ├── fraud_detection.ipynb                classification, cost policies, and SHAP
│   └── selective_labels_evaluation.ipynb    selective-label bias, IPW, costs, and retraining
├── src/
│   ├── calibration_utils.py                 calibrators, calibration metrics, cost-ratio bootstrap, figure
│   ├── fraud_utils.py                       data loading, cost model, bootstrap helpers
│   ├── selective_labels.py                  cross-fitting, IPW, coverage, cost, and retraining helpers
│   └── selective_labels_plots.py            plotting helpers for the selective-labels notebook
├── scripts/
│   ├── calibration.py                       calibration check and out-of-fold alert-policy comparison
│   └── feedback_loop_bootstrap.py           paired bootstrap CIs for approved-only retraining deltas
├── tests/
│   ├── test_calibration_utils.py            unit tests for calibrators, ECE and cost bootstraps
│   ├── test_fraud_utils.py                  unit tests for cost and bootstrap helpers
│   └── test_selective_labels.py             unit tests for IPW estimators and plots
├── reports/figures/                         figures used in this README
├── results/
│   ├── metrics.json                         summary numbers from fraud_detection.ipynb
│   ├── selective_labels_metrics.json        summary numbers from selective_labels_evaluation.ipynb
│   ├── calibration_metrics.json             summary numbers from scripts/calibration.py
│   └── feedback_loop_bootstrap.json         retraining CIs from scripts/feedback_loop_bootstrap.py
├── LICENSE
├── pyproject.toml                           pytest settings
└── requirements.txt
```

## Author

Shupeng (Jesse) Lin, BBA in Digital Finance and Investment, The Hong Kong Polytechnic University. I designed the experiments and interpreted the results; AI tools helped write and refactor the code and tests.
