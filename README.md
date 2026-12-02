# Credit Card Fraud Detection under Extreme Class Imbalance & Selective Labels

Only 0.17% of the transactions in this dataset are fraudulent. This project addresses two connected questions a real fraud team faces:
1. **Cost-sensitive detection ([`notebooks/fraud_detection.ipynb`](notebooks/fraud_detection.ipynb)):** given what a missed fraud and a false alarm each cost, which model performs best under extreme imbalance and which transactions should be flagged for review?
2. **Counterfactual evaluation under selective labels ([`notebooks/selective_labels_evaluation.ipynb`](notebooks/selective_labels_evaluation.ipynb)):** when an existing legacy rule blocks suspicious transactions so their true labels are never observed, how badly does approved-only evaluation distort a challenger model's recall and precision, how accurately does randomised exploration with inverse-propensity weighting (IPW) recover the truth, what does that exploration cost, and what happens if we retrain without exploration?

## Results

Test set: 55,133 transactions, 94 of them fraud. Model choices were made on a separate validation set; the test set was used once.

| Model | PR-AUC (95% CI) | ROC-AUC (95% CI) |
|---|---|---|
| Logistic regression (baseline) | 0.699 (0.606–0.791) | 0.973 (0.955–0.989) |
| LightGBM (gradient-boosted trees) | **0.824** (0.749–0.888) | **0.982** (0.967–0.993) |

Confidence intervals come from 1,000 stratified bootstrap resamples of the test set.

![Precision-recall and ROC curves](reports/figures/pr_roc_curves.png)

**Alert policies** (LightGBM; a review costs 5 units, a missed fraud loses its full amount):

| Policy | Alerts | Frauds caught | False alarms | Total cost (test) | Cost vs default (95% CI) |
|---|---|---|---|---|---|
| Flag nothing | 0 | 0 | 0 | 10,358 | — |
| Default threshold 0.5 | 71 | 67 | 4 | **3,082** | — |
| Threshold tuned on validation (0.005) | 253 | 81 | 172 | 3,948 | +865 (+726 to +1,002) |
| Amount-aware rule (flag if p × amount ≥ review cost) | 99 | 41 | 58 | 3,249 | +167 (+79 to +250) |

Main findings:

1. **Accuracy is meaningless here.** Predicting "never fraud" is 99.83% accurate. PR-AUC separates the models much more clearly than ROC-AUC.
2. **Gradient boosting beats logistic regression** on PR-AUC (0.824 vs 0.699; paired bootstrap lift **+0.125**, 95% CI [0.058, 0.200]), mainly by keeping precision high up to about 80% recall.
3. **Class weighting did not help** the logistic regression (validation PR-AUC fell from 0.72 to 0.68) and makes scores unusable as probabilities.
4. **At a review cost of 5, cost-based refinements did not carry over from validation to test; no single policy wins at every review cost.** At `review_cost = 5`, both the tuned threshold and the amount-aware rule beat the default `0.5` threshold on validation yet lost to it on test (with fewer than 100 frauds per set, a single large fraud can flip the ranking). Across the sensitivity grid, however, the amount-aware rule beats the default `0.5` threshold when review costs are 1, 25, or 50, while mid-range probability underestimation (`(0.001, 0.01]` and `(0.1, 0.5]`) can cause it to under-flag at intermediate review costs.
5. **Most of the remaining loss comes from a few large frauds the model scores as near-certainly legitimate.** No threshold fixes that; it needs more informative data (card history, merchant, device).

## Data

[Credit Card Fraud Detection](https://www.openml.org/d/1597) (OpenML dataset 1597, version 1): 284,807 transactions by European cardholders over two days in September 2013, 492 of them fraudulent. Features `V1`–`V28` are anonymised principal components; `Amount` is the transaction amount; `Class` is 1 for fraud. Unlike the Kaggle copy, the OpenML copy has no `Time` column.

The data was collected and analysed by Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB). Requested citation:

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence and Data Mining (CIDM), 2015.

The notebook downloads the data from OpenML on first run; it is not stored in this repository. Check the licence terms on the source page before redistributing the data.

## Method

1. **Data check**: class balance, amount distribution, the accuracy trap.
2. **Cleaning**: 9,144 exact duplicate rows removed before splitting, so no transaction appears in both training and test. Stratified 60/20/20 train/validation/test split.
3. **Baseline**: logistic regression on standardised features, with and without class weights.
4. **Main model**: LightGBM, with the number of trees set by early stopping on validation PR-AUC.
5. **Evaluation**: PR-AUC and ROC-AUC with stratified and paired bootstrap confidence intervals; precision at fixed recall levels.
6. **Decision policy**: a cost model (review cost per alert, full loss per missed fraud); a calibration check; three alert policies compared on test with paired bootstrap intervals; sensitivity of the result to the review cost.
7. **Explainability**: LightGBM gain importance and SHAP values.

## Limitations

- **Random split.** There is no time column, so the model is tested on transactions from the same period it was trained on. Real fraud patterns drift; results are likely optimistic.
- **Deduplication trade-off.** Without a `Time` column, removing 9,144 exact duplicate rows prevents train/test leakage but may also drop genuinely distinct transactions with identical amounts and PCA vectors (e.g., recurring billing).
- **Few frauds.** About 95 frauds each in validation and test, hence the wide confidence intervals and threshold sensitivity.
- **Anonymised features.** The PCA components cannot be interpreted in business terms or used for feature engineering.
- **Simplified costs.** Real costs include chargebacks, recovery and customer friction from blocked cards.
- **Old data.** Two days from 2013; a benchmark for methods, not a picture of current fraud.

## Conclusions

Unweighted LightGBM is clearly the stronger model here, lifting test PR-AUC from 0.699 to 0.824 (paired bootstrap difference +0.125, 95% CI 0.058–0.200) while keeping scores interpretable as probabilities (`class_weight="balanced"` lowered logistic-regression validation PR-AUC from 0.724 to 0.676 and distorted calibration). At the baseline review cost of 5, neither the validation-tuned threshold (0.0051) nor the amount-aware rule beat the default 0.5 threshold on the test set. Across the sensitivity grid, default 0.5 is cheapest for intermediate review costs (2–10), while the amount-aware rule wins at the extremes (1, 25, and 50). With fewer than 100 frauds in validation, finer threshold search mainly overfits; testing explicit probability calibration and adding richer features are more plausible ways to improve decisions than tuning static cut-offs on the same scores.

Cost analysis also highlights a blind spot in pure PR-AUC. PR-AUC weighs every detected or missed fraud equally by count, whereas financial exposure is governed by right-tailed transaction amounts. Under the default 0.5 threshold, just four missed frauds scored between 0.0001 and 0.0021 account for 85% of total missed loss. Moving such a model to production would still require three things missing from this benchmark: pricing customer friction and churn alongside direct review cost, using chronological (out-of-time) splits to measure adversarial drift, and adding behavioural features such as card history, merchant, and device signals.

Even with better features and time-ordered splits, the baseline analysis still assumes every transaction's true label is observed. In a real card system, transactions blocked by an existing rule never settle and never generate chargebacks. The selective-labels analysis below examines how much that missing-label problem distorts evaluation and how to correct it.

## Selective-labels evaluation

**Summary.** When a challenger model is meant to **replace** an existing blocking rule, evaluating it only on approved transactions understates recall by **15.0 percentage points** (74.0% vs. 89.0%) because the legacy rule removes the easiest frauds first (`bias = −0.586 × (0.996 − 0.740) = −0.150`). Randomly exploring 5% of blocked transactions and weighting by $1/\varepsilon$ reduces the recall bias to −0.3 pp (SD 0.020), and proactive review is cheaper than random release whenever unit review plus friction cost stays below the break-even level of **8.85** per blocked transaction.

The full analysis is in [`notebooks/selective_labels_evaluation.ipynb`](notebooks/selective_labels_evaluation.ipynb), with helper functions in [`src/selective_labels.py`](src/selective_labels.py), plotting code in [`src/selective_labels_plots.py`](src/selective_labels_plots.py), retraining bootstrap checks in [`scripts/feedback_loop_bootstrap.py`](scripts/feedback_loop_bootstrap.py), and saved outputs in [`results/selective_labels_metrics.json`](results/selective_labels_metrics.json).

In production, only transactions approved by the current rule settle and later reveal whether they were fraudulent (through chargebacks or normal settlement). Blocked transactions never settle. Legitimate cardholders do sometimes call support or retry after a false decline, giving a partial, self-selected false-positive signal, but fraudsters rarely call to verify identity and many legitimate users simply switch cards without complaining. The silent blocked pool therefore stays an unidentifiable mix of true frauds and silent false declines unless the system explores a small random share ($\varepsilon$) of blocked transactions with known probability. Note that this bias applies when the challenger is meant to **replace** the legacy rule; if the challenger runs downstream of the legacy rule (scoring only approved traffic), approved-only recall is the right metric.

To test this on the de-duplicated dataset (275,663 transactions, 473 frauds), both models are scored out-of-fold on the same stratified 5-fold split (`seed = 42`). A standardised logistic regression on `Amount + V1..V3` acts as a simplified legacy rule blocking the top 1% (`b = 1%`, 2,757 rows); `k = 3` is chosen because it catches 58.6% (277/473) of all frauds, sitting inside a chosen 30%–60% benchmark range. The challenger uses the same regularised LightGBM hyperparameters as Part 1 (`V1..V28 + log_amount`, single-threaded deterministic settings; 5-fold OOF PR-AUC = 0.8446), with the tree count fixed at 300 rather than early-stopped (Part 1 stopped at 311) because cross-fitting leaves no separate validation fold. It is evaluated at a 1% alert rate (2,757 alerts).

### Evaluation bias, IPW recovery, and confidence intervals

| Estimator (`k = 3`, `b = 1%`, 1,000 runs) | Recall (@1%) | Recall bias | SD(Recall) | Precision bias | 95% CI coverage (FP bootstrap) | 95% CI coverage (pooled) |
|---|---:|---:|---:|---:|---:|---:|
| True (all 473 frauds) | **0.8901** | — | — | — | — | — |
| Approved-only (196 frauds) | 0.7398 | **−15.03 pp** (−19.2 to −11.0) | — | −8.99 pp (0.1527 to 0.0629) | — | — |
| IPW ($\varepsilon = 1\%$, ~2.8 explored frauds) | 0.8760 | −1.41 pp | 0.0491 | −0.03 pp | 93.8% ± 0.8% | 94.2% |
| IPW ($\varepsilon = 2\%$, ~5.5 explored frauds) | 0.8831 | −0.69 pp | 0.0334 | −0.03 pp | 90.6% ± 0.9% | 97.1% |
| IPW ($\varepsilon = 5\%$, ~13.8 explored frauds) | **0.8871** | **−0.30 pp** | 0.0200 | −0.04 pp | **94.3% ± 0.7%** | 98.7% |
| IPW ($\varepsilon = 10\%$, ~27.5 explored frauds) | 0.8881 | −0.20 pp | 0.0137 | −0.07 pp | 94.1% ± 0.7% | 99.6% |
| IPW ($\varepsilon = 20\%$, ~55.6 explored frauds) | 0.8900 | −0.01 pp | 0.0086 | +0.05 pp | 93.8% ± 0.8% | 100.0% |

![Selective-label recall bias, IPW recovery, and 95% CI calibration](reports/figures/selective_labels_bias_and_ipw.png)

Main findings:

1. **Approved-only evaluation severely understates the challenger.** LightGBM catches 99.64% (276/277) of blocked frauds versus 73.98% (145/196) of the harder frauds left in the approved pool. True recall is a fraud-weighted average of the two, giving the exact identity `bias = −(share of frauds blocked) × (recall on blocked − recall on approved) = −0.586 × (0.996 − 0.740) = −0.150` (95% paired bootstrap CI −19.2 to −11.0 pp), while apparent precision drops by more than half (15.27% to 6.29%). Across all 12 `(k, b)` settings (`k` in 3, 4, 5, 8 and `b` in 0.5%, 1%, 2%), the bias spans −12.0 to −28.8 pp with every 95% CI excluding zero; across five LightGBM random seeds (42, 101, 202, 303, 404), it stays within −14.7 to −15.9 pp.
2. **A 5% exploration rate removes almost all of the bias.** Randomly checking 5% of blocked transactions (about 69 transactions per day) and weighting them by $1/\varepsilon$ reduces recall bias from −15.03 pp to −0.30 pp (SD 0.020) and precision bias to −0.04 pp. At the 1% alert rate, LightGBM misses only one blocked fraud (amount 1.0), so almost all missed dollar loss already sits in the approved pool.
3. **Which confidence interval is right depends on the estimand.** Scaling explored blocked counts by $1/\varepsilon$ and re-drawing independent $\text{Bernoulli}(\varepsilon)$ indicators gives 93.8%–94.3% empirical coverage for $\varepsilon \ge 5\%$. Pooling approved and explored frauds into one ordinary bootstrap adds resampling variance to the approved rows and ignores finite-population correction $(1-\varepsilon)$, so it over-covers (98.7%–100.0%) *for this fixed-dataset estimand* (recall on these exact 275,663 rows, where the approved pool is fully observed and only the exploration draw is random). If the question is instead expected recall on future traffic, approved frauds are themselves a random sample and the wider pooled interval is closer to the right answer.

### Exploration cost: random release vs. proactive review

Exploring an $\varepsilon$ share of blocked transactions carries a daily cost (averaged over the two-day dataset). Letting those transactions pass without blocking (**Channel A: random release**) incurs expected extra fraud loss of $\varepsilon \cdot L_{\text{blk}} / 2$, where blocked frauds total 24,410.78. Holding and verifying them proactively (**Channel B: proactive review**) costs $\varepsilon \cdot M_{\text{blk}} \cdot c_r / 2$, where $c_r$ covers analyst time plus customer friction and churn cost. The two channels break even at $c_r^* = L_{\text{blk}} / M_{\text{blk}} =$ **8.85** per blocked transaction (10.65–11.55 for `k = 4–8`), independent of $\varepsilon$.

| Exploration rate $\varepsilon$ | SD($R_{\text{IPW}}$) | Channel A: random release (/day) | Channel B: review `c_r = 1` (/day) | Channel B: review `c_r = 5` (/day) | Channel B: review `c_r = 25` (/day) |
|---|---:|---:|---:|---:|---:|
| 1% | 0.0491 | 122.1 | 13.8 | 68.9 | 344.6 |
| 2% | 0.0334 | 244.1 | 27.6 | 137.9 | 689.3 |
| 5% | 0.0200 | 610.3 | 68.9 | **344.6** | 1,723.1 |
| 10% | 0.0137 | 1,220.5 | 137.9 | 689.3 | 3,446.3 |
| 20% | 0.0086 | 2,441.1 | 275.7 | 1,378.5 | 6,892.5 |

![Dual-channel exploration precision-cost trade-off and break-even review cost](reports/figures/selective_labels_cost_tradeoff.png)

Against a chosen precision target of SD ≤ 0.03, estimator standard deviation clears the target around $\varepsilon \approx 2.3\%$ (and hits 0.020 at $\varepsilon = 5\%$). Because the cost ratio between the two channels is simply $c_r / c_r^*$, proactive review is cheaper whenever full review and friction cost stays below 8.85 (e.g., 344.6 vs. 610.3/day at `c_r = 5`, $\varepsilon = 5\%$), while direct cost flips in favour of release when customer churn pushes `c_r` well above 8.85 (e.g., 1,723.1/day at `c_r = 25`).

### Retraining on approved transactions only

Skipping exploration also affects future model training. To test this without validation leakage, each outer training fold runs an inner 4-fold fit of the legacy rule (`Amount + V1..V3`), drops the inner-blocked top 1% (~222 frauds per fold), and retrains the same LightGBM on the remaining approved rows.

| Metric (full dataset) | Full-data LightGBM | Approved-only LightGBM | Difference |
|---|---:|---:|---:|
| OOF PR-AUC | **0.8446** | 0.8052 | −3.94 pp |
| Recall @top 0.15% (413 alerts) | 0.8055 | 0.7632 | −4.23 pp |
| Blocked-fraud recall @top 0.15% | 0.9747 | 0.9242 | −5.05 pp |
| Precision @top 0.15% | 0.9225 | 0.8741 | −4.84 pp |
| Missed fraud loss @top 0.15% (2-day) | 14,893.78 | 16,654.78 | +1,761.00 (+11.8%) |
| Recall @`p ≥ 0.5` (`c_r = 5`) | 0.7822 | 0.7463 | −3.59 pp |
| Blocked-fraud recall @`p ≥ 0.5` | 0.9603 | 0.9061 | −5.42 pp |
| False alarms @`p ≥ 0.5` | 20 | 51 | +31 (+155%) |
| 2-day total cost @`p ≥ 0.5` (`c_r = 5`) | 17,377.20 | 18,720.27 | +1,343.07 (+7.7%) |
| Overall recall @top 1.0% (2,757 alerts) | 0.8901 | 0.8922 | +0.21 pp |

![Feedback-loop degradation from approved-only retraining](reports/figures/selective_labels_feedback_loop.png)

A wide 1% alert budget (2,757 alerts, nearly six times the total number of frauds) masks the training blind spot because extreme blocked frauds still land in the top 1%. At tighter operating points (`p ≥ 0.5` or top 0.15%), dropping blocked rows degrades ranking and increases false alarms. A stratified paired bootstrap over transactions ([`scripts/feedback_loop_bootstrap.py`](scripts/feedback_loop_bootstrap.py), 300 resamples with both models' out-of-fold scores held fixed, so retraining variance is not included) gives 95% CIs of: OOF PR-AUC −3.9 pp [−5.4, −2.3], recall at top 0.15% −4.2 pp [−6.9, −2.1], false alarms at `p ≥ 0.5` +31 [+21, +42], and two-day cost at `p ≥ 0.5` +1,343 [+4, +3,362]. Ranking and false-alarm degradation is clear, whereas the cost increase barely clears zero because missed-fraud loss is dominated by a few large transactions. Also note that the fixed `p ≥ 0.5` cut-off mixes ranking loss with score calibration shift (dropping blocked rows lowers training fraud prevalence from about 0.17% to 0.07%), making PR-AUC and the fixed top 0.15% comparison cleaner.

### Limitations (selective-labels extension)

- **Simplified legacy rule.** Because the features are anonymised PCA components, `Amount + V1..V3` is only a proxy chosen to match a 58.6% legacy capture rate, not a production rule engine using card velocity, merchant, or device history.
- **No time ordering.** Without a `Time` column, cross-fitting cannot show how adversarial drift over weeks or months widens selective-label blind spots.
- **Unmodelled customer complaints and label noise.** Real blocked pools contain one-sided complaints from vocal legitimate customers, while proactive verification suffers from unanswered calls and noisy labels rather than perfect ground truth.
- **Omitted Channel A customer benefit.** Random release also unblocks legitimate transactions inside the blocked pool (~2,480 non-frauds); the simple cost comparison counts only the extra fraud loss and ignores the benefit of avoiding those false declines.
- **Uniform exploration.** Sampling blocked transactions uniformly at rate $\varepsilon$ is simpler than concentrating exploration near the legacy decision boundary.
- **Small fraud count.** With 473 frauds over two days, very small exploration rates (1%–2%) yield only 3–6 explored frauds on average, keeping variance wide until $\varepsilon \ge 5\%$.

### Conclusions (selective-labels extension)

When a new model is meant to replace an existing blocking rule, ignoring hidden frauds inside blocked transactions creates a large downward bias in offline evaluation: under the baseline legacy rule (58.6% capture), approved-only evaluation understates LightGBM recall by 15.03 pp (89.01% vs. 73.98%) and cuts apparent precision by more than half (15.27% vs. 6.29%). A small random exploration slice is enough to fix the bias. Checking 5% of blocked transactions (about 69 per day) with IPW brings recall bias down to −0.30 pp (SD 0.020), and a finite-population bootstrap matching the exploration design keeps 95% CI coverage at 93.8%–94.3% for recall on this fixed dataset. Retraining without exploration also hurts future models at high-precision operating points, lowering OOF PR-AUC by 3.94 pp (95% CI −5.4 to −2.3 pp) and top-0.15% recall by 4.23 pp (−6.9 to −2.1 pp), though the two-day cost increase at `p ≥ 0.5` has a wide interval (+4 to +3,362).

For a bank putting this into practice, the choice between proactive review and controlled release comes down to customer friction versus fraud exposure, with a break-even unit review cost of `c_r* = 8.85` here. When analyst handling plus customer friction stays below 8.85 (such as `c_r = 5`), proactive small-scale review is cheaper than random release and avoids letting extra fraud through. When high customer churn pushes `c_r` well above 8.85 (such as `c_r = 25`), small-scale release is cheaper in direct cost, though compliance and reputational limits in real banking usually restrict controlled release to borderline scores near the legacy cut-off rather than uniform release across high-risk blocks.

Because the dataset lacks timestamps, interpretable behavioural features, and measured customer churn costs, this extension is a benchmark for the evaluation method rather than a deployable policy. Applying it in production would require chronological transaction logs, domain-specific rules and behavioural features, and empirical estimates of customer friction and verification noise.

## Possible extensions

- Use the Kaggle copy of the dataset, which includes `Time`, and split chronologically (train on earlier transactions, test on later ones).
- Concentrate exploration near the legacy decision boundary (stratified propensities) and test doubly robust estimators alongside IPW.
- Try `scale_pos_weight` in LightGBM, or resampling (for example SMOTE inside the training folds only), and compare PR-AUC with the unweighted model.
- Calibrate the scores (isotonic or Platt scaling) before applying the amount-aware rule.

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

Unit tests and retraining bootstrap check:

```bash
pytest tests
python scripts/feedback_loop_bootstrap.py
```

## Project structure

```
├── notebooks/
│   ├── fraud_detection.ipynb                classification, cost policies, and SHAP
│   └── selective_labels_evaluation.ipynb    selective-label bias, IPW, costs, and retraining
├── src/
│   ├── fraud_utils.py                       data loading, cost model, bootstrap helpers
│   ├── selective_labels.py                  cross-fitting, IPW, coverage, cost, and retraining helpers
│   └── selective_labels_plots.py            plotting helpers for the selective-labels notebook
├── scripts/
│   └── feedback_loop_bootstrap.py           paired bootstrap CIs for approved-only retraining deltas
├── tests/
│   ├── test_fraud_utils.py                  unit tests for cost and bootstrap helpers
│   └── test_selective_labels.py             unit tests for IPW estimators and plots
├── reports/figures/                         figures used in this README
├── results/
│   ├── metrics.json                         summary numbers from fraud_detection.ipynb
│   └── selective_labels_metrics.json        summary numbers from selective_labels_evaluation.ipynb
├── LICENSE
└── requirements.txt
```
