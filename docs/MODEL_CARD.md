# Model Card: `unweighted_raw` (30-Day Repurchase Classifier)

## 1. Model details
- **Name:** `unweighted_raw` (`logistic_unweighted` with raw scores, no post-hoc calibration).
- **Architecture:** scikit-learn `Pipeline` containing log1p transformation (`monetary`, `frequency`, `distinct_products`, `return_count`), median imputation, standard scaling, and `LogisticRegression` without class weights (`class_weight=None`).
- **Training split:** fitted on the train split only (`2011-05-09`, `2011-06-09`, `2011-07-09` cutoffs).
- **Decision threshold:** `0.17`, frozen from validation cost minimisation at a `5:1` false-negative to false-positive cost ratio (`analytic_threshold = 1/6 = 0.166667` for calibrated comparison).
- **Random seed:** `42`.
- **Selection rule outcome:** all candidates except `adaboost_raw` (`ECE = 0.121046`) passed the validation calibration gate (`ECE <= 0.05`). Reference model B (`unweighted_raw`) achieved validation `PR-AUC = 0.566930` (`ECE = 0.031723`). The best passing candidate C excluding B was `soft_voting_raw` (`PR-AUC = 0.576258`, `ECE = 0.028830`). Because `0.576258 - 0.566930 = 0.009328 <= 0.01`, the selection rule retains `unweighted_raw` as the simpler model.

## 2. Intended use
- **Primary use:** ranking eligible customers by 30-day repurchase likelihood for marketing targeting.
- **Not a calibrated probability:** output scores are for ranking and thresholded cost-based triage, not exact probability estimates.
- **Out-of-scope uses:** not intended for credit decisions, dynamic pricing, or any decision affecting an individual's eligibility or access to service.

## 3. Training and evaluation data
- **Source dataset:** UCI Online Retail dataset from one UK online retailer covering December 2010 to December 2011 (`2010-12-01 08:26` to `2011-12-09 12:50`).
- **Cutoffs:** train cutoffs `2011-05-09`, `2011-06-09`, `2011-07-09`; validation cutoff `2011-08-09`; held-out test cutoff `2011-10-09`.
- **Eligibility:** at least one paid purchase before the cutoff (positive quantity, positive unit price, non-cancellation invoice, `CustomerID` present).
- **Label definition:** binary indicator equal to `1` if an eligible customer makes at least one paid purchase within the `30` days after the cutoff, and `0` otherwise. Labels are gross: a purchase later reversed inside the target window still counts as `1`.
- **Features:** the `10` customer features defined in `src/features/rfm.py` (`recency_days`, `frequency`, `monetary`, `avg_order_value`, `avg_items_per_order`, `distinct_products`, `tenure_days`, `avg_days_between_purchases`, `return_count`, `return_share`), computed exclusively from transactions strictly before each cutoff.

## 4. Metrics

| Metric | Validation | Test |
|---|---:|---:|
| PR-AUC | 0.566930 | 0.566832 |
| ROC-AUC | 0.762134 | 0.724736 |
| ECE | 0.031723 | 0.040286 |
| Brier | 0.146038 | 0.173136 |
| Precision | 0.346240 | 0.390057 |
| Recall | 0.812912 | 0.771996 |
| F1 | 0.485636 | 0.518260 |
| Positive Rate | 0.237410 | 0.285444 |
| Cost (5:1) | 1875.0 | 2481.0 |

Test metrics were computed once, after the selection was locked.

## 5. Calibration
Scores from the model are rankings rather than well-calibrated probabilities. On validation, predicted probabilities overstate observed repeat rates in the middle bands (for example, 0.65 predicted against 0.31 observed in the 0.6 to 0.7 band).

## 6. Factors and subgroups
No subgroup evaluation has been performed. The dataset contains no demographic attributes, and performance across customer geographies or order-size tiers has not been disaggregated.

## 7. Limitations and caveats
- **Single retailer scope:** trained and evaluated on one UK online retailer over roughly one year; findings do not generalise across retail sectors or time periods.
- **Gross labels:** cancellations occurring after a qualifying purchase within the 30-day label window do not flip the label back to `0`.
- **Validation optimism:** the validation split (`2011-08-09`) was used for candidate tuning, model selection, and threshold selection (`0.17`), making validation metrics optimistic relative to unseen data; the test split (`2011-10-09`) was evaluated once.
- **Calibration look-ahead in comparison candidates:** leave-one-cutoff-out calibration for comparison candidates fitted calibrators across train cutoffs, introducing minor look-ahead on the earliest fold.
- **Assumed cost structure:** the `5:1` false-negative to false-positive cost ratio is an assumed ratio rather than a measured business cost, and stacking was not explored.
- **Train-only final fit:** the saved model was fitted on the three train cutoffs only and not refitted on validation.
- **Operational constraints:** drift checks cover two training-period snapshots with no live labels or production traffic monitoring, and the deployed API runs without authentication on a free host that sleeps when idle.

## 8. Monitoring
Retraining rules and thresholds are documented in [docs/RETRAINING_POLICY.md](RETRAINING_POLICY.md). The project drift check compares two historical training-period snapshots (`2011-05-09` versus `2011-08-09`); there is no live production traffic monitoring and no incoming stream of realized labels.

## 9. Ethical considerations
- Targeting marketing campaigns using purchase-history scores can exclude or disadvantage customers who receive lower scores or less frequent outreach.
- The dataset contains no demographic fields, so fairness and parity across protected or demographic groups cannot be measured.
- The model must not be used to deny service, restrict access, or set discriminatory pricing or credit terms.
