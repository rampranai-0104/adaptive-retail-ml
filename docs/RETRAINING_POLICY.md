# Retraining Policy

## Scope
- Input features: the 10 supervised model features defined in `src/features/rfm.py` (`recency_days`, `frequency`, `monetary`, `avg_order_value`, `avg_items_per_order`, `distinct_products`, `tenure_days`, `avg_days_between_purchases`, `return_count`, `return_share`).
- Model output distribution: the predicted repurchase probability distribution from the serving model (`unweighted_raw`).
- Realized outcome rate: the 30-day repurchase positive rate once future-window labels arrive.

## Triggers
Retraining is triggered if any of the following conditions hold:
- **(a) Feature drift:** more than 3 of 10 features are flagged as drifted by the KS (`ks_pvalue < 0.01`) or PSI (`psi > 0.2`) tests as defined in `src/monitoring/drift.py`.
- **(b) Performance drop:** validation PR-AUC on newly labeled data falls more than `0.05` below the Phase 4 baseline value of `0.567` over a rolling 90-day window containing at least `500` labeled customers.
- **(c) Calendar schedule:** a quarterly review regardless of observed drift.
- **(d) Upstream or business changes:** any change to the data cleaning rules, the target product choice, or the cost assumptions.

## Process
1. **Strict cutoff isolation:** retrain only on transactions and customer snapshots up to the declared training cutoffs, never using post-cutoff data.
2. **Leakage verification:** reuse all existing time-window and split leakage tests before accepting any training run.
3. **Validation selection:** perform model and threshold selection exclusively on the declared validation split.
4. **Fresh test evaluation:** a spent test window must not be reused; it must be replaced by a newly declared, held-out test window.
5. **Promotion gate:** deploy a candidate model only if it passes all tests and beats the current production model by more than `0.01` PR-AUC on the new validation window.

## Limitations
This project has no live production labels, so this policy describes intended operational behaviour rather than an active, running retraining pipeline.
