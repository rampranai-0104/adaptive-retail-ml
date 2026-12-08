# Retraining Policy

## Scope
- Input features: the 10 supervised model features defined in `src/features/rfm.py` (`recency_days`, `frequency`, `monetary`, `avg_order_value`, `avg_items_per_order`, `distinct_products`, `tenure_days`, `avg_days_between_purchases`, `return_count`, `return_share`).
- Model output distribution: the predicted repurchase probability distribution from the serving model (`unweighted_raw`).
- Realized outcome rate: the 30-day repurchase positive rate once future-window labels arrive.

## Triggers
Retraining is triggered if any of the following conditions hold:
- **Primary trigger A:** the realized 30-day positive rate on newly labeled customers differs from the rate at the reference cutoff by more than `0.05` absolute, or the two-proportion `z` statistic from `positive_rate_drift` exceeds `3` in absolute value.
- **Primary trigger B:** predicted-probability drift, meaning the KS p-value from `predicted_probability_drift` is below `0.01` over a rolling 90-day window with at least `500` scored customers.
- **Trigger C (performance):** validation PR-AUC on newly labeled data falls more than `0.05` below the Phase 4 value of `0.567` over a rolling 90-day window with at least `500` labeled customers.
- **Diagnostic, not a trigger:** feature drift from `summarise_drift` on the trigger features (`8` features; `tenure_days` reported separately as a time indicator; `return_count` and `return_share` counted once). Feature drift above `3` of `8` prompts investigation, not retraining.
- **Calendar:** quarterly review regardless of drift.
- **Upstream or business changes:** any change to cleaning rules, product choice, or cost assumptions.

### Why the feature count is not the trigger
In this project's comparison between the `2011-05-09` and `2011-08-09` snapshots, `tenure_days` drifts by construction because it grows with time, and `return_count` and `return_share` have Spearman `rho` `0.978` on the reference population, so counting them separately double-counts returns.

The trigger counts a duplicate pair once, using the representative feature. In the 2011-05-09 versus 2011-08-09 comparison, return_count is not flagged and return_share is not flagged, so the pair contributes zero to the count. Neither member being flagged means the pair adds nothing; it does not mean returns are stable, since the pair is judged on the representative only.

## Process
1. **Strict cutoff isolation:** retrain only on transactions and customer snapshots up to the declared training cutoffs, never using post-cutoff data.
2. **Leakage verification:** reuse all existing time-window and split leakage tests before accepting any training run.
3. **Validation selection:** perform model and threshold selection exclusively on the declared validation split.
4. **Fresh test evaluation:** a spent test window must not be reused; it must be replaced by a newly declared, held-out test window.
5. **Promotion gate:** deploy a candidate model only if it passes all tests and beats the current production model by more than `0.01` PR-AUC on the new validation window.

## Limitations
No live labels exist in this project, so this policy describes intended operational behaviour rather than an active, running retraining pipeline.
