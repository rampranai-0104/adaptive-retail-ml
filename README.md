# Adaptive Retail Intelligence
Placeholder.

## Project overview
Placeholder.

## Live demo
- Service URL: https://adaptive-retail-ml.onrender.com
- Swagger UI: https://adaptive-retail-ml.onrender.com/docs

Note: Hosted on Render free tier; the first request after inactivity may take up to ~60 seconds while the container wakes.

```bash
curl https://adaptive-retail-ml.onrender.com/health
```

```bash
curl -X POST https://adaptive-retail-ml.onrender.com/reorder-recommendation \
  -H "Content-Type: application/json" \
  -d '{"on_hand_stock": 100}'
```

Caution: the request field is on-hand stock. Do not send stock with outstanding orders, because the rule assumes zero in-transit stock and will recommend a duplicate order. The rule also assumes a 2-day lead time.

## Dataset
Placeholder.

## Data cleaning decisions
| # | Issue | Decision | Evidence |
|---|---|---|---|
| 1 | Negative quantity without C prefix (1,336 rows) | Remove from customer data. Store in a separate adjustments table. | All 1,336 have no CustomerID |
| 2 | Cancellations (C invoices, 9,288 rows) | Not purchases. Used only as return measures, and only when matched to an earlier purchase. | 2,935 matched, 6,353 unmatched |
| 3 | Unmatched reversals (6,353) | Counted as "return activity with no visible purchase," a separate feature. Not subtracted from purchase history. | No earlier purchase in the data window |
| 4 | Zero-price lines (2,515 raw; 2,510 after deduplication; 40 with CustomerID) | Excluded from purchase counts, monetary value, and labels. Excluded from quantity features. | Only 40 have a customer, across 31 customers |
| 5 | Missing CustomerID (135,080 rows, 14.9% of revenue) | Excluded from all customer modules. Kept only for the product-demand RL module. | EDA |
| 6 | Exact duplicates | Drop duplicates, keep first. Confirmed by Check 4 in Step 1. | 10,062 duplicate rows with CustomerID |
| 7 | Extreme quantities (±74,215, ±80,995) | Keep both rows of each pair. They cancel in net measures. Log-transform quantity and monetary values for distance-based models. | Same-customer reversals, minutes apart |
| 8 | Non-product StockCodes (POST, DOT, C2, M, D, B, BANK CHARGES, AMAZONFEE, CRUK, gift_*) | Excluded from product-demand features. | EDA list |
| 9 | Partial final month | No label window may extend past 2011-12-09 12:50. | Data boundary |
| 10 | Straddling reversals (396 pairs) | Purchase stays in the cutoff snapshot. Reversal handled in the future window. | Section C |

Measured after deduplication: 2,843 rows match the exact codes and 34 match the gift_ prefix, 2,877 in total. Exact codes are matched case-sensitively.

Note: Row 502122 (12,540 units at price 0) is the example for rule 4.

Data reconciliation: the transactions count and the adjustments count sum to the deduplicated total: 535305 + 1336 = 536641.

## Time design
| Decision | Answer |
|---|---|
| Data span | 2010-12-01 08:26 to 2011-12-09 12:50 |
| Cutoff time | Start of day, 00:00:00 |
| Feature window | Expanding: all history from 2010-12-01 up to each cutoff. Early cutoffs have shorter histories. |
| Target window | 30 days after the cutoff |
| Train cutoffs | 2011-05-09, 2011-06-09, 2011-07-09 |
| Validation cutoff | 2011-08-09 |
| Test cutoff | 2011-10-09 |
| Split check | Each label window ends before the next split's cutoff. Latest label window ends 2011-11-08, inside the data. |
| Eligibility | At least one paid purchase before the cutoff: positive quantity, positive price, non-C invoice, CustomerID present |
| Label | 1 if at least one paid purchase falls in the target window, else 0. Gross: a purchase reversed inside the window still counts. |
| Why test cutoff is 2011-10-09 | 2011-11-09 is the latest valid cutoff, but its label window runs to the end of the data. 2011-10-09 leaves a margin. |

Reversals after the horizon do not affect the label.

## Results
Placeholder.

## Limitations
Placeholder.

## How to run
Placeholder.

### Jupyter kernel
The notebooks use a kernel named `adaptive-retail-ml`, installed with:

```bash
python3 -m ipykernel install --user --name adaptive-retail-ml --display-name "adaptive-retail-ml (.venv)"
```

The kernel is registered in the user's Jupyter directory and must be reinstalled on another machine.

## Phase 4 model notes
Scores from the balanced logistic model are rankings, not calibrated probabilities. On validation, predicted probabilities overstate observed repeat rates in the middle bands (for example, 0.65 predicted against 0.31 observed in the 0.6 to 0.7 band). Thresholds are chosen by minimising validation cost at the stated cost ratio; the analytic threshold c_fp/(c_fp+c_fn) assumes calibrated probabilities and is reported for comparison only. Validation-based threshold selection is optimistic for the reported validation metrics. The test split has not been used for any model choice.

## Phase 4 results

### Validation candidate comparison

| Candidate | PR-AUC | ROC-AUC | ECE | Brier | Threshold (5:1) | Cost (5:1) | Cost (2:1) | Cost (10:1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| soft_voting_raw | 0.576258 | 0.764074 | 0.028830 | 0.143935 | 0.18 | 1876.0 | 1057.0 | 2299.0 |
| extra_trees_tuned_raw | 0.575757 | 0.770710 | 0.039897 | 0.144459 | 0.20 | 1796.0 | 1062.0 | 2245.0 |
| random_forest_tuned_raw | 0.575330 | 0.763397 | 0.030830 | 0.144457 | 0.24 | 1863.0 | 1062.0 | 2316.0 |
| random_forest_raw | 0.574878 | 0.760706 | 0.029219 | 0.144638 | 0.21 | 1859.0 | 1065.0 | 2296.0 |
| extra_trees_raw | 0.573747 | 0.770745 | 0.047843 | 0.145634 | 0.19 | 1808.0 | 1063.0 | 2223.0 |
| unweighted_raw | 0.566930 | 0.762134 | 0.031723 | 0.146038 | 0.17 | 1875.0 | 1078.0 | 2270.0 |
| xgboost_raw | 0.564837 | 0.752590 | 0.021684 | 0.145889 | 0.20 | 1921.0 | 1066.0 | 2380.0 |
| soft_voting_isotonic | 0.559932 | 0.763389 | 0.028479 | 0.144534 | 0.18 | 1870.0 | 1056.0 | 2288.0 |
| random_forest_isotonic | 0.555123 | 0.759251 | 0.031387 | 0.145109 | 0.18 | 1877.0 | 1069.0 | 2429.0 |
| extra_trees_isotonic | 0.551789 | 0.766533 | 0.040319 | 0.144997 | 0.19 | 1854.0 | 1066.0 | 2295.0 |
| adaboost_raw | 0.548209 | 0.755967 | 0.121046 | 0.163099 | 0.29 | 1867.0 | 1090.0 | 2314.0 |
| xgboost_isotonic | 0.544094 | 0.751206 | 0.026264 | 0.146147 | 0.18 | 1941.0 | 1069.0 | 2428.0 |
| adaboost_isotonic | 0.531024 | 0.754499 | 0.011822 | 0.147563 | 0.15 | 1864.0 | 1085.0 | 2293.0 |

### Selection rule and outcome
- Calibration gate (`ECE <= 0.05` on validation): all candidates except `adaboost_raw` (`0.121046`) passed.
- Reference model B: `unweighted_raw` (`logistic_unweighted`, raw, `PR-AUC = 0.566930`).
- Best passing candidate C excluding B: `soft_voting_raw` (`PR-AUC = 0.576258`, `ECE = 0.028830`).
- Rule check: `PR-AUC(C) - PR-AUC(B) = 0.576258 - 0.566930 = 0.009328 <= 0.01`, so `unweighted_raw` is selected with frozen validation threshold `0.17` (analytic threshold `1/6 = 0.166667`).
- Note: the earlier pre-registered calibration comparison rule selected `unweighted_isotonic` (lowest ECE within `0.02` PR-AUC of the best candidate); the final Phase 4 choice follows this new selection rule (`unweighted_raw`).

### Test result for selected candidate (`unweighted_raw`, threshold `0.17`)

| Metric | Validation | Test |
|---|---:|---:|
| PR-AUC | 0.566930 | 0.566832 |
| ROC-AUC | 0.762134 | 0.724736 |
| ECE | 0.031723 | 0.040286 |
| Brier | 0.146038 | 0.173136 |
| Precision | 0.346240 | 0.390057 |
| Recall | 0.812912 | 0.771996 |
| F1 | 0.485636 | 0.518260 |
| True Negative | 1273 | 1370 |
| False Positive | 1165 | 1276 |
| False Negative | 142 | 241 |
| True Positive | 617 | 816 |
| Positive Rate | 0.237410 | 0.285444 |
| Cost (5:1) | 1875.0 | 2481.0 |

### Phase 4 limitations
- Validation was used for tuning (top-two selection), model choice, and threshold selection, so validation numbers are optimistic.
- Leave-one-cutoff-out calibration has a small look-ahead for the earliest fold (fitted on later train cutoffs).
- The 5:1 cost ratio is an assumption.
- Stacking is not implemented in this phase.
- The final model is fitted on the train split only.

### Reliability diagram provenance
This reliability diagram is regenerated from the saved logistic_unweighted pipeline (models/final_model.joblib) on validation rows. The Phase 4 MLflow run unweighted_raw did not log a calibration artifact. The regenerated metrics match the logged validation metrics to 1e-6, verified in Step 1 of this check.

## Phase 6: simulated inventory RL (limitations)
- The learned policies (Q-learning and SARSA) did NOT beat the (s, S) baseline under any tested setting. This is the result, reported as observed.
- The most likely cause is a training setup that is not yet adequate: 22 training episodes per learner, and a state that omits in-transit (pipeline) stock. These are candidate explanations, not tested conclusions.
- This does not show that tabular reinforcement learning fails for inventory control. It shows that this simple version does not beat a hand-tuned heuristic on this product and these assumptions.
- All results are simulated, on one historical demand path, with assumed costs (price, unit cost, holding rate, stockout multiplier, lead time).
- Validation tuning optimism: the chosen settings (q_learning alpha 0.2, gamma 0.9; sarsa alpha 0.2, gamma 0.9) have a standard deviation of roughly 3,000 across seeds and are not clearly better than their neighbours in the grid; selection among 18 noisy settings is optimistic, while the holdout was evaluated once with the frozen policy and not tuned.
- Holdout demand shift: higher holdout demand moves random reward from -637 on validation to -1,957 on holdout and (s, S) to -8,380; absolute holdout rewards are not comparable across periods, only within-holdout comparisons are meaningful.
- Validation benchmark caveat: the random policy is the best policy on validation, so the (s, S) rule is not a strong benchmark on this demand path.

## API (Phase 7)
- `GET /health`: returns service status, selected model name, artifact SHA-256 hashes, and git commit from the manifest.
- `POST /predict-repurchase`: predicts 30-day repurchase probability using the saved `unweighted_raw` pipeline and threshold `0.17`.
- `POST /segment`: transforms the 5 RFM features with the saved scaler and returns the K-Means cluster ID and segment name.
- `POST /anomaly-score`: computes the Isolation Forest unusual-behavior score and flags scores above the stored 95th-percentile threshold.
- `POST /reorder-recommendation`: recommends a baseline `(s, S)` order quantity (`s=270`, `S=593`, product `85099B`) from `on_hand_stock`.

Request field `on_hand_stock` is on-hand stock. The (s, S) rule uses inventory position = on-hand stock + in-transit stock, and this endpoint assumes zero in-transit stock. Do not send stock with outstanding orders; doing so will recommend a duplicate order. The rule assumes a 2-day lead time.

Evidence level: weak. The rule is chosen for transparency, not performance; it was not the best policy in Phase 6 validation.

## Phase 7: serving notes
- The anomaly flag rate is fixed at 5% by the percentile threshold. The flag rate is a property of the threshold, not of the data.

## Monitoring and retraining
- [Data drift report (2011-05-09 vs 2011-08-09)](reports/drift/drift_2011-05-09_vs_2011-08-09.html)
- [Retraining policy](docs/RETRAINING_POLICY.md)

The drift check compares two training-period snapshots; no production traffic has been monitored, and the retraining trigger is based on predicted-probability and positive-rate drift, with feature drift as a diagnostic.

## Dashboard
The Streamlit dashboard (`dashboard/app.py`) calls the live API at https://adaptive-retail-ml.onrender.com and reads stored reports only.

Run locally:
```bash
API_URL=http://127.0.0.1:8000 streamlit run dashboard/app.py
```

Caution: Enter on-hand stock only.
