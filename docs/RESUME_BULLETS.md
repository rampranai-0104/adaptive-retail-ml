Resume bullets. Every number below is measured and appears in the README or docs/MODEL_CARD.md. Each bullet can be explained from the method in the project.

1. Built a leakage-tested supervised pipeline predicting 30-day customer repurchase on 3,197 customers at the reference cutoff, with point-in-time features and cutoff-based splits, and selected a logistic model by a pre-registered rule on validation (test PR-AUC 0.566832). [Results; Phase 4 results]
2. Compared candidate classifiers, including tree ensembles and a soft-voting ensemble, under identical features, splits, and metrics, and found a simple logistic model within 0.01 PR-AUC of the best candidate. [Phase 4 results, validation candidate comparison]
3. Segmented 3,197 customers with K-Means at k=2 selected by a pre-registered size and silhouette rule, reproduced the stored segments exactly (adjusted Rand index 1.0), and flagged unusual behaviour with Isolation Forest and LOF, which agreed on 25 of their top 50. [Results, Phase 5]
4. Built a cleaning layer that separated 1,336 stock adjustments from customer transactions and reconciled 536641 deduplicated rows with a SHA-256 manifest. [Data cleaning decisions; Dataset]
5. Deployed a FastAPI service on Render with five endpoints, artifact hash verification at startup, and a live health endpoint reporting its deployed commit; added a Streamlit dashboard calling the API. [API (Phase 7); Live demo]
6. Wrote a drift check and a retraining policy with a revised trigger that excludes a time-trending feature and counts a duplicated pair once, and documented that the check covers training-period snapshots only. [Monitoring and retraining; docs/RETRAINING_POLICY.md]

## Also built, not claimed as results
- Simulated inventory reinforcement learning (`src/rl/`): Q-learning and SARSA agents were evaluated on one historical product demand path, and neither learner beat the `(s, S)` heuristic; reported honestly as a negative simulated result rather than a policy improvement.
- Calibration analysis: output probabilities from the selected `unweighted_raw` model overstate observed repeat rates in the middle probability bands, so scores are used as rankings rather than calibrated probabilities.

## Claims to avoid
- Do not claim production monitoring: no production traffic was monitored and there are no live realized labels; the drift check compares two training-period snapshots only.
- Do not claim real-world inventory savings: the reinforcement learning results are simulated on one product's historical demand path with assumed costs.
- Do not claim repeated test-set validation: the held-out test split (`2011-10-09`) was used once after model and threshold selection were locked.
- Do not claim user validation of the UI: the Streamlit dashboard has not been independently user-tested.
