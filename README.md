# Adaptive Retail Intelligence
Placeholder.

## Project overview
Placeholder.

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

## Phase 4 model notes
Scores from the balanced logistic model are rankings, not calibrated probabilities. On validation, predicted probabilities overstate observed repeat rates in the middle bands (for example, 0.65 predicted against 0.31 observed in the 0.6 to 0.7 band). Thresholds are chosen by minimising validation cost at the stated cost ratio; the analytic threshold c_fp/(c_fp+c_fn) assumes calibrated probabilities and is reported for comparison only. Validation-based threshold selection is optimistic for the reported validation metrics. The test split has not been used for any model choice.
