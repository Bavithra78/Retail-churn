# Customer Segmentation and Churn Prediction: Final Report

## Problem
Acquisition is costly and retention unpredictable. This project finds which customers are valuable and which are likely to stop buying.

## Data
UCI Online Retail: 541,909 rows, December 2010 to December 2011. After removing exact duplicates (0.97%), 536,641 rows remain. Valid sales total about GBP 10.6 million across 19,960 orders.

- 25% of rows have no customer ID (about 16% of revenue). They stay in sales reporting and are excluded from customer modelling.
- 9,251 cancellation rows are flagged and excluded from sales totals.
- Extreme quantity and price values are capped at the 99.9th percentile in separate columns.

## Segments (K-Means on RFM, k=4)
| Segment | Customers | Median recency (days) | Median orders | Revenue share | Action |
|---|---|---|---|---|---|
| Champions | 701 | 8 | 10 | 64.6% | Early access and loyalty rewards; avoid blanket discounts |
| At Risk | 1,190 | 53 | 4 | 23.5% | Win-back email with personalised offer within 2 weeks |
| Lost / Hibernating | 1,631 | 173 | 1 | 6.6% | Low-cost seasonal campaigns only |
| Recent / Promising | 816 | 16 | 2 | 5.3% | Second and third order incentives, product recommendations |

## Churn model
Definition: no purchase in the 60 days after 11 October 2011. Population: 3,741 customers, churn rate 52.4%.

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.754 | 0.737 | 0.696 | 0.774 | 0.733 |
| Random Forest (selected by CV) | 0.756 | 0.735 | 0.682 | 0.774 | 0.725 |

Out-of-time ROC-AUC (trained on an earlier period): 0.740.

**Target status:** the 0.75 ROC-AUC target is met in cross-validation but not on the held-out test set (0.735). The two models are practically equal.

## Recommendations
1. Put retention budget on At Risk customers first: large historic revenue and still reachable.
2. Within the high-risk list, rank by past spend. Most high-risk customers are low-value Lost ones.
3. Protect Champions: 701 customers produce almost two thirds of identified revenue.
4. Capture customer IDs at checkout; guest sales cannot be targeted.

## Limitations
- One year of data, so yearly seasonality cannot be separated from churn. The label window includes the pre-Christmas peak.
- Mostly UK and many wholesale buyers; results may not transfer to other D2C retailers.
- k=4 is a business choice; silhouette favours k=2.
- Better performance likely needs longer history or marketing and browsing data.
