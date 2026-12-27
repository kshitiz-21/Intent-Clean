# Experimental restaurant sales missing-value models

This experiment uses the local synthetic Kaggle file attributed to Ahmed
Mohamed. See [data sources](data_sources.md#restaurant-sales-missing-value-experiment)
for the source, licence status, and raw SHA-256. Runtime W3 remains the
review-only delivery-duration estimator.

## Source profile

The CSV has 17,534 rows, zero duplicate rows and zero repeated Order IDs.
All 16,658 complete Price–Quantity–Order Total combinations reconcile
exactly using decimal arithmetic. Missing fields are empty strings.

| Column | Missing |
|---|---:|
| Order ID | 0 |
| Customer ID | 0 |
| Category | 0 |
| Item | 1,758 |
| Price | 876 |
| Quantity | 430 |
| Order Total | 430 |
| Order Date | 0 |
| Payment Method | 1,082 |

Of the rows, 882 lack Item alone, 446 lack Price and Item, and 430 lack
Price, Quantity, Item and Order Total. The isolated Price and Quantity
masks are controls. Payment Method missingness is separate.

## Protocol and holdout

Seed `20260420` was fixed before fitting. The split grouped by Order ID
and contains 10,520 train, 3,507 validation, and 3,507 test rows. The
experiment copied each eligible row, masked the pattern, and kept the
original observed target as the label. The masked fields and needed
inputs had to be present originally. A row can contribute to more than
one masking pattern, so supports across patterns are not additive.

The learned models never received Order Total, Order ID, Customer ID,
or a feature computed from a hidden value. Item models additionally
excluded Price and Category to avoid potential list-price and taxonomy
proxies for the missing item. They used calendar fields, Payment Method
and Quantity when observed. Numeric models used calendar fields and
Category, Item when exposed, and the other numeric input when exposed.
Only the separate arithmetic baseline inverted the documented total
formula. Order Total was never an imputation target.

Random forest, histogram gradient boosting, and ridge or logistic
regression used fixed settings and training-only preprocessing. The
numeric baselines were exact inversion, category median with an overall
fallback, and a training-only unambiguous Item-price lookup. The Item
baseline was the training mode. For Item, a candidate needed to beat the
mode by at least one percentage point and pass a paired exact test at
0.05/9 across the nine model-pattern comparisons. No candidate did.
The best validation accuracy was 6.27% for the Item-only and Price-and-Item
masks versus 5.85% for the mode. With all transaction values hidden,
the best was 6.01% versus 5.85%.

The best learned method per pattern was frozen using validation data.
The separate test command scored the candidates' frozen selections and the
baselines once. For Item, it recorded the frozen abstention decision
without scoring a disabled classifier. The detailed report includes every
validation candidate and test-method coverage, abstentions and support.
[Full results](../experiments/w3-restaurant-missing.json)

## Test results

Numeric errors are MAE in the dataset's units. Item results are accuracy.

| Mask / target | Selected method | Support | Coverage | Abstentions | Selected result | Best baseline |
|---|---|---:|---:|---:|---:|---|
| Price / Price | Ridge | 3,137 | 100% | 0 | 0.0022 | 0.0000 arithmetic and item-price lookup |
| Quantity / Quantity | Random forest | 3,137 | 100% | 0 | 1.1833 | 0.0000 arithmetic |
| Item / Item | Abstain | 3,018 | 0% | 3,018 | N/A | 5.93% mode |
| Price + Item / Price | Gradient boosting | 3,137 | 100% | 0 | 1.2305 | 0.0000 arithmetic |
| Price + Item / Item | Abstain | 3,018 | 0% | 3,018 | N/A | 5.93% mode |
| Price + Quantity + Item + Total / Price | Gradient boosting | 3,137 | 100% | 0 | 1.2317 | 1.1248 category median |
| Price + Quantity + Item + Total / Quantity | Ridge | 3,137 | 100% | 0 | 1.1833 | 1.1833 category median |
| Price + Quantity + Item + Total / Item | Abstain | 3,018 | 0% | 3,018 | N/A | 5.93% mode |

All listed best baselines had 100% coverage on their row. Arithmetic
abstains when an operand is unavailable. Item-price lookup abstains
when the Item is hidden or when the target is not Price. Neither the
perfect arithmetic controls nor the lookup results establish
accuracy on unlabelled real transactions.

**Decision:** Keep the artifact experimental. No selected learned model
beat all applicable baselines. The frozen runtime W3 reproduced 11.5471
minutes MAE and 0.502046 normalized MAE on 9,272 existing synthetic
validation cases, including 7,526 with a known missing-duration target.
It proposed 6,739 estimates. The comparison reuses the original benchmark's
fitting IQR for normalization. These experiments do not estimate delivery
duration, so this is a check of the existing worker and does not show
that a replacement would transfer. The registry and runtime worker
were untouched.

## Reproduction

From the root with the pinned Python environment active:

```sh
python -m training.restaurant_missing profile
python -m training.restaurant_missing develop
python -m training.w3_validation --output data/external/restaurant_sales/experiment/w3-reference.json
python -m training.restaurant_missing test
python -m pytest -q
```

The local experiment directory is
`data/external/restaurant_sales/experiment/`. It holds the Order ID split,
frozen models (`experimental.joblib`), validation selection, results, and
one-time test receipt. The frozen artifact SHA-256 is
`ca95bab2b3ccc8b81fbca719ac7a4fe8c5f6710b18ba1add3a903fe0b8c4ccaf`.
The test command refuses to score an already tested run. The synthetic
test split and Mendeley data were outside the experiment.
