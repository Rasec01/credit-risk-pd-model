# Credit Risk PD Model

A probability-of-default (PD) model for companies, built and validated the way a bank's credit-risk and model-validation teams work: a transparent scorecard as the main model, a machine-learning challenger, and an automatically generated validation report.

## What it does

**1. Scorecard (main model)**
- Each financial ratio is split into five ranges (quantiles of the development sample; missing values get their own range). Neighbouring ranges are merged until the default rate moves in one direction only, so every step in the scorecard makes sense to a credit officer.
- Each range is replaced by its **weight of evidence**, WoE = ln(% of non-defaulters / % of defaulters). Positive means safer than average, negative means riskier.
- Ratios are kept by **information value** (IV ≥ 0.1, up to 10 ratios), skipping any ratio correlated above 0.7 with a stronger one.
- A logistic regression on the WoE values gives the PD. Ratios with the wrong sign, or that move the score by fewer than five points, are dropped.
- The model is turned into **points**: 600 points at odds of 50:1, and 20 more points each time the odds double. `points_table.csv` lists the points for every range, so anyone can score a firm by hand.

**2. Challenger**
- Gradient boosting on the raw ratios, with SHAP to show what drives it. It handles missing values and non-linear effects on its own; the question is whether it ranks firms enough better to justify being harder to explain.

**3. Validation report** (`outputs/validation_report.md`, on the test sample)

| Check | Measure | What it answers |
|---|---|---|
| Discrimination | AUC, Gini, KS | Does the model rank defaulters above non-defaulters? |
| Calibration | Predicted vs observed PD by decile, Brier score, Hosmer-Lemeshow test | Are the PDs right in level, not just in order? |
| Stability | Population stability index (PSI) of the score | Does the score distribution shift between samples? |
| Rating grades | Default rate in grades 1 (safest) to 7, with a 95% upper limit | Do default rates rise steadily, and how sure are they? |
| Comparison | Scorecard vs challenger Gini on 20 random splits, plus a bootstrap range | Is the more complex model worth it, or was it one lucky split? |

The report ends with plain-language findings and the model's limitations.

**No leakage.** Ranges, weights of evidence, variable selection, the model and the grade boundaries are all set on the development sample (70%); the test sample (30%) is only scored.

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py      # Taiwanese company bankruptcies, UCI (6,819 firms, 95 ratios)
python main.py                       # report and charts in outputs/ (about a minute; --splits 0 skips the 20 splits)
```

Your own data works too: a CSV with numeric ratios and a `default` column (1 = defaulted, 0 = not), passed with `--data`.

## Results

UCI Taiwanese bankruptcy data: 6,819 firms, 3.2% defaulted, split 70/30 with the same default rate in both parts. All figures are on the 2,046-firm test sample.

| | Scorecard | Challenger (gradient boosting) |
|---|---|---|
| AUC | 0.923 | 0.953 |
| Gini | 0.845 | 0.905 |
| 95% range of the Gini (bootstrap) | 0.79 to 0.89 | 0.87 to 0.93 |
| **Gini over 20 random splits, mean (standard deviation)** | **0.852 (0.020)** | **0.879 (0.026)** |
| KS | 0.708 | 0.797 |
| Brier score | 0.0249 | 0.0225 |

- **Is the challenger worth it?** It ranks firms better, but this split flatters it: the gap here is 0.06, and over 20 splits it averages 0.03, with the challenger ahead in 16. For that gain a bank would give up a score that can be added up by hand.
- **Variables:** six ratios. Persistent EPS carries the most weight (99 points between its best and worst range), followed by borrowing dependency, the quick ratio, current liabilities to equity and non-industry income (32 to 39 points each), and net value growth (10).
- **The price of a scorecard that is easy to explain:** merging ranges lowered the average Gini over the 20 splits from 0.857 to 0.852. Dropping the variables that barely move the score cost nothing.
- **Calibration:** Hosmer-Lemeshow statistic 9.26 (p = 0.51), so predicted and observed default rates agree across ten risk groups.
- **Stability:** population stability index of 0.004 between the development and test samples.
- **Rating grades:** grades 1 to 5 have three defaults among 1,466 firms, grade 6 defaults at 4.3% and grade 7 at 18.1%. Grade 3 has one default and grade 4 none, which is within chance. A grade with no defaults still isn't risk-free: the 95% upper limit for grade 1 is 0.8%.

![ROC curve](docs/roc.png)

![Default rate by grade](docs/grades.png)

## Tests

```bash
pytest
```

The tests check the sign and size of the weight of evidence, that ranges are learned from development data only, that the scorecard picks the true drivers with the expected signs, that the points table adds up to the score, that a higher score always means a lower PD, that PSI and Hosmer-Lemeshow behave as expected, that default rates move in one direction within every ratio, that weak and wrong-signed variables are dropped, and that a full run writes the report.

## Project structure

```
├── main.py                  # runs everything and writes the report
├── scripts/download_data.py
├── src/
│   ├── data.py              # load, clean names, stratified split
│   ├── scorecard.py         # binning, WoE/IV, selection, logistic regression, points
│   ├── challenger.py        # gradient boosting and SHAP
│   ├── validation.py        # Gini, KS, calibration, Hosmer-Lemeshow, PSI, grades, findings
│   ├── stability.py         # repeated random splits and bootstrap ranges
│   └── report.py            # charts and the Markdown report
└── tests/test_pd_model.py
```

## Limitations

- The public data has no dates, so the test sample is a random hold-out rather than a later period.
- Default means a bankruptcy filing, not the 90-days-past-due definition used under Basel rules.
- PDs reflect this sample's default rate and would be recalibrated to a portfolio's long-run rate before use.
- With 66 defaults in the test sample, the order of grades 1 to 5 can't really be tested. A bank would set a minimum PD for them.
- The 20 splits reuse the same 6,819 firms, so they show how much one split matters, not how the model would do on new firms.

## Data

Liang, D., Lu, C.-C., Tsai, C.-F. and Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction. *European Journal of Operational Research*, 252(2). UCI Machine Learning Repository, id 572.

## License

MIT
