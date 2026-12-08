# Humanitarian underfunding: sector or country?

Advanced Data Analytics, HEC Lausanne, autumn 2026. Author: Erin Anzallo.

Humanitarian organisations often warn that some sectors, such as education and protection,
are chronically underfunded. This project tests whether the underfunding of UN humanitarian
appeals depends more on the sector or on the characteristics of the country (GDP per capita,
government effectiveness, humanitarian attention), using a logistic regression compared with
gradient boosting. The unit of observation is one sector of one appeal in one year
(7,413 rows, 83 countries, 740 appeals, 19 sectors, 2000–2025); a row is underfunded when
it receives less than 50% of its requirements.

## How to run

1. Install the packages (Python 3.12; versions pinned in `requirements.txt`):
   ```
   pip install -r requirements.txt
   ```
2. Run the notebooks in `code/` in this order, each from top to bottom
   (Restart Kernel and Run All Cells):

   | Notebook | What it does | Running time |
   |---|---|---|
   | `01_get_data.ipynb` | Downloads the ReliefWeb counts only if `data/raw/reliefweb_counts.csv` does not exist and an appname is set in `.env`; otherwise it uses the saved file (see below) | about 30 seconds |
   | `02_clean.ipynb` | Cleans the OCHA data, merges country characteristics (t−1) and saves the analysis tables | a few seconds |
   | `03_explore.ipynb` | Descriptive statistics and figures: funding rate, underfunding by sector, over time and by quintile of country characteristics | about 15 seconds |
   | `04_logistic_regression.ipynb` | Logistic regressions (sector vs country characteristics), sector effects, country-grouped cross-validation (repeated on 20 splits), appeal-grouped cross-validation with country fixed effects, error analysis | about 3 minutes |
   | `05_gradient_boosting.ipynb` | Gradient boosting with nested country-grouped cross-validation, comparison with the logistic regression (repeated on 10 splits), permutation importance, partial dependence | about 13 minutes |
   | `06_robustness.ipynb` | 15 versions of the main analysis (thresholds, variables, samples, an alternative allocation of unattributed funding), sector × period interaction, country and appeal fixed effects | about 1 minute |
   | `07_figures.ipynb` | All figures and LaTeX tables of the paper, from the saved results; no model is estimated | about 10 seconds |

   Total: about 20 minutes on the Nuvolos workspace. Notebooks 02 to 06 must be run before 07,
   which only reads their results.

`code/helpers.py` holds the functions used by several notebooks (country and appeal folds,
cross-validation of the logit, sector effects, figure style). The country folds are built
by this code, not by scikit-learn, so the results do not depend on the scikit-learn version.

### ReliefWeb appname

The ReliefWeb counts are already saved in `data/raw/reliefweb_counts.csv`, so all notebooks
run without any API access: without an appname, `01_get_data.ipynb` simply uses the saved file,
and it never overwrites it.

To download the counts again, delete `data/raw/reliefweb_counts.csv` and set a ReliefWeb API
appname (request one at https://reliefweb.int/help/api) in a file `.env` at the root of the
repository:

```
RELIEFWEB_APPNAME=your_appname
```

This file is listed in `.gitignore` and is never committed.

## Data

All raw data are in `data/raw/` and are never modified by hand.

| File | Source | Content | Downloaded | Licence / terms |
|---|---|---|---|---|
| `fts_globalcluster.csv` | OCHA Financial Tracking Service, via the Humanitarian Data Exchange (HDX), dataset "Global – Requirements and Funding Data", file `fts_requirements_funding_globalcluster_global.csv` | Requirements and funding of UN humanitarian appeals by global cluster (sector), country and year | 11 November 2026 | CC BY-IGO |
| `wgi.csv` | World Bank, Worldwide Governance Indicators (DataBank) | Government Effectiveness: Estimate; Control of Corruption: Estimate; all countries | 11 November 2026 | CC BY 4.0 |
| `wdi_gdppc.csv` | World Bank, World Development Indicators (DataBank) | GDP per capita (constant 2015 US$); all countries | 11 November 2026 | CC BY 4.0 |
| `reliefweb_counts.csv` | ReliefWeb API (UN OCHA), produced by `code/01_get_data.ipynb` | Number of reports per primary country and year, 1999–2025 | 11 November 2026 | ReliefWeb API terms: anyone may use the API; only counts of reports are stored here, no report content |

## Repository structure

```
code/                     notebooks, one per stage, and helpers.py
data/raw/                 raw data (see above)
data/processed/           cleaned data produced by 02_clean.ipynb
results/                  everything computed by the notebooks, one folder per notebook:
  03_explore/               fig_*.pdf (figures) and table_*.csv (tables)
  04_logistic_regression/
  05_gradient_boosting/
  06_robustness/
paper/                    what goes into the paper, produced by 07_figures.ipynb:
  figures/                  fig1 to fig8 (.pdf)
  tables/                   table1 to table7 (.tex, booktabs)
paper.pdf                 research paper
```

### Figures and tables of the paper

| File in `paper/` | Content | Results from |
|---|---|---|
| `figures/fig1_underfunded_by_sector.pdf` | Share of underfunded rows by sector | 02 (data) |
| `figures/fig2_underfunded_over_time.pdf` | Share of underfunded rows over time, four key sectors | 02 (data) |
| `figures/fig3_underfunded_by_quintile.pdf` | Underfunding by quintile of each country characteristic | 02 (data) |
| `figures/fig4_sector_effects.pdf` | Sector effects vs Food Security (logit, model 3) | 04 |
| `figures/fig5_permutation_importance.pdf` | Permutation importance in gradient boosting | 05 |
| `figures/fig6_sector_period_shares.pdf` | Observed underfunding by sector, 2000–2012 vs 2013–2025 | 06 |
| `figures/fig7_sector_effects_within_appeal.pdf` | Sector effects across appeals and within the same appeal | 06 |
| `figures/fig8_partial_dependence.pdf` | Partial dependence of gradient boosting: sector by year, attention | 05 |
| `tables/table1_cleaning_steps.tex` | Rows kept at each cleaning step | 02 |
| `tables/table2_model_comparison.tex` | Fit and cross-validated AUC of the models (by country and by appeal) | 04 |
| `tables/table3_country_effects.tex` | Effects of the country characteristics | 04 |
| `tables/table4_robustness.tex` | Robustness checks | 06 |
| `tables/table5_fixed_effects.tex` | Linear probability model with country fixed effects | 06 |
| `tables/table6_boosting_vs_logit.tex` | Logit, logit with sector trends and gradient boosting (10 splits) | 05 |
| `tables/table7_rows_and_dollars.tex` | Underfunding by sector in rows and in dollars | 02 (data) |

## Use of AI

All choices were made by me, Erin Anzallo. The code was written with Claude (Anthropic), 
and reviewed, run and checked by me. Each notebook and `helpers.py`
says at the top what Claude was asked to produce; the paper describes this use in an
appendix.

## Licence

Code: MIT licence (see `LICENSE`). Data: see the licence or terms of each source in the table above.