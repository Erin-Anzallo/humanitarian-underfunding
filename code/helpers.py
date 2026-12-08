"""Functions used in several notebooks of the project.

All choices were made by me, Erin Anzallo.
Code written with Claude (Anthropic), asked to produce: helper functions to find the
repository folder, read World Bank exports, standardise variables, build country- and
appeal-grouped cross-validation folds, cross-validate a logistic regression, compute
sector effects with delta-method standard errors, and set a common figure style.
Reviewed, run and checked by me; see the appendix of the paper.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd


# Files and data

def find_root():
    """Find the repository folder (the one containing data/raw and code/), 
    whatever folder Jupyter started the kernel in."""
    def is_root(folder):
        return (folder / "data" / "raw").is_dir() and (folder / "code").is_dir()

    starts = []
    notebook = os.environ.get("JPY_SESSION_NAME")  # path of the notebook, set by JupyterLab
    if notebook:
        starts.append(Path(notebook).resolve().parent)
    starts.append(Path.cwd())

    # 1. The start folder or one of its parents
    for start in starts:
        for folder in [start, *start.parents]:
            if is_root(folder):
                return folder

    # 2. Subfolders of the current folder, up to two levels down
    cwd = Path.cwd()
    for folder in [*cwd.glob("*"), *cwd.glob("*/*")]:
        if folder.is_dir() and is_root(folder):
            return folder

    raise FileNotFoundError(
        "Repository folder not found: open the notebook from the code/ folder.")


def read_worldbank(path):
    """Read a World Bank DataBank CSV export (years in columns) and return a
    long table with one row per country, year and series:
    countryCode, year, series, value."""
    df = pd.read_csv(path)

    # The last lines of the export are notes, with no series code: drop them
    df = df.dropna(subset=["Series Code"])

    # Year columns look like "2010 [YR2010]"
    year_cols = [c for c in df.columns if c[:4].isdigit()]
    long = df.melt(id_vars=["Country Code", "Series Code"], value_vars=year_cols,
                   var_name="year", value_name="value")

    long["year"] = long["year"].str[:4].astype(int)
    # Missing values are written ".." in DataBank exports
    long["value"] = pd.to_numeric(long["value"].replace("..", pd.NA), errors="coerce")
    return long.rename(columns={"Country Code": "countryCode",
                                "Series Code": "series"})


def standardize(data, columns):
    """Return a copy of data with, for each column, a new column <name>_std
    (mean 0, standard deviation 1), so that effects read as "+1 standard deviation"."""
    data = data.copy()
    for col in columns:
        data[col + "_std"] = (data[col] - data[col].mean()) / data[col].std()
    return data


# Cross-validation

def country_folds(df, n_folds=5, seed=None):
    """Assign each row to one of n_folds cross-validation folds, keeping all rows
    of a country in the same fold. Countries are taken from the largest to the
    smallest (seed=None) or in a random order (seed = an integer), and each one goes
    to the fold that has the fewest rows so far, so that folds have similar sizes.
    Written without scikit-learn so that the folds are the same with every version."""
    sizes = df.groupby("countryCode").size()             # sorted by country code
    if seed is None:
        order = sizes.sort_values(ascending=False, kind="stable").index
    else:
        order = np.random.default_rng(seed).permutation(sizes.index)
    load = [0] * n_folds
    fold_of = {}
    for code in order:
        k = int(np.argmin(load))                         # first fold with fewest rows
        fold_of[code] = k
        load[k] += sizes[code]
    return df["countryCode"].map(fold_of).to_numpy()


def appeal_folds(df, n_folds=5, seed=0):
    """Assign each row to one of n_folds folds, keeping all rows of an appeal
    together and spreading the appeals of each country over the folds: inside each
    country the appeals are numbered in a random order and
    fold = (number + random shift) mod n_folds. A country with at least two
    appeals is therefore always seen in training."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for country, appeals in df.groupby("countryCode")["id"].unique().items():
        shift = rng.integers(n_folds)
        for number, appeal in enumerate(rng.permutation(appeals)):
            fold_of[appeal] = (number + shift) % n_folds
    return df["id"].map(fold_of).to_numpy()


def logit_cv(formula, data, folds, known=None):
    """Predicted probability of each row from a logistic regression estimated on
    the other folds only. With known="countryCode", rows whose country is not in
    the training folds are left empty (NaN), so that a model with country fixed
    effects can be compared with the others on the same rows."""
    import statsmodels.formula.api as smf
    # Same k-fold loop as the course example k-fold_cross_validation.py (Lectures 3
    # and 4): fit on the training folds, predict the test fold. The folds group whole
    # countries instead of KFold(shuffle=True), so that the model is always evaluated
    # on countries it has never seen.
    pred = pd.Series(np.nan, index=data.index)
    for k in np.unique(folds):
        train, test = data[folds != k], data[folds == k]
        if known is not None:
            test = test[test[known].isin(train[known])]
        model = smf.logit(formula, data=train).fit(disp=False, maxiter=200)
        pred[test.index] = model.predict(test)
    return pred


# Results

def sector_effects(model, data, reference="Food Security", column="cluster"):
    """Average effect of each sector compared with the reference sector, in
    percentage points, for a logistic regression estimated with a formula.
    Every row is set to the sector, then to the reference sector, and the
    predicted probabilities are compared; standard errors by the delta method,
    using the model's (country-clustered) covariance matrix."""
    from patsy import build_design_matrices
    from scipy.stats import norm

    # Design of the model (its name differs between statsmodels versions)
    design = getattr(model.model.data, "design_info", None) or model.model.data.model_spec
    beta, cov = model.params.values, model.cov_params().values

    def predict(sector):
        X = np.asarray(build_design_matrices([design], data.assign(**{column: sector}))[0])
        p = 1 / (1 + np.exp(-X @ beta))
        return p, X * (p * (1 - p))[:, None]   # probabilities and their derivative

    p_ref, d_ref = predict(reference)
    rows = {}
    for sector in sorted(set(data[column]) - {reference}):
        p, d = predict(sector)
        effect = (p - p_ref).mean()
        gradient = (d - d_ref).mean(axis=0)
        se = np.sqrt(gradient @ cov @ gradient)
        rows[sector] = {"Effect (pp)": 100 * effect,
                        "95% CI, low": 100 * (effect - 1.96 * se),
                        "95% CI, high": 100 * (effect + 1.96 * se),
                        "p-value": 2 * (1 - norm.cdf(abs(effect / se)))}
    return pd.DataFrame(rows).T


# Figures

# Colours used in every figure (fixed order for up to 4 series)
BLUE = "#2a78d6"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, GREY, LIGHT = "#0b0b0b", "#52514e", "#c8c8c4"


def set_style():
    """Same look for every figure: light grid, no top/right frame, grey axes."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": GREY, "ytick.color": GREY,
        "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
    })