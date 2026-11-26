"""Shared helpers for the ten stock scripts.

Every stock_XX.py has a solve() function that returns a dict:
    stock       1..10
    prediction  best guess of the test row's price (in pounds)
    sigma       1-standard-deviation error for THIS test row (noise + model error)
    sigma95     (optional) half-width that covers 95%; defaults to 2*sigma. Set when tails are fat.
    baseline    what the starter-notebook recipe would predict
    baseline_rmse  the validation RMSE that recipe would report
    note        one line on what the trap was
Run one stock:   python3 solutions/stock_04.py
Run all ten:     python3 solutions/run_all.py      (writes solutions/predictions.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "datasets"


def load(k):
    """Return (train, test) for stock k."""
    return pd.read_csv(DATA / f"stock_{k}_train.csv"), pd.read_csv(DATA / f"stock_{k}_test.csv")


def ols(A, y):
    """Least squares. Returns coefficients, their covariance matrix, residuals and sigma."""
    A = np.asarray(A, float)
    XtXi = np.linalg.inv(A.T @ A)
    b = XtXi @ A.T @ y
    r = y - A @ b
    s2 = r @ r / (len(y) - A.shape[1])
    return b, XtXi * s2, r, np.sqrt(s2)


def predict_with_error(a, b, cov, noise_sd):
    """Prediction at design row `a`, with (se of the fitted mean, total 1-sigma error)."""
    a = np.asarray(a, float)
    se_mean = float(np.sqrt(a @ cov @ a))
    return float(a @ b), se_mean, float(np.hypot(se_mean, noise_sd))


def notebook_baseline(train, test):
    """The starter-notebook recipe: plain linear regression on the numeric columns,
    error measured on a 20% hold-out. Missing values are filled with the training mean.
    This is roughly what a team that just re-runs the notebook will quote from."""
    cols = [c for c in train.columns if c not in ("uid", "price") and pd.api.types.is_numeric_dtype(train[c])]
    means = train[cols].mean()
    X, y = train[cols].fillna(means), train["price"]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=0)
    rmse = float(np.sqrt(np.mean((yb - LinearRegression().fit(Xa, ya).predict(Xb)) ** 2)))
    pred = float(LinearRegression().fit(X, y).predict(test[cols].fillna(means))[0])
    return pred, rmse


def show(names, values):
    """Pretty dict of name -> rounded value, for printing fitted weights."""
    return {n: round(float(v), 3) for n, v in zip(names, values)}


def report(res):
    p, s = res["prediction"], res["sigma"]
    w = res.setdefault("sigma95", 2 * s)
    print("=" * 66)
    print(f"  STOCK {res['stock']}")
    print(f"  prediction   £{p:.2f}")
    print(f"  1-sigma      £{s:.2f}   (68% band £{p - s:.2f} to £{p + s:.2f}, 95% band £{p - w:.2f} to £{p + w:.2f})")
    print(f"  notebook recipe would say £{res['baseline']:.2f} with RMSE £{res['baseline_rmse']:.2f}")
    print(f"  {res['note']}")
    print("=" * 66)
    return res
