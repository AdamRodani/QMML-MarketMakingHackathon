"""Stock 8 - the missing file, and a product that explodes.

What the data is:
    price = 80 + 8*m1 - 5*m2 + 2*x1 + 1*x4 + 1.5*x2*x3 + noise (sd about 5)
m1 and m2 are NOT in the stock 8 files. They are in "datasets/Copy of export.csv",
which matches stock 8 by uid (14,400 of the 15,000 training rows, plus the test row).
x5 to x12 do nothing.

Trap 1: without m1 and m2 the twelve x columns explain almost nothing (error about 10.8).
With them the error halves.

Trap 2: x2 and x3 only matter multiplied together. Each alone has zero correlation with
price. In the test row every x is about +-4.5 to 5: x2 = -4.94 and x3 = -4.77, so their
product is +23.6 and adds about 35 pounds. The prediction ends up near 147, above every
price in training (max 124).

Residual risk: in training the product x2*x3 never goes beyond +-8.4. Up to there the
effect is a clean straight line in the product (checked below), but 23.6 is nearly three
times further than any row can confirm.

A wider search of all 364 three-way products found two with borderline t-values
(x1*x4*x5 at 3.6 and x4*x6*x7 at 3.1), about what chance produces among that many tries.
Because every x in the test row is near +-5, a three-way product there is about 100, so
even those tiny weights would add 13 to 17 pounds if they were real. Both push the price
UP, which is the safe direction for a buyer. See stress_test.py for the numbers.
"""
import numpy as np
import pandas as pd
from common import DATA, load, ols, predict_with_error, notebook_baseline, report, show

NAMES = ["intercept", "x1", "x4", "m1", "m2", "x2*x3"]


def design(d):
    return np.column_stack([np.ones(len(d)), d.x1, d.x4, d.m1, d.m2, d.x2 * d.x3])


def solve():
    train, test = load(8)
    extra = pd.read_csv(DATA / "Copy of export.csv")
    joined = train.merge(extra, on="uid")                 # training rows that have m1, m2
    test_j = test.merge(extra, on="uid", how="left")
    print(f"export file matches {len(joined)} of {len(train)} training rows; test row m1 = {test_j.m1[0]:.3f}, m2 = {test_j.m2[0]:.3f}")
    y = joined["price"].values

    _, _, _, s_x = ols(np.column_stack([np.ones(len(train))] + [train[f"x{i}"] for i in range(1, 13)]), train.price.values)
    _, _, r_lin, s_lin = ols(design(joined)[:, :5], y)
    b, cov, r, sigma = ols(design(joined), y)
    print(f"error sd: x columns only {s_x:.2f} -> add m1, m2 {s_lin:.2f} -> add x2*x3 {sigma:.2f}")
    print("weights:", show(NAMES, b))

    # Is the effect really a straight line in the product? Average leftover (before the product term) per bucket.
    prod = (joined.x2 * joined.x3).values
    print("product x2*x3 bucket -> average leftover price / average product (should all be near 1.5):")
    for lo, hi in ((-9, -4), (-4, -2), (-2, -1), (1, 2), (2, 4), (4, 9)):
        m = (prod > lo) & (prod <= hi)
        print(f"   ({lo:>2}, {hi:>2}]: {r_lin[m].mean() / prod[m].mean():.2f}   ({int(m.sum())} rows)")
    print(f"largest |x2*x3| in training {np.abs(prod).max():.1f}; test row {float(test_j.x2[0] * test_j.x3[0]):.1f}")

    a = design(test_j)[0]
    print("test row pieces:", show(NAMES, a * b))
    pred, se_mean, total = predict_with_error(a, b, cov, sigma)
    print(f"noise sd {sigma:.2f}, fit uncertainty at the test row {se_mean:.2f}; highest training price {train.price.max():.2f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=8, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Needs m1, m2 from 'Copy of export.csv' and the x2*x3 product (+35 at the test row). "
                     "Product is ~3x beyond the training range: extrapolation risk.")


if __name__ == "__main__":
    report(solve())
