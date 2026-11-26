"""Stock 3 - a curved formula, and one test value that is off the chart.

What the data is: all ten features are uniform between 0 and 1, and
    price = 250 + 20*sin(pi*x1*x2) + 40*(x3 - 0.5)^2 + 20*x4 + 10*x5 + noise (sd about 3).
x6 to x10 do nothing at all.

The trap: the test row has x8 = 3.70, eleven standard deviations outside the 0-1 range.
It looks alarming, but x8 has no effect on price anywhere in the training data, so the
safest reading is that it is a decoy. A straight-line model also misses the curves
(its error is about 5.7 instead of 3).

Residual risk: nobody can check what x8 does at 3.7, because no training row goes there.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show


def design(d, with_decoys=False):
    cols = [np.ones(len(d)), np.sin(np.pi * d.x1 * d.x2), (d.x3 - 0.5) ** 2, d.x4, d.x5]
    if with_decoys:
        cols += [d.x6, d.x7, d.x8, d.x9, d.x10]
    return np.column_stack(cols)


def solve():
    train, test = load(3)
    y = train["price"].values
    print("x8 in training: min %.2f max %.2f | test x8 = %.2f" % (train.x8.min(), train.x8.max(), test.x8[0]))

    # Do the five 'spare' features matter? Fit them too and look at their t-values.
    b_all, cov_all, _, _ = ols(design(train, True), y)
    t = b_all / np.sqrt(np.diag(cov_all))
    print("t-values of x6..x10 (|t| < 2 means no evidence of any effect):", show(["x6", "x7", "x8", "x9", "x10"], t[5:]))

    b, cov, r, sigma = ols(design(train), y)
    print("weights:", show(["intercept", "sin(pi*x1*x2)", "(x3-0.5)^2", "x4", "x5"], b))
    pred, se_mean, total = predict_with_error(design(test)[0], b, cov, sigma)
    print(f"noise sd {sigma:.3f}, fit uncertainty at the test row {se_mean:.3f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=3, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Curved formula in x1..x5. Test x8 = 3.70 is out of range but x8 has no effect: decoy.")


if __name__ == "__main__":
    report(solve())
