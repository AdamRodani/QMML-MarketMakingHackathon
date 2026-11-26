"""Stock 6 - the answer lies in a gap nobody has seen.

What the data is:
    price = 900 - 1.5*(x3 - 21.4)^2 + 6*x1 - 4*x2 + 3*x4 + noise (sd about 6)
x5 does nothing.

The trap: x3 only takes values 4-10 or 34-40 in training. Nothing in between. The test
row has x3 = 21.4, the middle of the gap, which is exactly the top of the hill. The highest
training price is about 735; the formula says about 906 here.
Tree models (random forest, gradient boosting) cannot predict above anything they have
seen, so they say about 690. A straight line says about 560.

Why I trust the curve: each side of the gap, fitted completely on its own, shows the same
bend and points to the same peak (about 909 and 910). Two independent witnesses agree.

Residual risk: it is still a prediction in a region with no data. If the true shape is not
a parabola in the gap, this is wrong by a lot.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show


def design(d):
    return np.column_stack([np.ones(len(d)), d.x3, d.x3 ** 2, d.x1, d.x2, d.x4])


def solve():
    train, test = load(6)
    low, high = train[train.x3 < 20], train[train.x3 > 20]
    print(f"x3 in training: {low.x3.min():.1f}-{low.x3.max():.1f} ({len(low)} rows) and "
          f"{high.x3.min():.1f}-{high.x3.max():.1f} ({len(high)} rows) | test x3 = {test.x3[0]:.2f}")
    print(f"highest training price: {train.price.max():.2f}")

    a = design(test)[0]
    for name, d in (("low side only ", low), ("high side only", high)):
        b, cov, _, s = ols(design(d), d.price.values)
        p, se, _ = predict_with_error(a, b, cov, s)
        print(f"   {name}: bend {b[2]:.3f}, predicts {p:.1f} +- {se:.1f} at the test row")

    b, cov, r, sigma = ols(design(train), train.price.values)
    print("weights (both sides together):", show(["intercept", "x3", "x3^2", "x1", "x2", "x4"], b))
    print(f"top of the hill at x3 = {-b[1] / (2 * b[2]):.2f}, height {b[0] - b[1] ** 2 / (4 * b[2]):.1f}")
    pred, se_mean, total = predict_with_error(a, b, cov, sigma)
    print(f"noise sd {sigma:.2f}, fit uncertainty at the test row {se_mean:.2f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=6, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Parabola in x3 with the test row at the peak, inside a gap in the data. Trees say ~690. Model-form risk.")


if __name__ == "__main__":
    report(solve())
