"""Stock 1 - the easy one.

What the data is: price = 120 + 2.5*x1 - 0.8*x2 + 6*x3 + 3*x4 + noise, noise sd about 3.
x5 and x6 do nothing. The test row sits in the middle of the training data.
No trap: the starter notebook's linear regression is already the right model.
The error is pure noise, so nobody can do better than about +-3.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show

FEATURES = ["x1", "x2", "x3", "x4"]          # x5, x6 have zero weight


def solve():
    train, test = load(1)
    y = train["price"].values
    A = np.column_stack([np.ones(len(train))] + [train[c] for c in FEATURES])
    b, cov, r, sigma = ols(A, y)
    a = np.r_[1, test[FEATURES].values[0]]
    pred, se_mean, total = predict_with_error(a, b, cov, sigma)
    print("weights:", show(["intercept"] + FEATURES, b))
    print(f"noise sd {sigma:.3f}, uncertainty of the fitted line at the test row {se_mean:.3f}")
    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=1, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="No trap. Linear, clean, test row is ordinary. Error is irreducible noise.")


if __name__ == "__main__":
    report(solve())
