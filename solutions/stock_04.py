"""Stock 4 - a leaked answer that vanishes, and noise that depends on where you stand.

What the data is:
    price = 60 + 15*x1 - 6*x3 + 10*x2^2 + noise,   noise sd = 0.5 + 15*x5^2
x7 is the price itself plus a little noise (sd 0.4). x4 and x6 do nothing.

Trap 1: x7 predicts price almost perfectly in training (correlation 0.999) but is BLANK in
the test row. A model that leans on x7 has nothing to stand on. Filling the blank with the
average x7 gives about 63.5 with a claimed error of 0.4, which is badly wrong.

Trap 2 (the opportunity): without x7 the overall error is about 7. But the noise is tiny
when x5 is near 0 and huge when x5 is near +-1. The test row has x5 = 0.035, so for THIS
row the error is about 0.5, not 7.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show


def design(d):
    return np.column_stack([np.ones(len(d)), d.x1, d.x3, d.x2 ** 2])


def solve():
    train, test = load(4)
    y, A = train["price"].values, design(train)
    print("x7 minus price in training: sd %.2f | x7 in the test row: %s" % ((train.x7 - y).std(), test.x7[0]))

    # Step 1: ordinary fit without x7, then look at how the error size changes with x5.
    b, cov, r, sigma_all = ols(A, y)
    print(f"plain fit without x7: overall error sd {sigma_all:.2f}")
    edges = [0, .05, .1, .2, .4, .6, .8, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (train.x5.abs() >= lo) & (train.x5.abs() < hi)
        print(f"   |x5| in [{lo:.2f}, {hi:.2f}): error sd {r[m.values].std():6.2f}   ({int(m.sum())} rows)")

    # Step 2: model the noise size. For normal noise the average |error| is sd*sqrt(2/pi),
    # so regressing |error| on x5^2 gives sd as a function of x5.
    k = np.sqrt(np.pi / 2)
    (s0, s1), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), train.x5 ** 2]), np.abs(r) * k, rcond=None)
    sd = lambda x5: s0 + s1 * x5 ** 2
    print(f"noise model: sd = {s0:.2f} + {s1:.2f} * x5^2")

    # Step 3: refit giving quiet rows more say (weighted least squares).
    w = 1 / sd(train.x5.values)
    bw, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    covw = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    print("weights:", show(["intercept", "x1", "x3", "x2^2"], bw))

    noise_here = float(sd(test.x5[0]))
    pred, se_mean, total = predict_with_error(design(test)[0], bw, covw, noise_here)

    # Step 4: sanity check on real rows that look like the test row (similar small |x5|).
    near = ((train.x5.abs() > 0.02) & (train.x5.abs() < 0.05)).values
    emp = (y - A @ bw)[near].std()
    print(f"test x5 = {test.x5[0]:.4f} -> model noise sd {noise_here:.2f}; measured on {int(near.sum())} similar rows: {emp:.2f}")
    total = float(np.hypot(se_mean, max(noise_here, emp)))

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=4, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="x7 leaks the price but is blank in the test row. Noise grows with x5^2; test x5 is near 0, so error is tiny.")


if __name__ == "__main__":
    report(solve())
