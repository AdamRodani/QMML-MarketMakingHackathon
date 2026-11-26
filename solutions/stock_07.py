"""Stock 7 - dirty data and fat-tailed noise.

What the data is: almost every price is between 40 and 75, but
  * about 2% of training prices are 100 times too big (5,754 instead of 57.54:
    pounds typed as pence), and
  * a handful sit at exactly 1.00, a floor.
Underneath:
    price = 55 + 5*x1 - 2.5*x4 + 3*|x2| + 4*tanh(2*x3) + 1.5*x5*x6 + noise
x7 and x8 do nothing. The noise is fat-tailed: usually within 3, but 1 time in 100 it is
beyond 15.

The trap: the 2% of giant prices drag the average to 173 and make any ordinary fit useless
(the notebook recipe reports an error of about 800). Dividing those rows by 100 puts them
right back on the same formula as everything else, so they are unit errors, not real prices.
Because the noise is fat-tailed, the fit below is 'robust': rows with big errors get less say.

Risk to keep in mind: if the REVEALED price can also be 100 times too big (2% of training
rows are), being short this stock would be catastrophic and being long would be a jackpot.
"""
import numpy as np
from common import load, notebook_baseline, report, show

NAMES = ["intercept", "x1", "x4", "|x2|", "tanh(k*x3)", "x5*x6"]


def design(d, k):
    return np.column_stack([np.ones(len(d)), d.x1, d.x4, d.x2.abs(), np.tanh(k * d.x3), d.x5 * d.x6])


def robust_fit(A, y, iters=30):
    """Least squares, repeated with big-error rows down-weighted (Student-t weights, 3 dof)."""
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(iters):
        r = y - A @ b
        scale = 1.4826 * np.median(np.abs(r))            # robust stand-in for the standard deviation
        w = np.sqrt(4 / (3 + (r / scale) ** 2))
        b = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    r = y - A @ b
    return b, r, 1.4826 * np.median(np.abs(r))


def solve():
    train, test = load(7)
    raw = train["price"]
    print(f"raw prices: median {raw.median():.2f}, mean {raw.mean():.2f}, max {raw.max():.2f}")
    big, floor = raw > 200, raw <= 1.0
    print(f"rows over 200: {int(big.sum())} ({big.mean():.1%}) | rows at the 1.00 floor: {int(floor.sum())}")

    d = train.copy()
    d.loc[big, "price"] = d.loc[big, "price"] / 100      # undo the pence-for-pounds error
    d = d[~floor]                                        # drop the floored rows
    y = d["price"].values

    # The steepness k inside tanh(k*x3) is not a linear weight, so try a grid of values.
    best = min(((robust_fit(design(d, k), y, iters=8)[2], k) for k in np.arange(1.0, 3.55, 0.1)))
    k = float(best[1])
    b, r, scale = robust_fit(design(d, k), y)
    print(f"tanh steepness k = {k:.1f}")
    print("weights:", show(NAMES, b))

    fixed = r[big[~floor].values]
    print(f"the divided-by-100 rows now fit like the rest: mean error {fixed.mean():.2f}, typical size {np.median(np.abs(fixed)):.2f}"
          f" (all rows: {np.median(np.abs(r)):.2f})")

    q = np.quantile(np.abs(r), [0.5, 0.68, 0.9, 0.95, 0.99])
    print("size of the error: half of rows within %.1f, 68%% within %.1f, 90%% within %.1f, 95%% within %.1f, 99%% within %.1f" % tuple(q))
    pred = float(design(test, k)[0] @ b)
    sigma = float(q[1])                                   # the 68% half-width plays the role of 1 sigma

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=7, prediction=pred, sigma=sigma, sigma95=float(q[3]), baseline=base, baseline_rmse=base_rmse,
                note="2% of training prices are x100 unit errors; fix them. Fat tails: 95% within ~8, 99% within ~15. "
                     "Being short is dangerous if the revealed price can be x100.")


if __name__ == "__main__":
    report(solve())
