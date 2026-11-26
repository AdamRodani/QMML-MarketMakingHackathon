"""Stock 9 - time moves on, and so do the rules.

What the data is (day runs 0 to 729 in training; about 82 rows per day):
    price = 100 + 0.05*day              a steady upward trend
            + 4 from day 600 onward     a one-off jump in level
            + a weekly pattern          (day mod 7: up to +2 midweek, about -3 on days 5 and 6)
            + 3*x1 + 2*x3
            + (2 + 0.00825*day) * x2    the weight on x2 GROWS over time: 2 at day 0, 8 at day 729
            + noise (sd about 3)
x4 to x7 do nothing.

The trap: the test row is day 820, three months after the data ends, so everything that
changes with time has to be carried forward.
  * Tree models cannot extrapolate a trend: they answer as if it were still day 729.
  * One fixed weight for x2 (about 5, the two-year average) is far too small by day 820,
    where the weight is about 8.7, and the test row has a big x2 (1.80).
  * Day 820 is a "day 1" of the week (820 = 7*117 + 1), worth about +1.2.

Residual risk: I am assuming the trend and the drift in the x2 weight carry on in a straight
line for 91 more days, and that there is no second jump like the one at day 600.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show


def design(d, jump_day):
    day = d.day.values.astype(float)
    cols = [np.ones(len(d)), day, (day >= jump_day).astype(float)]
    cols += [(day % 7 == k).astype(float) for k in range(1, 7)]           # weekly pattern, day-0-of-week as reference
    cols += [d.x1.values, d.x2.values, d.x3.values, d.x2.values * day]    # last one lets the x2 weight drift
    return np.column_stack(cols)


NAMES = ["intercept", "day", "jump"] + [f"weekday{k}" for k in range(1, 7)] + ["x1", "x2", "x3", "x2*day"]


def solve():
    train, test = load(9)
    y = train["price"].values
    print(f"training days {train.day.min()}-{train.day.max()}, test day {test.day[0]} (weekday {test.day[0] % 7})")

    # Show the drifting x2 weight: fit a plain line separately in each quarter of the data.
    for lo in range(0, 730, 146):
        d = train[(train.day >= lo) & (train.day < lo + 146)]
        bq, *_ = ols(np.column_stack([np.ones(len(d)), d.day, d.x1, d.x2, d.x3]), d.price.values)
        print(f"   days {lo:3d}-{lo + 145:3d}: weight on x2 = {bq[3]:.2f}")

    # Find the jump: try each day as the jump day and keep the best fit.
    best = min((ols(design(train, j), y)[3], j) for j in range(500, 700, 5))
    best = min((ols(design(train, j), y)[3], j) for j in range(best[1] - 5, best[1] + 6))
    jump_day = best[1]
    b, cov, r, sigma = ols(design(train, jump_day), y)
    print(f"level jump found at day {jump_day}")
    print("weights:", show(NAMES, b))
    print(f"weight on x2 at day 820: {b[10] + b[12] * 820:.2f}")

    # Any day-level pattern left over? If not, daily average errors should look like pure noise.
    daily = np.array([r[train.day.values == dday].mean() for dday in range(730)])
    print(f"daily average error sd {daily.std():.3f} (pure noise would give about {sigma / np.sqrt(len(y) / 730):.3f})")

    a = design(test, jump_day)[0]
    pieces = dict(zip(NAMES, a * b))
    print("test row pieces:", {k: round(float(v), 2) for k, v in pieces.items() if abs(v) > 1e-9})
    pred, se_mean, total = predict_with_error(a, b, cov, sigma)
    print(f"noise sd {sigma:.2f}, fit uncertainty at the test row {se_mean:.2f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=9, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Test is day 820, 91 days past the data. Trend + jump at day 600 + weekly pattern + "
                     "a weight on x2 that grows over time. Extrapolation risk.")


if __name__ == "__main__":
    report(solve())
