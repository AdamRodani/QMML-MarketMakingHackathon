"""Stock 10 - the big messy one: 120,000 rows, 28 columns, and the whole formula recovered.

What the data is (every constant below was checked against the data):
    price = base for the ticker's three-letter prefix   (15 prefixes, 467 to 521)
          + x10 * (12 in mode A, -12 in mode B, 3.6 in mode C)
          + 8 * x11
          + 8 * x12 rounded DOWN to a multiple of 0.5   (a staircase, not a slope)
          + 6 * tier, but only when x13 > 0.5
          + 5 * x14^2, but only when x14 > 0
          + 25 * sin(x1 + x2)
          + 15 * x3 * x4, but only when x5 > 0
          + 10 * |x6 - x7|
          + 30 * exp(-(x8^2 + x9^2))                    (a bump when x8 and x9 are both near 0)
          + 12 * sin(2*pi*x25/6.4 + phase)              (a wave that repeats every 6.4 units)
          + noise (sd about 4.5)
x15 to x22 do nothing. x23 is a noisy copy of x1, x24 a noisy copy of x6 - x7: decoys.
The ticker number and last letter do nothing, and tier and mode have no effect of their own.

The traps:
  * ticker: 116,643 different values, and the test ticker is new. Only the prefix matters.
  * x25 has zero correlation with price, because a wave averages out. The test row sits at
    the very top of it: +12.
  * A gradient-boosting model looks finished at an error of about 10.5. Its errors are
    flat-topped instead of bell-shaped: the fingerprint of a hidden wave. With the wave
    removed it reaches about 5.5. The formula reaches 4.5, which is the noise itself.

How it was found: fit boosting, look at what it learned one or two features at a time, write
each shape down as a formula, refit, and repeat until nothing was left in the errors.
This script only does the last step: fit the formula by least squares. No boosting needed.
"""
import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show


def find_wave_period(x, resid):
    """Scan for a repeating pattern in resid as a function of x. Returns the period."""
    def strength(cycles):                         # cycles = how many repeats fit in 0..1000
        s, c = np.sin(2 * np.pi * cycles * x / 1000), np.cos(2 * np.pi * cycles * x / 1000)
        return np.hypot(2 * resid @ s / len(x), 2 * resid @ c / len(x))
    coarse = np.arange(20, 400, 0.5)              # periods from 50 down to 2.5
    amp = np.array([strength(f) for f in coarse])
    top = coarse[amp.argmax()]
    background = np.sort(amp[np.abs(coarse - top) > 2])[-1]
    fine = np.arange(top - 0.5, top + 0.5, 0.005)
    best = fine[np.argmax([strength(f) for f in fine])]
    print(f"   strongest repeat in x25: period {1000 / best:.3f}, height {amp.max():.1f} (background {background:.1f})")
    return 1000 / best


def design(d, prefixes, period):
    """One column per term of the formula. Returns (names, matrix)."""
    cols = {"base " + p: (d.ticker.str[:3] == p).astype(float).values for p in prefixes}
    for m in "ABC":
        cols["x10 in mode " + m] = d.x10.values * (d["mode"] == m).values
    cols["x11"] = d.x11.values
    cols["x12 in steps of 0.5"] = np.floor(d.x12.values / 0.5) * 0.5
    cols["tier if x13 > 0.5"] = d.tier.values * (d.x13.values > 0.5)
    cols["x14^2 if x14 > 0"] = np.maximum(d.x14.values, 0) ** 2
    cols["sin(x1 + x2)"] = np.sin(d.x1.values + d.x2.values)
    cols["x3*x4 if x5 > 0"] = d.x3.values * d.x4.values * (d.x5.values > 0)
    cols["|x6 - x7|"] = np.abs(d.x6.values - d.x7.values)
    cols["bump at x8 = x9 = 0"] = np.exp(-(d.x8.values ** 2 + d.x9.values ** 2))
    cols["wave sin"] = np.sin(2 * np.pi * d.x25.values / period)
    cols["wave cos"] = np.cos(2 * np.pi * d.x25.values / period)
    return list(cols), np.column_stack(list(cols.values()))


def solve():
    train, test = load(10)
    y = train.price.values
    prefixes = sorted(train.ticker.str[:3].unique())
    print(f"tickers: {train.ticker.nunique()} different in {len(train)} rows; test ticker seen before: "
          f"{test.ticker[0] in set(train.ticker)}; test prefix '{test.ticker[0][:3]}' seen before: {test.ticker[0][:3] in prefixes}")
    print(f"correlation of x25 with price: {train.x25.corr(train.price):.3f}")

    # Find the wave: rough linear fit first, then scan what is left against x25.
    rough = np.column_stack([(train.ticker.str[:3] == p).astype(float) for p in prefixes]
                            + [train[f"x{i}"] for i in range(1, 25)] + [train.tier])
    _, _, resid, s_rough = ols(rough, y)
    print(f"rough linear fit error {s_rough:.1f}; scanning its leftovers:")
    period = find_wave_period(train.x25.values, resid)

    # Fit the formula. A handful of training prices are corrupted, so fit, drop rows that
    # miss by more than 25, and fit again.
    names, A = design(train, prefixes, period)
    b, _, r, _ = ols(A, y)
    keep = np.abs(r) < 25
    b, cov, r, sigma = ols(A[keep], y[keep])
    print(f"dropped {int((~keep).sum())} corrupted row(s); formula error {sigma:.2f}")
    print("weights:", show(names[15:], b[15:]))
    kurt = float(np.mean((r / r.std()) ** 4) - 3)
    print(f"shape of the errors: excess kurtosis {kurt:+.3f} (0 is a perfect bell curve)")

    _, a = design(test, prefixes, period)
    print("test row pieces:", {k: round(float(v * w), 2) for k, v, w in zip(names, a[0], b) if abs(v * w) > 1e-9})
    wave = float(a[0][-2] * b[-2] + a[0][-1] * b[-1])
    print(f"wave height {np.hypot(b[-2], b[-1]):.2f}; at the test row (x25 = {test.x25[0]}) it adds {wave:+.2f}")
    pred, se_mean, total = predict_with_error(a[0], b, cov, sigma)
    print(f"noise sd {sigma:.2f}, fit uncertainty at the test row {se_mean:.2f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=10, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Full formula recovered. Use the ticker prefix, not the ticker. x25 hides a sine wave "
                     "(period 6.4, height 12); the test row is at its peak. Boosting alone says ~560.")


if __name__ == "__main__":
    report(solve())
