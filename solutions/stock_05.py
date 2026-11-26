"""Stock 5 - categories, a rare sector, and a blank that is not random.

What the data is:
    price = sector base + sector slope * x1 + 5*x2 + 4*x3 + 0.9*log(x4)
            + 4.5 if NYSE, -3 if TSE, + noise (sd about 3.5)
Each sector has its OWN slope on x1 (from +11 to -14). x5 and x6 do nothing.

Trap 1: the test row is sector S10, which has only 38 training rows, and S10 has the most
extreme x1 slope of all (about -14). A model with one shared x1 slope gets S10 badly wrong,
and the test row has a large x1 (1.85).

Trap 2: x3 is blank in the test row. In training x3 is blank 17% of the time, and NOT at
random: it goes missing when it is high. Rows with x3 blank sit about 5 pounds above what
the other columns explain. So "blank" is information: add a was-blank flag instead of
filling in the average.

The error is larger for blank-x3 rows (about 4.8 instead of 3.5) because x3 is unknown.
"""
import numpy as np
import pandas as pd
from common import load, ols, predict_with_error, notebook_baseline, report, show


def solve():
    train, test = load(5)
    sectors = sorted(train.sector.unique())

    def design(d):
        S = pd.get_dummies(d.sector).reindex(columns=sectors, fill_value=0).astype(float)
        slopes = S.mul(d.x1, axis=0).add_suffix(":x1")                 # one x1 slope per sector
        rest = pd.DataFrame({"NYSE": (d.exchange == "NYSE").astype(float), "TSE": (d.exchange == "TSE").astype(float),
                             "x2": d.x2, "log_x4": np.log(d.x4),
                             "x3": d.x3.fillna(0), "x3_blank": d.x3.isna().astype(float)}, index=d.index)
        return pd.concat([S, slopes, rest], axis=1)

    A, y = design(train), train["price"].values
    blank = train.x3.isna().values
    print(f"sector S10 rows: {(train.sector == 'S10').sum()} of {len(train)} | x3 blank in {blank.mean():.0%} of rows")
    print("share of rows with x3 blank, cheapest fifth to dearest fifth:",
          train.assign(b=blank).groupby(pd.qcut(train.price, 5), observed=True).b.mean().round(2).tolist())

    # Two-pass weighted fit: blank-x3 rows are noisier, so they get a little less weight.
    b, cov, r, _ = ols(A.values, y)
    sd_seen, sd_blank = r[~blank].std(), r[blank].std()
    w = np.where(blank, 1 / sd_blank, 1 / sd_seen)
    Aw = A.values * w[:, None]
    b = np.linalg.lstsq(Aw, y * w, rcond=None)[0]
    cov = np.linalg.inv(Aw.T @ Aw)
    coef = dict(zip(A.columns, b))
    print("x1 slope by sector:", show(sectors, [coef[s + ":x1"] for s in sectors]))
    print("other weights:", show(["NYSE", "TSE", "x2", "log_x4", "x3", "x3_blank"], b[-6:]))
    print(f"error sd when x3 is known {sd_seen:.2f}, when x3 is blank {sd_blank:.2f}")

    a = design(test).values[0]
    print("test row pieces:", {k: round(float(v * coef[k]), 2) for k, v in zip(A.columns, a) if v != 0})
    pred, se_mean, total = predict_with_error(a, b, cov, sd_blank)
    print(f"fit uncertainty at the test row {se_mean:.2f} (mostly from having only 38 S10 rows)")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=5, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Each sector has its own x1 slope (S10: about -14, 38 rows). Blank x3 means 'high x3': worth +5.")


if __name__ == "__main__":
    report(solve())
