"""Stress test: do the ten scripts recover a KNOWN answer, and are their error bars honest?

For each stock this builds fake copies of the training data from the formula the script
found (same feature values, freshly drawn noise), draws a "true" price for the real test
row from that same formula, runs the stock's script on the fake data, and compares.

    python3 solutions/stress_test.py               # all ten stocks (15 to 20 minutes)
    python3 solutions/stress_test.py 4 6 8         # just these stocks
    python3 solutions/stress_test.py 4 --reps 500  # more repetitions
    python3 solutions/stress_test.py --checks      # only the out-of-range checks (seconds)

Read the table like this:
    bias      average of (true - predicted). Should be near 0.
    rmse      typical size of the miss.          Should be close to 'sigma'.
    sigma     the error the script claimed, on average.
    in 68%    how often the truth fell inside prediction +- sigma.   Should be near 68%.
    in 95%    how often it fell inside the 95% band.                 Should be near 95%.

What this can and cannot show: it tests the METHOD on data where the formula is right.
It cannot show that the formula is right outside the range of the real training data
(stocks 2, 6, 8, 9). The out-of-range checks at the bottom look at that separately.
"""
import argparse
import contextlib
import importlib
import io
import sys

import numpy as np
import pandas as pd

import common
from common import DATA, ols

REPS = {1: 1000, 2: 400, 3: 600, 4: 600, 5: 400, 6: 600, 7: 300, 8: 600, 9: 300, 10: 40}


# ----------------------------------------------------------------------------------------
# One generator per stock. Each returns make(rng) -> (fake_train, test, true_price).
# ----------------------------------------------------------------------------------------
def gen_linear(k, design_fn):
    """Stocks whose model is 'design matrix times weights, plus constant-size normal noise'."""
    train, test = common.load(k)
    A, a = design_fn(train), design_fn(test)[0]
    b, _, _, sigma = ols(A, train.price.values)
    mean = A @ b

    def make(rng):
        return train.assign(price=np.round(mean + rng.normal(0, sigma, len(train)), 2)), test, a @ b + rng.normal(0, sigma)
    return make


def gen_1():
    return gen_linear(1, lambda d: np.column_stack([np.ones(len(d))] + [d[c] for c in ["x1", "x2", "x3", "x4"]]))


def gen_2(extra=()):
    """extra = ((feature, weight), ...) adds weak real features the selection may miss."""
    feats = ["x3", "x17", "x24", "x58", "x90", "x71"]
    train, test = common.load(2)
    A = np.column_stack([np.ones(len(train))] + [train[c] for c in feats])
    b, _, _, sigma = ols(A, train.price.values)
    mean = A @ b + sum(w * train[c].values for c, w in extra)
    mean_test = np.r_[1, test[feats].values[0]] @ b + sum(w * test[c].values[0] for c, w in extra)

    def make(rng):
        return train.assign(price=np.round(mean + rng.normal(0, sigma, len(train)), 2)), test, mean_test + rng.normal(0, sigma)
    return make


def gen_3():
    return gen_linear(3, importlib.import_module("stock_03").design)


def gen_4():
    m = importlib.import_module("stock_04")
    train, test = common.load(4)
    A, y = m.design(train), train.price.values
    _, _, r, _ = ols(A, y)
    (s0, s1), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), train.x5 ** 2]), np.abs(r) * np.sqrt(np.pi / 2), rcond=None)
    sd = s0 + s1 * train.x5.values ** 2
    b = np.linalg.lstsq(A / sd[:, None], y / sd, rcond=None)[0]
    leak_sd = float((train.x7 - y).std())
    mean, mean_test, sd_test = A @ b, m.design(test)[0] @ b, s0 + s1 * test.x5[0] ** 2

    def make(rng):
        price = mean + rng.normal(0, 1, len(y)) * sd
        fake = train.assign(price=np.round(price, 2), x7=np.round(price + rng.normal(0, leak_sd, len(y)), 4))
        return fake, test, mean_test + rng.normal(0, sd_test)
    return make


def gen_5():
    train, test = common.load(5)
    sectors = sorted(train.sector.unique())
    blank = train.x3.isna().values

    def design(d, x3):
        S = pd.get_dummies(d.sector).reindex(columns=sectors, fill_value=0).astype(float)
        rest = np.column_stack([(d.exchange == "NYSE"), (d.exchange == "TSE"), d.x2, np.log(d.x4), x3]).astype(float)
        return np.column_stack([S.values, S.values * d.x1.values[:, None], rest])

    seen = train[~blank]
    b, _, _, sigma = ols(design(seen, seen.x3.values), seen.price.values)
    # x3 is standard normal overall but goes missing when high. Recover the distribution of the
    # missing values: (all values) minus (the values we can see).
    edges = np.linspace(-4.5, 4.5, 91)
    mid = (edges[:-1] + edges[1:]) / 2
    all_density = np.exp(-mid ** 2 / 2) / np.sqrt(2 * np.pi) * 0.1
    seen_density = np.histogram(seen.x3, edges)[0] / len(train)
    miss = np.clip(all_density - seen_density, 0, None)
    miss /= miss.sum()

    def draw_missing(rng, size):
        return rng.choice(mid, size=size, p=miss) + rng.uniform(-0.05, 0.05, size)

    def make(rng):
        x3 = train.x3.values.copy()
        x3[blank] = draw_missing(rng, int(blank.sum()))
        price = design(train, x3) @ b + rng.normal(0, sigma, len(train))
        truth = design(test, draw_missing(rng, 1)) @ b + rng.normal(0, sigma)
        return train.assign(price=np.round(price, 2)), test, float(truth[0])
    return make


def gen_6():
    return gen_linear(6, importlib.import_module("stock_06").design)


def gen_7():
    m = importlib.import_module("stock_07")
    train, test = common.load(7)
    raw = train.price
    clean = train.copy()
    clean.loc[raw > 200, "price"] /= 100
    clean = clean[raw > 1.0]
    b, r, scale = m.robust_fit(m.design(clean, 2.1), clean.price.values)
    df, t_scale = 2.75, 2.307                      # Student-t fit to the real errors
    share_x100 = float((raw > 200).mean())
    mean, mean_test = m.design(train, 2.1) @ b, m.design(test, 2.1)[0] @ b

    def make(rng):
        price = mean + rng.standard_t(df, len(train)) * t_scale
        price = np.where(price < 1, 1.0, price)                       # the floor
        price = np.where(rng.random(len(train)) < share_x100, price * 100, price)   # the unit errors
        return train.assign(price=np.round(price, 2)), test, mean_test + rng.standard_t(df) * t_scale
    return make


def gen_8():
    m = importlib.import_module("stock_08")
    train, test = common.load(8)
    extra = pd.read_csv(DATA / "Copy of export.csv")
    full = train.merge(extra, on="uid", how="left")
    have = full.m1.notna().values
    b, _, _, sigma = ols(m.design(full[have]), full.price.values[have])
    a = m.design(test.merge(extra, on="uid", how="left"))[0]

    def make(rng):
        d = full.copy()
        d.loc[~have, ["m1", "m2"]] = rng.normal(0, 1, (int((~have).sum()), 2))     # rows the export file lacks
        price = m.design(d) @ b + rng.normal(0, sigma, len(d))
        return train.assign(price=np.round(price, 2)), test, a @ b + rng.normal(0, sigma)
    return make


def gen_9():
    m = importlib.import_module("stock_09")
    return gen_linear(9, lambda d: m.design(d, 600))


def gen_10():
    m = importlib.import_module("stock_10")
    train, test = common.load(10)
    prefixes = sorted(train.ticker.str[:3].unique())
    names, A = m.design(train, prefixes, 6.4)
    b, _, r, _ = ols(A, train.price.values)
    keep = np.abs(r) < 25
    b, _, _, sigma = ols(A[keep], train.price.values[keep])
    mean, mean_test = A @ b, m.design(test, prefixes, 6.4)[1][0] @ b

    def make(rng):
        return train.assign(price=np.round(mean + rng.normal(0, sigma, len(train)), 2)), test, mean_test + rng.normal(0, sigma)
    return make


GENERATORS = {1: gen_1, 2: gen_2, 3: gen_3, 4: gen_4, 5: gen_5, 6: gen_6, 7: gen_7, 8: gen_8, 9: gen_9, 10: gen_10}


# ----------------------------------------------------------------------------------------
def run_stock(k, reps, make=None, label=None, seed=0):
    module = importlib.import_module(f"stock_{k:02d}")
    make = make or GENERATORS[k]()
    rng = np.random.default_rng(seed)
    rows = []
    original = module.load
    try:
        for _ in range(reps):
            fake_train, test, truth = make(rng)
            module.load = lambda _k, ft=fake_train, t=test: (ft, t)       # feed the script the fake data
            with contextlib.redirect_stdout(io.StringIO()):
                res = module.solve()
            rows.append((truth - res["prediction"], res["sigma"], res.get("sigma95", 2 * res["sigma"])))
    finally:
        module.load = original
    err, sig, sig95 = map(np.array, zip(*rows))
    return {"stock": label or str(k), "runs": reps, "bias": err.mean(), "rmse": np.sqrt((err ** 2).mean()),
            "sigma": sig.mean(), "in 68%": (np.abs(err) < sig).mean(), "in 95%": (np.abs(err) < sig95).mean()}


def gap_and_range_checks():
    """How far could the truth be from our number where the training data cannot check it?"""
    print("\nStock 6: the gap in x3 (no rows between 10 and 34; the test row is at 21.4)")
    m = importlib.import_module("stock_06")
    train, test = common.load(6)
    y, x = train.price.values, train.x3.values
    for degree in (2, 4, 6):
        A = np.column_stack([(x - 21.4) ** p for p in range(degree + 1)] + [train.x1, train.x2, train.x4])
        b, cov, _, s = ols(A, y)
        a = np.r_[[(test.x3[0] - 21.4) ** p for p in range(degree + 1)], test.x1[0], test.x2[0], test.x4[0]]
        print(f"   polynomial of degree {degree}: predicts {a @ b:7.1f} +- {np.sqrt(a @ cov @ a):.1f} at the test row (error on training rows {s:.3f})")
    # A bump that lives only inside the gap changes no training row at all.
    for height in (-100, 100):
        bump = height * np.exp(-((x - 21.4) / 3.0) ** 2)
        print(f"   a {height:+d} bump centred in the gap, 3 wide: largest change to any training row {np.abs(bump).max():.4f}")
    print("   -> smooth curves agree within a few pounds; a bump confined to the gap is invisible to the data.")
    # Would the script notice if the truth were a tent (two straight lines) instead of a parabola?
    rng = np.random.default_rng(0)
    b, _, _, s = ols(m.design(train), y)
    tent = np.where(x < 21.4, 281.2 + 43.33 * x, 2261.1 - 46.78 * x) + 6.0 * train.x1 - 4.0 * train.x2 + 3.0 * train.x4
    bends = []
    for _ in range(50):
        fake = train.assign(price=tent + rng.normal(0, s, len(train)))
        low = fake[fake.x3 < 20]
        bb, cc, _, _ = ols(m.design(low), low.price.values)
        bends.append(bb[2] / np.sqrt(cc[2, 2]))
    print(f"   if the truth were a tent: t-value of the bend on the low side would be {np.mean(bends):+.1f} on average; the real data gives -74.")

    print("\nStock 8: the product x2*x3 (training goes to +-8.4; the test row is at +23.6)")
    m = importlib.import_module("stock_08")
    train, test = common.load(8)
    extra = pd.read_csv(DATA / "Copy of export.csv")
    j, tj = train.merge(extra, on="uid"), test.merge(extra, on="uid", how="left")
    y, p = j.price.values, (j.x2 * j.x3).values
    base, a = m.design(j), m.design(tj)[0]
    b, _, r, s = ols(base, y)
    rss0, n = r @ r, len(y)
    print(f"   straight line in the product: predicts {a @ b:.1f}")
    print("   if the effect levels off (cap * tanh(product / cap)), how early could it do so?")
    for cap in (6, 8, 10, 15, 20, 30, 60):
        A = base.copy()
        A[:, 5] = cap * np.tanh(p / cap)
        bb, _, rr, _ = ols(A, y)
        aa = a.copy()
        aa[5] = cap * np.tanh(a[5] / cap)
        print(f"      levelling off around {cap:>2}: fit gets worse by {(rr @ rr - rss0) / s ** 2:6.1f} (over ~4 is ruled out) -> would predict {aa @ bb:6.1f}")
    for name, v, vt in (("x1*x4*x5", j.x1 * j.x4 * j.x5, tj.x1[0] * tj.x4[0] * tj.x5[0]), ("x4*x6*x7", j.x4 * j.x6 * j.x7, tj.x4[0] * tj.x6[0] * tj.x7[0])):
        bb, cc, _, _ = ols(np.column_stack([base, v]), y)
        print(f"   three-way term {name}: weight {bb[-1]:+.3f} (t = {bb[-1] / np.sqrt(cc[-1, -1]):+.1f}); at the test row it would add {bb[-1] * vt:+.1f}")
    print("   -> among 364 three-way terms, t-values this large turn up by chance about 1 time in 9. Both would push the price UP.")


def more_range_checks():
    print("\nStock 2: every feature in the test row is beyond the training range")
    train, test = common.load(2)
    feats = ["x3", "x17", "x24", "x58", "x90", "x71"]
    X, xt, y = train[feats].values, test[feats].values[0], train.price.values
    b, _, r, s = ols(np.column_stack([np.ones(len(y)), X]), y)
    rss0 = r @ r
    print(f"   straight lines: predicts {np.r_[1, xt] @ b:.1f}; largest training |value| of the six features: {np.abs(X).max(0).round(1).tolist()}; test values: {xt.round(1).tolist()}")
    print("   if each effect levels off (cap * tanh(x / cap)):")
    for cap in (2, 3, 4, 6, 10):
        bb, _, rr, _ = ols(np.column_stack([np.ones(len(y)), cap * np.tanh(X / cap)]), y)
        print(f"      levelling off around {cap:>2}: fit gets worse by {(rr @ rr - rss0) / s ** 2:6.1f} (over ~4 is ruled out) -> would predict {np.r_[1, cap * np.tanh(xt / cap)] @ bb:6.1f}")

    print("\nStock 9: the test row is 91 days after the last training day")
    m = importlib.import_module("stock_09")
    train, test = common.load(9)
    b, _, _, _ = ols(m.design(train, 600), train.price.values)
    a = m.design(test, 600)[0]
    full = a @ b
    frozen_weight = full - b[12] * test.x2[0] * (test.day[0] - 729)
    frozen_trend = full - b[1] * (test.day[0] - 729)
    print(f"   everything carries on in a straight line: {full:.1f}")
    print(f"   the weight on x2 stops growing at day 729: {frozen_weight:.1f}")
    print(f"   the upward trend stops at day 729:         {frozen_trend:.1f}")
    print(f"   both stop:                                 {frozen_weight + frozen_trend - full:.1f}")
    print("   (fitting on days 0-638 and predicting 639-729 showed no sign of either stopping)")


def main():
    parser = argparse.ArgumentParser(description="Stress-test the stock scripts on fake data with a known answer.")
    parser.add_argument("stocks", nargs="*", type=int, help="stock numbers (default: all ten)")
    parser.add_argument("--reps", type=int, help="repetitions per stock (default depends on the stock)")
    parser.add_argument("--checks", action="store_true", help="only the out-of-range checks for stocks 2, 6, 8, 9 (a few seconds)")
    args = parser.parse_args()
    if args.checks:
        gap_and_range_checks()
        more_range_checks()
        return
    stocks = args.stocks or list(range(1, 11))
    rows = []
    for k in stocks:
        rows.append(run_stock(k, args.reps or REPS[k]))
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
        if k == 2:      # also: what if three weak real features exist that the selection misses?
            make = gen_2(extra=(("x62", -1.0), ("x87", 1.0), ("x36", 1.0)))
            rows.append(run_stock(2, args.reps or REPS[2], make=make, label="2 (+3 weak)"))
            print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=False), flush=True)
    table = pd.DataFrame(rows)
    print("\n" + table.round(3).to_string(index=False))
    if not args.stocks:
        table.round(4).to_csv(common.DATA.parent / "solutions" / "stress_test_results.csv", index=False)
        gap_and_range_checks()
        more_range_checks()


if __name__ == "__main__":
    main()
