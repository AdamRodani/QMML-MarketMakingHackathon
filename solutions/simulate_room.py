"""Simulate the whole room to test our sizing rule.

Plays the ten rounds many thousands of times against a made-up room of teams and reports,
for each cap on our trade size, how often we finish 1st, how often top 3, and how often
we end below where we started.

    python3 solutions/simulate_room.py              # the main table and the sensitivity checks
    python3 solutions/simulate_room.py --teams 50   # a smaller room

EVERYTHING HERE RESTS ON ASSUMPTIONS ABOUT OTHER TEAMS. They are written out below so you
can change them. The useful output is not any single number but which conclusions survive
when the assumptions are moved.

The room (everyone except us):
  notebook teams   re-run the starter notebook: linear regression on the numeric columns.
  boosting teams   default gradient boosting on every column as given.
  careful teams    clean the data sensibly but miss the designed trick.
  sharp teams      find each stock's trick with some probability; where they do, they hold
                   our number. Where they do not, they act like a careful team.
  jokers           quote a few pence wide around a number that is roughly 15% off.
Each team quotes (or not), the tightest quote becomes market maker, everyone else trades
against it in the direction of their own number, sized by their own habit.

Us: never quote. Trade size = cap x cash x min(1, edge / sigma), then the loss limit and the
back-off rule, exactly as live.py does (rule="limit"). Two other rules are kept for comparison:
rule="central" is the same without the loss limit and back-off, and rule="near" measures the
edge from the near end of each stock's plausible range.

Truth: for each stock our model is right with the probability in CONFIDENCE. When it is
right the true price is our number plus noise. When it is wrong the true price is the
room's best alternative plus noise. Those probabilities are my judgement, not measurements.
"""
import argparse

import numpy as np
import pandas as pd

START_CASH = 100_000
MAX_TRADE = 250_000
PRIZES = {1: 200, 2: 50, 3: 25}

#            ours (price, noise)  sizing sigma   notebook (price, rmse)  boosting          careful           truth if we are wrong
STOCKS = {
    1:  dict(ours=(134.71, 3.00), size=3.00, notebook=(134.70, 2.99),  boosting=(134.99, 3.17),   careful=(134.71, 3.00),  alt=(134.7, 3.0)),
    2:  dict(ours=(101.85, 6.28), size=8.60, notebook=(65.65, 15.36),  boosting=(82.41, 7.68),    careful=(90.47, 5.01),   alt=(90.5, 6.0)),
    3:  dict(ours=(291.95, 2.99), size=2.99, notebook=(287.86, 5.75),  boosting=(292.66, 3.11),   careful=(292.66, 3.11),  alt=(292.0, 6.0)),
    4:  dict(ours=(69.02, 0.54),  size=0.60, notebook=(63.49, 0.40),   boosting=(28.79, 0.70),    careful=(68.27, 7.70),   alt=(69.0, 7.1)),
    5:  dict(ours=(137.78, 4.95), size=4.95, notebook=(120.12, 19.19), boosting=(150.41, 3.94),   careful=(150.41, 3.94),  alt=(150.4, 4.5)),
    6:  dict(ours=(905.70, 6.02), size=6.02, notebook=(563.18, 78.11), boosting=(691.29, 6.41),   careful=(691.29, 6.41),  alt=(691.3, 6.4)),
    7:  dict(ours=(58.70, 2.69),  size=4.00, notebook=(198.50, 795.0), boosting=(180.07, 826.6),  careful=(58.61, 4.27),   alt=(58.6, 4.5)),
    8:  dict(ours=(146.70, 5.09), size=11.0, notebook=(94.71, 10.96),  boosting=(99.23, 10.95),   careful=(110.93, 5.21),  alt=(127.0, 8.0)),
    9:  dict(ours=(162.86, 2.99), size=4.00, notebook=(154.74, 4.09),  boosting=(156.57, 3.46),   careful=(156.57, 3.46),  alt=(156.6, 3.5)),
    10: dict(ours=(573.40, 4.51), size=4.51, notebook=(540.21, 30.20), boosting=(538.91, 11.32),  careful=(558.50, 10.30), alt=(561.4, 4.5)),
}
# Where the fair price could plausibly be if our main assumption is wrong (same numbers as live.py),
# and the noise at the test row. Stocks not listed have no range: just our price.
MAX_LOSS_SHARE = 0.15        # live.py: no trade may lose more than this share of cash in the worst plausible case
BACKOFF_STOCKS = (1, 3, 4)   # live.py: two misses beyond 2 sigma on these halve every later trade
RANGES = {2: (95.0, 102.0), 5: (132.7, 137.8), 6: (691.0, 910.0), 8: (121.0, 163.0), 9: (157.0, 163.0)}
NOISE = {1: 3.0, 2: 6.3, 3: 3.0, 4: 0.6, 5: 4.95, 6: 6.0, 7: 4.0, 8: 5.1, 9: 3.0, 10: 4.5}
# Chance that our model is right, per stock.
CONFIDENCE = {
    "base":        {1: .99, 2: .75, 3: .95, 4: .93, 5: .88, 6: .85, 7: .97, 8: .80, 9: .85, 10: .98},
    "pessimistic": {1: .99, 2: .55, 3: .90, 4: .85, 5: .75, 6: .65, 7: .95, 8: .60, 9: .70, 10: .95},
}
# How hard each trick is to find (multiplies a sharp team's skill).
FINDABLE = {1: 1.0, 2: .6, 3: .9, 4: .7, 5: .6, 6: .8, 7: 1.0, 8: .6, 9: .5, 10: .3}
STOCK7_X100 = 0.005          # chance the revealed stock 7 price carries the x100 error


def simulate(cap=0.5, n_teams=70, n_sims=20_000, sharp=0.15, jokers=0.03, confidence="base",
             caps_by_stock=None, rival_max=1.0, wild=False, by_stock=False, rule="limit", seed=0):
    """Return metrics for team 0 (us).
    caps_by_stock  overrides `cap` for the listed stocks
    rival_max      the largest share of cash any other team ever puts on one trade
    wild           when our model is wrong, the truth lands anywhere within about 15% of the
                   room's number instead of close to it
    by_stock       also return our average profit per stock
    rule           how we size:
                   "limit"    what live.py does: edge from our central price, then cut any trade that
                              could lose more than 15% of cash at the far end of the plausible range
                              plus 2 sigma of noise, and halve everything once the back-off triggers
                   "central"  edge from our central price, no loss limit, no back-off
                   "near"     edge measured from the NEAR end of the plausible range"""
    rng = np.random.default_rng(seed)
    S, N = n_sims, n_teams
    shape = (S, N)

    # --- who is in the room -------------------------------------------------------------
    rest = 1 - sharp - jokers
    kinds = rng.choice(5, size=shape, p=[0.35 * rest, 0.30 * rest, 0.35 * rest, sharp, jokers])   # 0 notebook 1 boosting 2 careful 3 sharp 4 joker
    kinds[:, 0] = 3
    skill = rng.uniform(0.3, 0.9, shape)
    # quoting habit: half-width as a multiple of the team's own reported error; nan = does not quote
    width = rng.choice([0.25, 0.5, 1.0, 2.0], size=shape, p=[0.15, 0.35, 0.35, 0.15])
    quotes = rng.random(shape) < np.where(kinds == 3, 0.4, 0.8)
    quotes[:, 0] = False                                        # we never quote
    # sizing habit: share of cash put on a trade with a clear edge (0 = always the 10-share minimum)
    habit = rng.choice([0.0, 0.1, 0.25, 0.5, 1.0], size=shape, p=[0.30, 0.30, 0.20, 0.10, 0.10])
    sharp_habit = rng.choice([0.25, 0.5, 1.0], size=shape, p=[0.2, 0.4, 0.4])
    habit = np.where(kinds == 3, sharp_habit, habit)
    habit = np.where(kinds == 4, rng.choice([0.0, 0.25, 1.0], size=shape), habit)
    habit = np.minimum(habit, rival_max)
    our_pnl = np.zeros((10, S))
    misses = np.zeros(S)                                        # how many of stocks 1, 3, 4 missed by more than 2 sigma

    cash = np.full(shape, float(START_CASH))
    alive = np.ones(shape, bool)
    returns = np.zeros((10, S, N))

    for k in range(1, 11):
        st = STOCKS[k]
        # --- the true price ---------------------------------------------------------------
        right = rng.random(S) < CONFIDENCE[confidence][k]
        noise = rng.standard_t(2.75, S) * 2.307 if k == 7 else rng.normal(0, 1, S) * st["ours"][1]
        alt_sd = 0.15 * st["alt"][0] if wild else st["alt"][1]
        truth = np.where(right, st["ours"][0] + noise, st["alt"][0] + rng.normal(0, 1, S) * alt_sd)
        if k == 7:
            truth = np.where(rng.random(S) < STOCK7_X100, truth * 100, truth)
        truth = np.maximum(truth, 1.0)[:, None]

        # --- what each team believes -----------------------------------------------------
        found = (kinds == 3) & (rng.random(shape) < skill * FINDABLE[k])
        found[:, 0] = True
        pred = np.select([kinds == 0, kinds == 1], [st["notebook"][0], st["boosting"][0]], st["careful"][0]).astype(float)
        err = np.select([kinds == 0, kinds == 1], [st["notebook"][1], st["boosting"][1]], st["careful"][1]).astype(float)
        pred = np.where(found, st["ours"][0], pred)
        err = np.where(found, st["size"], err)
        pred = pred + rng.normal(0, 1, shape) * 0.3 * np.minimum(err, 0.1 * pred)     # teams differ a little
        pred = np.where(kinds == 4, st["careful"][0] * (1 + rng.normal(0, 0.15, shape)), pred)
        pred[:, 0] = st["ours"][0]
        pred = np.maximum(pred, 1.0)

        # --- quotes and the market maker -------------------------------------------------
        half = np.where(kinds == 4, rng.uniform(0.01, 0.25, shape), width * err)
        bid = np.maximum(pred - half, 0.01)
        ask = pred + half
        spread = np.where(quotes & alive, ask - bid, np.inf)
        mm = spread.argmin(axis=1)
        has_mm = np.isfinite(spread.min(axis=1))
        rows = np.arange(S)
        b, a = bid[rows, mm][:, None], ask[rows, mm][:, None]

        # --- everyone else trades against it ---------------------------------------------
        buy_edge, sell_edge = pred - a, b - pred
        buys = np.where((buy_edge > 0) | (sell_edge > 0), buy_edge > sell_edge, pred >= (a + b) / 2)
        edge = np.maximum(np.maximum(buy_edge, sell_edge), 0)
        price = np.where(buys, a, b)
        share_of_cash = habit * np.minimum(1, edge / err)
        # us: the plan's rule
        our_cap = (caps_by_stock or {}).get(k, cap)
        share_of_cash[:, 0] = our_cap * np.minimum(1, edge[:, 0] / st["size"])
        low, high = RANGES.get(k, (st["ours"][0], st["ours"][0]))
        if rule == "near":
            near_buy, near_sell = low - a[:, 0], b[:, 0] - high
            near = np.maximum(np.maximum(near_buy, near_sell), 0)
            buys[:, 0] = np.where(near > 0, near_buy > near_sell, st["ours"][0] >= (a[:, 0] + b[:, 0]) / 2)
            price[:, 0] = np.where(buys[:, 0], a[:, 0], b[:, 0])
            share_of_cash[:, 0] = our_cap * np.minimum(1, near / NOISE[k])
        if rule == "limit":
            share_of_cash[:, 0] *= np.where(misses >= 2, 0.5, 1.0)
        if k == 7:   # we never short stock 7 for a small edge: buy the minimum instead
            flip = (~buys[:, 0]) & (sell_edge[:, 0] < 15)
            buys[flip, 0] = True
            price[flip, 0] = a[flip, 0]
            share_of_cash[flip, 0] = 0
        shares = np.maximum(10, np.floor(share_of_cash * np.minimum(cash, MAX_TRADE) / price))
        if rule == "limit":
            worst = np.where(buys[:, 0], low - 2 * NOISE[k], high + 2 * NOISE[k])
            loss = np.where(buys[:, 0], price[:, 0] - worst, worst - price[:, 0])
            limit = np.floor(MAX_LOSS_SHARE * cash[:, 0] / np.maximum(loss, 1e-9))
            shares[:, 0] = np.where(loss > 0, np.maximum(10, np.minimum(shares[:, 0], limit)), shares[:, 0])
        trades = alive & has_mm[:, None]
        trades[rows, mm] = False
        shares = np.where(trades, shares, 0)
        pnl = shares * np.where(buys, truth - price, price - truth)
        pnl[rows, mm] = -pnl.sum(axis=1)                         # the market maker takes the other side of everything

        our_pnl[k - 1] = pnl[:, 0]
        if k in BACKOFF_STOCKS:
            misses += np.abs(truth[:, 0] - st["ours"][0]) > 2 * st["size"]
        before = cash.copy()
        cash = cash + pnl
        returns[k - 1] = np.where(alive, pnl / np.maximum(before, 1), 0)
        alive &= cash > 0

    # --- how did we do? ----------------------------------------------------------------------
    final = np.where(cash > 0, cash, 0)
    us = final[:, 0]
    rank = 1 + (final[:, 1:] > us[:, None]).sum(axis=1)
    downside = np.sqrt((np.minimum(returns, 0) ** 2).mean(axis=0))
    sortino = returns.mean(axis=0) / np.maximum(downside, 1e-9)
    sortino_rank = 1 + (sortino[:, 1:] > sortino[:, 0][:, None]).sum(axis=1)
    prize = sum(v * (rank == r).mean() for r, v in PRIZES.items())
    if by_stock:
        return {k + 1: our_pnl[k].mean() for k in range(10)}
    return {"1st": (rank == 1).mean(), "top 3": (rank <= 3).mean(), "top 10": (rank <= 10).mean(),
            "median cash": np.median(us), "mean cash": us.mean(), "worst 5%": np.quantile(us, 0.05),
            "below start": (us < START_CASH).mean(), "best Sortino": (sortino_rank == 1).mean(),
            "PnL prize (avg)": prize, "winner's cash (median)": np.median(final.max(axis=1))}


def table(rows, title):
    df = pd.DataFrame(rows)
    for c in ("1st", "top 3", "top 10", "below start", "best Sortino"):
        df[c] = (100 * df[c]).round(1).astype(str) + "%"
    for c in ("median cash", "mean cash", "worst 5%", "winner's cash (median)"):
        df[c] = df[c].round(-2).astype(int).map("{:,}".format)
    df["PnL prize (avg)"] = df["PnL prize (avg)"].round(0).astype(int)
    print(f"\n{title}\n" + df.to_string(index=False))
    return df


def main():
    parser = argparse.ArgumentParser(description="Simulate the hackathon room to test the sizing cap and the sizing rule.")
    parser.add_argument("--teams", type=int, default=70, help="teams in the room, including us (default 70)")
    parser.add_argument("--sims", type=int, default=20_000)
    args = parser.parse_args()
    common = dict(n_teams=args.teams, n_sims=args.sims)
    caps = (0.25, 0.5, 0.75, 1.0)
    tiered = {2: 0.5, 6: 0.5, 8: 0.5, 9: 0.5}       # full size except on the four stocks that extrapolate

    rows = [{"our cap": f"{int(c * 100)}% of cash", **simulate(cap=c, **common)} for c in caps]
    rows.append({"our cap": "100%, but 50% on 2, 6, 8, 9", **simulate(cap=1.0, caps_by_stock=tiered, **common)})
    table(rows, f"MAIN CASE: {args.teams} teams, 15% sharp, 3% jokers, base confidence")

    for label, kw in (("few sharp teams (5%)", dict(sharp=0.05)), ("many sharp teams (30%)", dict(sharp=0.30)),
                      ("no jokers", dict(jokers=0.0)), ("our models less reliable (pessimistic confidence)", dict(confidence="pessimistic")),
                      ("many sharp teams AND pessimistic confidence", dict(sharp=0.30, confidence="pessimistic"))):
        rows = [{"our cap": f"{int(c * 100)}% of cash", **simulate(cap=c, **common, **kw)} for c in caps]
        rows.append({"our cap": "100%, but 50% on 2, 6, 8, 9", **simulate(cap=1.0, caps_by_stock=tiered, **common, **kw)})
        table(rows, f"IF {label}")

    for label, kw in (("no other team ever puts more than half its cash on a trade", dict(rival_max=0.5)),
                      ("pessimistic confidence AND, when we are wrong, the truth is far from every model", dict(confidence="pessimistic", wild=True))):
        rows = [{"our cap": f"{int(c * 100)}% of cash", **simulate(cap=c, **common, **kw)} for c in caps]
        table(rows, f"IF {label}")

    labels = {"limit": "live.py: central price + loss limit + back-off", "central": "central price, no safety rules",
              "near": "edge from the near end of the range"}
    for label, kw in (("MAIN CASE", {}), ("pessimistic confidence", dict(confidence="pessimistic")),
                      ("pessimistic confidence AND the truth is far from every model", dict(confidence="pessimistic", wild=True))):
        rows = [{"sizing rule (100% cap)": labels[r], **simulate(cap=1.0, rule=r, **common, **kw)} for r in labels]
        table(rows, f"SIZING RULES, {label}")

    per_stock = simulate(cap=1.0, by_stock=True, **common)
    print("\nWhere the money comes from: our average profit per stock at a 100% cap (main case)")
    print("   " + "   ".join(f"{k}: {v:+,.0f}" for k, v in per_stock.items()))

    for n in (50, 93):
        if n != args.teams:
            rows = [{"our cap": f"{int(c * 100)}% of cash", **simulate(cap=c, n_teams=n, n_sims=args.sims)} for c in (0.5, 1.0)]
            table(rows, f"IF the room has {n} teams")


if __name__ == "__main__":
    main()
