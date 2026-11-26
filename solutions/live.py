"""Live calculator for the day. It keeps your cash, checks every order and logs every round.

    python3 solutions/live.py                 # the real game
    python3 solutions/live.py --practice      # a rehearsal (kept in a separate file)
    python3 solutions/live.py 6 100000 683 695    # one-off: stock, cash, MM bid, MM ask (changes nothing)
    python3 solutions/live.py --max-shares 500    # if the organisers cap the shares in one trade
    python3 solutions/live.py quotes          # the wide fallback quotes, only if the site forces a quote

Each round it asks for four things, in this order:
    1. the stock number
    2. the market maker's bid and ask            -> it prints the order to place
    3. the order as you typed it on the site     -> it checks side and shares BEFORE you submit
    4. the true price once the round settles     -> it works out your profit and your new cash
At the "Stock" prompt you can also type:
    status          show the rounds so far            undo     remove the last round
    cash 123456     correct the cash to match the site   reset    start a new game
    shares 500      tell it the site caps a trade at 500 shares (shares 0 removes the cap)
    q               stop (everything is saved; start it again to carry on)
If the timer beat you and the site gave you its random 10-share trade, type that trade at the
read-back step (e.g. 'sell 10') and then KEEP, so the cash still adds up.

DO NOT SUBMIT A QUOTE. Quoting is optional, a wide quote earns nothing, and one mistyped digit
could win the market-maker seat at a terrible price.

THE SIZING RULE
    edge   = how far our price is outside the market maker's quote
    shares = (cash, up to 250,000) / price  x  min(1, edge / sizing error)
    no edge (our price is inside their quote) -> the minimum 10 shares
    halved once the back-off rule has triggered
then one safety limit on top:
    a trade may not lose more than 15% of our cash even if the true price is at the far end of
    that stock's plausible range and the noise goes 2 sigma against us.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
START_CASH = 100_000.0
MIN_SHARES = 10
MAX_TRADE_VALUE = 250_000        # the game's limit on any one trade
MAX_SHARE_OF_CASH = 1.0          # share of our cash one trade may use (0.5 would be a half-cash cap)
MAX_LOSS_SHARE = 0.15            # no trade may lose more than this share of cash in the worst plausible case
# The stricter rule: measure the edge from the NEAR end of the plausible range, so a trade is only full
# size when the market maker is outside the whole range. simulate_room.py says it cuts the chance of
# finishing 1st from 46% to 14% (it would skip the big stock 6 trade) for almost no protection, so it is off.
SIZE_FROM_NEAR_END = False

# Error (in pounds) used for sizing. Stocks not listed use the sigma in predictions.csv.
SIZING_SIGMA = {
    2: 8.6,    # a looser check on the 100-feature model gave +-8.6
    4: 0.6,
    7: 4.0,    # fat tails: 68% of errors are within 2.7 but 5% are beyond 7.6
    8: 11.0,   # the x2*x3 product is 3x beyond the training range
    9: 4.0,    # 91 days past the end of the data
}
# Where the fair price could plausibly be if our main assumption is wrong (from stress_test.py).
# Stocks not listed have no range: just our price.
PLAUSIBLE = {
    2: (95.0, 102.0),     # if the six effects level off beyond the training range
    5: (132.7, 137.8),    # if the blank x3 in the test row is NOT the "blank means high" kind
    6: (691.0, 910.0),    # smooth curves through the gap all land on 900 to 910; 691 is the tree models' answer,
                          # right only if the curve is NOT smooth across the gap (the data cannot rule that out)
    8: (121.0, 163.0),    # low: the product effect levels off; high: the two borderline three-way terms are real
    9: (157.0, 163.0),    # low: the trend and the growing x2 weight both stop at the last training day
}
# Stock 7: 2% of training prices were 100x too big. If the revealed price can be too,
# a short loses about 5,800 pounds a share. So only sell when the bid is absurdly high.
STOCK7_SELL_ONLY_IF_BID_ABOVE = 15.0
# Back-off rule: these stocks come early and are our surest prices. If the true price lands more
# than 2 sizing errors away on two of them, every later trade is halved.
BACKOFF_STOCKS = (1, 3, 4)


def build_plan(rows):
    """rows: dicts with stock, prediction, sigma, note (as in predictions.csv)."""
    plan = {}
    for row in rows:
        k = int(row["stock"])
        price, noise = float(row["prediction"]), float(row["sigma"])
        plan[k] = {"prediction": price, "noise": max(noise, {4: 0.6, 7: 4.0}.get(k, 0.0)),
                   "sigma": max(noise, SIZING_SIGMA.get(k, 0.0)),
                   "range": PLAUSIBLE.get(k, (price, price)), "note": row.get("note", "")}
    return plan


def load_plan():
    with open(HERE / "predictions.csv", newline="") as f:
        return build_plan(list(csv.DictReader(f)))


def wide_quote(prediction):
    """A quote that cannot win the seat: bid at half our price, ask at double it."""
    return round(prediction / 2), round(prediction * 2)


def decide(stock, cash, bid, ask, plan, backoff=False, share_cap=0):
    """Return a dict describing the trade to make."""
    if not (0 < bid < ask):
        raise ValueError("need 0 < bid < ask")
    p = plan[stock]
    pred, sigma, noise, (low, high) = p["prediction"], p["sigma"], p["noise"], p["range"]
    mid = (bid + ask) / 2
    if pred > ask:
        side, price, edge = "BUY", ask, pred - ask
    elif pred < bid:
        side, price, edge = "SELL", bid, bid - pred
    else:                                           # inside their quote: no edge, lean towards our number
        side, edge = ("BUY", 0.0) if pred >= mid else ("SELL", 0.0)
        price = ask if side == "BUY" else bid
    notes = []
    if stock == 7 and side == "SELL" and bid - pred < STOCK7_SELL_ONLY_IF_BID_ABOVE:
        side, price, edge = "BUY", ask, 0.0         # never short stock 7 for a small edge
        notes.append("stock 7 rule: buy the minimum instead of selling (a short loses ~5,800 a share if the price is 100x)")

    if stock == 7 and side == "SELL":
        notes.append("stock 7 SHORT: 2% of training prices were 100x too big. If the revealed price is one of those, this trade wipes us out")
    max_shares = math.floor(min(MAX_SHARE_OF_CASH * cash, MAX_TRADE_VALUE) / price)
    if share_cap:
        max_shares = min(max_shares, share_cap)
    fraction = min(1.0, edge / sigma)
    if SIZE_FROM_NEAR_END and low < high and edge > 0:
        fraction = min(1.0, max(0.0, (low - price) if side == "BUY" else (price - high)) / noise)
    if backoff:
        fraction *= 0.5
    shares = max(MIN_SHARES, math.floor(fraction * max_shares))
    if backoff and edge > 0:
        notes.append("back-off is ON: size halved")

    # Safety limit: the worst plausible price is the far end of the range plus 2 sigma of noise.
    worst = low - 2 * noise if side == "BUY" else high + 2 * noise
    loss_per_share = (price - worst) if side == "BUY" else (worst - price)
    if loss_per_share > 0:
        limit = math.floor(MAX_LOSS_SHARE * cash / loss_per_share)
        if limit < shares:
            notes.append(f"loss limit: cut from {shares:,} to {max(MIN_SHARES, limit):,} shares so the worst case costs at most {MAX_LOSS_SHARE:.0%} of cash")
            shares = max(MIN_SHARES, limit)
    shares = min(shares, max(max_shares, MIN_SHARES))
    inside_range = low < high and edge > 0 and ((side == "BUY" and price > low) or (side == "SELL" and price < high))
    if inside_range:
        notes.append(f"their price is INSIDE our plausible range (£{low:.0f} to £{high:.0f}): this trade wins at our central price and loses at the near end")

    per_share = (lambda x: x - price) if side == "BUY" else (lambda x: price - x)
    near_end = low if side == "BUY" else high
    return {
        "stock": stock, "prediction": pred, "sigma": sigma, "range": (low, high), "side": side, "price": price,
        "edge": edge, "edge_in_sigmas": edge / sigma, "shares": shares, "max_shares": max_shares,
        "value": shares * price, "notes": notes, "mid": mid, "near_end": near_end, "worst_price": worst,
        "pnl_if_we_are_right": shares * per_share(pred),
        "pnl_at_near_end": shares * per_share(near_end),
        "pnl_worst_plausible": shares * per_share(worst),
        "pnl_if_mm_mid_is_right": shares * per_share(mid),
    }


def show(d):
    low, high = d["range"]
    print("-" * 66)
    rng = f", plausible range £{low:.0f} to £{high:.0f}" if low < high else ""
    print(f"  Stock {d['stock']}: our price £{d['prediction']:.2f}, sizing error £{d['sigma']:.2f}{rng}")
    if d["edge"] > 0:
        print(f"  Edge £{d['edge']:.2f} per share = {d['edge_in_sigmas']:.1f} sigma")
    else:
        print("  No edge: our price is inside their quote (or the stock 7 rule applies)")
    for n in d["notes"]:
        print(f"  ! {n}")
    print()
    print(f"  >>> {d['side']} {d['shares']:,} shares at £{d['price']:.2f}   (value £{d['value']:,.0f}; most allowed {d['max_shares']:,})")
    print()
    print(f"  if we are right                     {d['pnl_if_we_are_right']:+12,.0f}")
    if low < high:
        print(f"  if the truth is the near end of range {d['pnl_at_near_end']:+10,.0f}")
    print(f"  worst plausible case                {d['pnl_worst_plausible']:+12,.0f}")
    print(f"  if THEIR mid is the truth           {d['pnl_if_mm_mid_is_right']:+12,.0f}")
    print("-" * 66)


# ------------------------------------------------------------------------------------------
# The game: state on disk, read-back check, settlement, back-off.
# ------------------------------------------------------------------------------------------
def new_state():
    return {"cash": START_CASH, "rounds": [], "share_cap": 0}


def load_state(path):
    return json.loads(path.read_text()) if path.exists() else new_state()


def save_state(path, state):
    path.write_text(json.dumps(state, indent=1))
    with open(path.with_suffix(".csv"), "w", newline="") as f:     # the same log as a spreadsheet
        w = csv.writer(f)
        w.writerow(["stock", "mm_bid", "mm_ask", "side", "shares", "price", "true_price", "profit", "cash_after", "our_price", "miss_in_sigmas"])
        for r in state["rounds"]:
            w.writerow([r[k] for k in ("stock", "bid", "ask", "side", "shares", "price", "truth", "pnl", "cash_after", "prediction", "z")])


def state_file(practice):
    return HERE / ("practice_state.json" if practice else "game_state.json")


def settle(state, plan, stock, bid, ask, side, shares, truth):
    """Record one finished round in the state: profit, new cash, how far the true price was from ours."""
    p = plan[stock]
    price = ask if side == "BUY" else bid
    pnl = shares * ((truth - price) if side == "BUY" else (price - truth))
    z = (truth - p["prediction"]) / p["sigma"]
    before = state["cash"]
    state["cash"] = round(before + pnl, 2)
    r = {"stock": stock, "bid": bid, "ask": ask, "side": side, "shares": shares, "price": price,
         "truth": truth, "pnl": round(pnl, 2), "cash_before": before, "cash_after": state["cash"],
         "prediction": p["prediction"], "z": round(z, 2)}
    state["rounds"].append(r)
    return r


def backoff_on(state):
    misses = [r for r in state["rounds"] if r["stock"] in BACKOFF_STOCKS and abs(r["z"]) > 2]
    return len(misses) >= 2


def number(text):
    return float(text.replace(",", "").replace("£", "").strip())


def parse_order(text):
    """'buy 143', 'SELL 671 shares at 148.94', 'b 143' -> ('BUY', 143). None if unreadable."""
    t = text.strip().lower().replace(",", "")
    m = re.match(r"^(b|buy|s|sell)\D*(\d+)", t)
    if not m:
        return None
    return ("BUY" if m.group(1) in ("b", "buy") else "SELL"), int(m.group(2))


def status(state):
    if not state["rounds"]:
        print(f"  no rounds yet; cash £{state['cash']:,.2f}")
    for r in state["rounds"]:
        print(f"  stock {r['stock']:>2}: {r['side']:4s} {r['shares']:>6,} at £{r['price']:>8.2f}   true £{r['truth']:>8.2f} "
              f"(ours £{r['prediction']:.2f}, miss {r['z']:+.1f} sigma)   {r['pnl']:>+12,.2f}   cash £{r['cash_after']:,.2f}")
    cap = f"; site share cap {state['share_cap']:,}" if state["share_cap"] else ""
    print(f"  cash £{state['cash']:,.2f}; back-off {'ON (sizes halved)' if backoff_on(state) else 'off'}{cap}")


def play(practice, share_cap=None, plan=None, path=None):
    plan = plan or load_plan()
    path = path or state_file(practice)
    state = load_state(path)
    if share_cap is not None:
        state["share_cap"] = share_cap
    print("=" * 66)
    print(f"  {'PRACTICE' if practice else 'REAL GAME'} - live calculator.  Do NOT submit a quote.")
    print("=" * 66)
    if state["rounds"]:
        status(state)
        if input("  A game is already in progress. Continue it? (y = continue, n = start a new game): ").strip().lower().startswith("n"):
            state = new_state()
            save_state(path, state)
            print("  new game started")
    while True:
        s = input(f"\n[cash £{state['cash']:,.2f}] Stock (1-10): ").strip().lower()
        try:
            if s in ("q", "quit", "exit"):
                break
            if s == "status":
                status(state)
                continue
            if s == "undo":
                if state["rounds"]:
                    r = state["rounds"].pop()
                    state["cash"] = r["cash_before"]
                    save_state(path, state)
                    print(f"  removed stock {r['stock']}; cash back to £{state['cash']:,.2f}")
                continue
            if s == "reset":
                if input("  type RESET to start a new game: ").strip() == "RESET":
                    state = new_state()
                    save_state(path, state)
                    print("  new game started")
                continue
            if s.startswith("cash "):
                state["cash"] = number(s[5:])
                save_state(path, state)
                print(f"  cash set to £{state['cash']:,.2f}")
                continue
            if s.startswith("shares "):
                state["share_cap"] = int(number(s[7:]))
                save_state(path, state)
                print(f"  site share cap: {state['share_cap'] or 'none'}")
                continue
            stock = int(s)
            if stock not in plan:
                print("  pick 1 to 10")
                continue
            if any(r["stock"] == stock for r in state["rounds"]):
                print(f"  stock {stock} is already settled (type undo to redo the last round)")
                continue
            p = plan[stock]
            print(f"  our price £{p['prediction']:.2f}   {p['note']}")
            print("  QUOTE PHASE: do not quote.")
            bid = number(input("  MM bid: "))
            ask = number(input("  MM ask: "))
            gap = ((bid + ask) / 2) / p["prediction"] - 1
            print(f"  you typed: bid £{bid:,.2f} / ask £{ask:,.2f}   (their mid is {abs(gap):.0%} {'above' if gap > 0 else 'below'} our price)")
            if abs(gap) > 0.5:
                print("  ! that is a long way from our price: check the quote against the screen before going on")
            d = decide(stock, state["cash"], bid, ask, plan, backoff=backoff_on(state), share_cap=state["share_cap"])
            show(d)

            # read-back: catch a wrong side or a wrong share count before it is submitted
            while True:
                typed = input("  Type the order as it now shows on the site, e.g. 'buy 143' (or 'x' to cancel this round): ").strip()
                if typed.lower() == "x":
                    d = None
                    break
                order = parse_order(typed)
                if order is None:
                    print("    could not read that; type the side and the number of shares")
                elif order == (d["side"], d["shares"]):
                    print(f"    MATCH: {d['side']} {d['shares']:,}. Submit it.")
                    break
                else:
                    print(f"    *** MISMATCH *** the site has {order[0]} {order[1]:,}; the plan says {d['side']} {d['shares']:,}. Fix it on the site.")
                    if input("    type KEEP to go ahead with what is on the site anyway, or press Enter to re-check: ").strip() == "KEEP":
                        d["side"], d["shares"] = order
                        d["price"] = ask if order[0] == "BUY" else bid
                        break
            if d is None:
                continue

            truth = number(input("  True price (after the round settles): "))
            while abs(truth - p["prediction"]) > 4 * p["sigma"]:
                again = number(input(f"    £{truth:,.2f} is far from our £{p['prediction']:.2f}. Type the true price again to confirm: "))
                if again == truth:
                    break
                truth = again
            r = settle(state, plan, stock, bid, ask, d["side"], d["shares"], truth)
            pnl, z = r["pnl"], r["z"]
            was_on = backoff_on({"rounds": state["rounds"][:-1]})
            save_state(path, state)
            print(f"  profit {pnl:+,.2f}  ->  cash £{state['cash']:,.2f}    (true price was {z:+.1f} sizing errors from ours)")
            print("  Check that the site shows the same cash. If not, type: cash <the site's number>")
            if backoff_on(state) and not was_on:
                print("  *** BACK-OFF TRIGGERED: two of stocks 1, 3, 4 missed by more than 2 sigma. Every later trade is halved. ***")
        except (ValueError, TypeError) as e:
            print(f"  could not read that ({e}); start this round again")
        except (EOFError, KeyboardInterrupt):
            print("\n  stopped; everything so far is saved")
            break


def main():
    args = sys.argv[1:]
    practice = "--practice" in args
    args = [a for a in args if a != "--practice"]
    share_cap = None
    if "--max-shares" in args:
        i = args.index("--max-shares")
        share_cap = int(args[i + 1])
        del args[i:i + 2]
    plan = load_plan()
    if args == ["quotes"]:
        print("  Only if the site will not let you skip the quote:")
        for k in sorted(plan):
            print("  stock %2d: bid £%d / ask £%d" % (k, *wide_quote(plan[k]["prediction"])))
    elif len(args) == 4:
        stock, cash, bid, ask = int(args[0]), *map(number, args[1:])
        show(decide(stock, cash, bid, ask, plan, share_cap=share_cap or 0))
    elif not args:
        play(practice, share_cap)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
