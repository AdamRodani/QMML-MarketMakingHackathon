"""Pre-flight check. Run it the night before, and again on the day before round 1.

    python3 solutions/preflight.py              # about 30 seconds
    python3 solutions/preflight.py --refreeze   # only after the data changed AND you have looked at what moved

It checks six things and prints PASS or FAIL for each:
    1. the data files are byte-for-byte the ones the predictions were built on
    2. re-running all ten models gives the frozen predictions
    3. predictions.csv (the file live.py reads) holds those same numbers
    4. the calculator gives known answers on scripted games
    5. no half-finished game is saved where the real one will go
    6. the page (ui.py) starts, serves its fonts, and plays the same scripted game to the same cash

The frozen reference (file fingerprints and the ten predictions) lives in frozen.json.
If the organisers hand out new data on the day, check 1 fails and names the files. Then:
    python3 solutions/run_all.py                # rebuild predictions.csv
    python3 solutions/preflight.py              # check 2 shows which predictions moved, and by how much
    python3 solutions/preflight.py --refreeze   # accept the new numbers as the reference
"""
import argparse
import builtins
import contextlib
import hashlib
import importlib
import io
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets"
FROZEN = HERE / "frozen.json"
TOLERANCE = 0.05          # pounds: a re-run may differ from the frozen number by this much

sys.path.insert(0, str(HERE))


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_fingerprints():
    return {p.name: fingerprint(p) for p in sorted(DATA.glob("*.csv"))}


def rerun_models():
    """Run every stock script. Returns {stock: (prediction, sigma)}."""
    out = {}
    for k in range(1, 11):
        with contextlib.redirect_stdout(io.StringIO()):
            res = importlib.import_module(f"stock_{k:02d}").solve()
        out[k] = (round(float(res["prediction"]), 2), round(float(res["sigma"]), 2))
    return out


# ------------------------------------------------------------------------------------------
# the five checks: each returns (ok, lines to print)
# ------------------------------------------------------------------------------------------
def check_data(frozen):
    now, was = data_fingerprints(), frozen["data"]
    missing = sorted(set(was) - set(now))
    extra = sorted(set(now) - set(was))
    changed = sorted(n for n in now if n in was and now[n] != was[n])
    lines = [f"MISSING  {n}" for n in missing] + [f"CHANGED  {n}" for n in changed] + [f"NEW FILE {n} (not used by any model)" for n in extra]
    if missing or changed:
        lines.append("The predictions were built on different data. Re-run run_all.py and see check 2.")
    return not (missing or changed), lines or [f"{len(now)} files, all identical to the ones the predictions were built on"]


def check_models(frozen, fresh):
    lines, ok = [], True
    for k in range(1, 11):
        was_p, was_s = frozen["predictions"][str(k)]
        p, s = fresh[k]
        if abs(p - was_p) > TOLERANCE or abs(s - was_s) > TOLERANCE:
            ok = False
            lines.append(f"stock {k:>2}: frozen £{was_p:.2f} +- {was_s:.2f}   now £{p:.2f} +- {s:.2f}   (moved {p - was_p:+.2f})")
    return ok, lines or ["all ten models re-run and give the frozen predictions"]


def check_csv(frozen):
    import live
    try:
        plan = live.load_plan()
    except FileNotFoundError:
        return False, ["predictions.csv is missing: run python3 solutions/run_all.py"]
    lines = []
    for k in range(1, 11):
        was_p = frozen["predictions"][str(k)][0]
        if k not in plan or abs(plan[k]["prediction"] - was_p) > TOLERANCE:
            lines.append(f"stock {k}: predictions.csv says {plan.get(k, {}).get('prediction')}, frozen is {was_p}")
    if lines:
        lines.append("Run python3 solutions/run_all.py to rebuild predictions.csv")
    return not lines, lines or ["predictions.csv holds the frozen numbers"]


# The rehearsal game of 21 Nov: (stock, MM bid, MM ask, true price, the order the calculator must give).
PRACTICE_PLAN = {1: (134.71, 3.00), 2: (101.85, 6.28), 3: (291.95, 2.99), 4: (69.02, 0.54), 5: (137.78, 4.95),
                 6: (905.70, 6.02), 7: (58.70, 2.69), 8: (146.70, 5.09), 9: (162.86, 2.99), 10: (573.40, 4.51)}
PRACTICE_GAME = [
    (1, 148.94, 149.14, 135.58, ("SELL", 671)), (2, 91.80, 94.30, 94.76, ("BUY", 1013)), (3, 292.48, 294.03, 291.48, ("SELL", 66)),
    (4, 63.53, 63.73, 69.46, ("BUY", 1718)), (5, 148.69, 150.66, 135.52, ("SELL", 802)), (6, 693.80, 697.00, 904.24, ("BUY", 186)),
    (7, 56.78, 58.91, 59.76, ("BUY", 10)), (8, 109.20, 111.80, 152.73, ("BUY", 1506)), (9, 154.80, 156.53, 157.81, ("BUY", 1469)),
    (10, 557.66, 562.81, 564.54, ("BUY", 412)),
]
PRACTICE_FINAL_CASH = 232_691.82


def scripted_game(live, plan, rounds, wrong_first=False):
    """Type a whole game into live.play(). Returns (the saved state, everything it printed).
    The read-back answer is the order the calculator itself printed (the opposite side first if wrong_first)."""
    last = {}
    real_show = live.show
    typed = []
    for stock, bid, ask, truth in rounds:
        typed += [str(stock), str(bid), str(ask), "ORDER", str(truth), str(truth)]   # the second truth is only read if it asks to confirm

    def fake_show(d):
        last.update(d)
        real_show(d)

    def fake_input(prompt=""):
        if "Type the order" in prompt:
            if wrong_first and not last.get("tried_wrong"):
                last["tried_wrong"] = True
                return f"{'sell' if last['side'] == 'BUY' else 'buy'} {last['shares']}"
            return f"{last['side']} {last['shares']}"
        if "type KEEP" in prompt:
            return ""
        if "again to confirm" in prompt:
            return typed.pop(0)
        if "Stock (1-10)" in prompt:
            while typed and typed[0] == typed_truth[0]:      # drop an unused confirmation
                typed.pop(0)
            typed_truth[0] = None
            return typed.pop(0) if typed else "q"
        answer = typed.pop(0)
        if answer == "ORDER":
            answer = typed.pop(0)
        if "True price" in prompt:
            typed_truth[0] = answer
        return answer

    typed_truth = [None]
    buffer = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "state.json"
        real_input, live.show = builtins.input, fake_show
        builtins.input = fake_input
        try:
            with contextlib.redirect_stdout(buffer):
                live.play(True, plan=plan, path=path)
        finally:
            builtins.input, live.show = real_input, real_show
        return json.loads(path.read_text()), buffer.getvalue()


def check_calculator():
    import live
    plan = live.build_plan([{"stock": k, "prediction": p, "sigma": s} for k, (p, s) in PRACTICE_PLAN.items()])
    problems = []

    def expect(what, got, want):
        if got != want:
            problems.append(f"{what}: got {got}, expected {want}")

    # 1. the whole rehearsal game: every order and the final cash to the penny
    state, _ = scripted_game(live, plan, [r[:4] for r in PRACTICE_GAME])
    expect("rounds played", len(state["rounds"]), 10)
    for r, (stock, *_, order) in zip(state["rounds"], PRACTICE_GAME):
        expect(f"rehearsal stock {stock} order", (r["side"], r["shares"]), order)
    expect("rehearsal final cash", state["cash"], PRACTICE_FINAL_CASH)

    # 2. the read-back check refuses a wrong side
    state, printed = scripted_game(live, plan, [PRACTICE_GAME[0][:4]], wrong_first=True)
    expect("wrong side is flagged", "MISMATCH" in printed, True)
    expect("the planned order is what gets recorded", (state["rounds"][0]["side"], state["rounds"][0]["shares"]), ("SELL", 671))

    # 3. back-off: two of stocks 1, 3, 4 miss by more than 2 sigma -> the next trade is half size
    state, printed = scripted_game(live, plan, [(1, 148.94, 149.14, 143.0), (3, 300.0, 301.0, 299.0), (6, 693.80, 697.00, 904.24)])
    cash_before = state["rounds"][2]["cash_before"]
    expect("back-off announced", "BACK-OFF TRIGGERED" in printed, True)
    expect("back-off halves stock 6", state["rounds"][2]["shares"], math.floor(0.5 * math.floor(cash_before / 697.00)))

    # 4. single decisions
    d = live.decide(7, 100_000, 62.0, 63.0, plan)
    expect("stock 7 is never shorted for a small edge", (d["side"], d["shares"]), ("BUY", 10))
    d = live.decide(8, 100_000, 133.0, 135.0, plan)
    expect("loss limit cuts stock 8 inside its range", d["shares"], 620)
    expect("worst case on that trade stays within 15% of cash", d["pnl_worst_plausible"] >= -15_000, True)
    d = live.decide(6, 100_000, 683.0, 695.0, plan, share_cap=100)
    expect("share cap is obeyed", d["shares"], 100)
    d = live.decide(3, 100_000, 291.0, 293.0, plan)
    expect("no edge means the minimum", d["shares"], 10)
    d = live.decide(6, 300_000, 683.0, 695.0, plan)
    expect("a trade never exceeds 250,000", d["value"] <= 250_000, True)
    expect("wide fallback quote for stock 1", live.wide_quote(134.71), (67, 269))
    return not problems, problems or ["rehearsal game replays to £232,691.82; read-back, back-off, loss limit, share cap and stock 7 rule all behave"]


def check_page():
    """Start ui.py's server on a spare port with a throwaway game, and play the rehearsal through it."""
    import re
    import threading
    import urllib.error
    import urllib.request
    import live
    import ui
    problems = []

    def expect(what, got, want):
        if got != want:
            problems.append(f"{what}: got {got}, expected {want}")

    if not ui.PAGE.exists():
        return False, ["ui.html is missing. The terminal calculator (live.py) still works."]
    plan = live.build_plan([{"stock": k, "prediction": p, "sigma": s} for k, (p, s) in PRACTICE_PLAN.items()])
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # straight to this computer, never through a proxy
    with tempfile.TemporaryDirectory() as folder:
        game = ui.Game(True, plan=plan, path=Path(folder) / "state.json")
        server, address = ui.make_server(game, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            def call(path, body=None, key=server.token):
                data = None if body is None else json.dumps(body).encode()
                request = urllib.request.Request(address.rstrip("/") + path, data=data, headers={"X-Token": key, "Content-Type": "application/json"})
                try:
                    with opener.open(request, timeout=10) as reply:
                        raw = reply.read()
                        return reply.status, (json.loads(raw) if reply.headers.get_content_type() == "application/json" else raw)
                except urllib.error.HTTPError as e:
                    return e.code, {}

            status, page = call("/")
            page = page.decode("utf-8") if status == 200 else ""
            expect("the page is served", status, 200)
            expect("the page carries its key", server.token in page and "__TOKEN__" not in page, True)
            wanted = sorted(set(re.findall(r'url\("(/fonts/[^"]+)"\)', page)))
            expect("the page names its fonts", len(wanted) > 0, True)
            for font in wanted:
                expect(f"font {font.split('/')[-1]}", call(font)[0], 200)
            expect("a request without the key is refused", call("/api/state", key="wrong")[0], 403)
            expect("a change without the key is refused", call("/api/undo", {}, key="wrong")[0], 403)

            for stock, bid, ask, truth, order in PRACTICE_GAME:
                d = call("/api/decide", {"stock": stock, "bid": bid, "ask": ask})[1].get("decision", {})
                expect(f"page order for stock {stock}", (d.get("side"), d.get("shares")), order)
                call("/api/settle", {"stock": stock, "bid": bid, "ask": ask, "side": order[0], "shares": order[1], "truth": truth})
            view = call("/api/state")[1]
            expect("page final cash", view.get("cash"), PRACTICE_FINAL_CASH)
            expect("page rounds", len(view.get("rounds", [])), 10)
            expect("the saved file is the one live.py reads", live.load_state(Path(folder) / "state.json")["cash"], PRACTICE_FINAL_CASH)
            call("/api/undo", {})
            far = call("/api/settle", {"stock": 10, "bid": 557.66, "ask": 562.81, "side": "BUY", "shares": 412, "truth": 5645.4})[1]
            expect("a far-off true price must be typed twice", far.get("need_confirm"), True)
            expect("a crossed quote is refused", call("/api/decide", {"stock": 10, "bid": 570, "ask": 560})[1].get("ok"), False)
        finally:
            server.shutdown()
            server.server_close()
    return not problems, problems or ["ui.py serves the page and its fonts, refuses anything without its key, and replays the rehearsal game to £232,691.82"]


def check_saved_game():
    path = HERE / "game_state.json"
    if not path.exists():
        return True, ["no saved game: live.py will start from £100,000"]
    rounds = json.loads(path.read_text()).get("rounds", [])
    if not rounds:
        return True, ["saved game is empty: live.py will start from £100,000"]
    return False, [f"a REAL game with {len(rounds)} round(s) is already saved. If that is not today's game, start live.py and answer n to start a new one"]


def main():
    parser = argparse.ArgumentParser(description="Pre-flight check for the hackathon.")
    parser.add_argument("--refreeze", action="store_true", help="accept the current data and model outputs as the new reference")
    args = parser.parse_args()

    if args.refreeze or not FROZEN.exists():
        fresh = rerun_models()
        old = json.loads(FROZEN.read_text())["predictions"] if FROZEN.exists() else {}
        FROZEN.write_text(json.dumps({"frozen_on": date.today().isoformat(), "predictions": {str(k): list(v) for k, v in fresh.items()},
                                      "data": data_fingerprints()}, indent=1))
        print(f"Reference frozen in {FROZEN.name}:")
        for k, (p, s) in fresh.items():
            was = f"   (was £{old[str(k)][0]:.2f})" if str(k) in old and abs(old[str(k)][0] - p) > TOLERANCE else ""
            print(f"  stock {k:>2}: £{p:.2f} +- {s:.2f}{was}")
        print("Now run: python3 solutions/run_all.py   then   python3 solutions/preflight.py")
        return 0

    frozen = json.loads(FROZEN.read_text())
    print(f"PRE-FLIGHT CHECK   (reference frozen on {frozen['frozen_on']})")
    results = [("1. data files", check_data(frozen))]
    try:
        results.append(("2. models", check_models(frozen, rerun_models())))
    except ModuleNotFoundError as e:
        results.append(("2. models", (False, [f"a library is missing ({e.name}). Install them with: python3 -m pip install -r requirements.txt"])))
    except Exception as e:                                   # a model that crashes is a failed check, not a crashed pre-flight
        results.append(("2. models", (False, [f"a model failed to run: {type(e).__name__}: {e}"])))
    for name, check in (("3. predictions.csv", lambda: check_csv(frozen)), ("4. calculator", check_calculator), ("5. saved game", check_saved_game), ("6. the page", check_page)):
        try:
            results.append((name, check()))
        except Exception as e:
            results.append((name, (False, [f"the check itself failed: {type(e).__name__}: {e}"])))
    for name, (ok, lines) in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        for line in lines:
            print(f"         {line}")
    failed = [name for name, (ok, _) in results if not ok]
    print()
    if failed:
        print(f"NOT CLEAR: {len(failed)} check(s) failed. Fix them before trading on these numbers.")
        return 1
    print("ALL CLEAR. Start the game with: python3 solutions/ui.py     (or, in the terminal only: python3 solutions/live.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
