"""The calculator as a page in your browser. Same rules and same saved game as live.py.

    python3 solutions/ui.py                # the real game
    python3 solutions/ui.py --practice     # a rehearsal (saved separately)
    python3 solutions/ui.py --port 8800    # if port 8765 is taken
    python3 solutions/ui.py --no-browser   # print the address instead of opening the browser
    python3 solutions/ui.py --max-shares 500   # if the organisers cap the shares in one trade

It starts a small server that only this computer can reach and opens the page. Leave this
terminal open while you play. Needs nothing beyond Python itself, and no internet.

Every round is saved in the file live.py uses (game_state.json, or practice_state.json for a
rehearsal). If the page or the browser fails mid-game, run `python3 solutions/live.py` (add
--practice for a rehearsal), answer y to continue, and you are on the same round with the same cash.

The page does no arithmetic of its own: every number on it comes from live.py through this file.
"""
import argparse
import json
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live  # noqa: E402

PAGE = HERE / "ui.html"
FONTS = HERE / "ui_fonts"
DEFAULT_PORT = 8765
FAR = 4            # a true price more than this many sizing errors from ours must be typed twice


class Refused(Exception):
    """Something the player typed cannot be used. The message is shown on the page."""


def money(x):
    return f"£{x:,.2f}"


def to_number(value, what):
    try:
        x = float(str(value).replace(",", "").replace("£", "").strip())
    except ValueError:
        raise Refused(f"{what} must be a number.")
    if x != x or x in (float("inf"), float("-inf")):
        raise Refused(f"{what} must be a number.")
    return x


class Game:
    """One saved game plus the rules. Every call re-reads the file, so the terminal and the page can share it."""

    def __init__(self, practice, plan=None, path=None):
        self.practice = practice
        self.plan = plan or live.load_plan()
        self.path = Path(path) if path else live.state_file(practice)
        self.lock = threading.Lock()

    # ---- reading ----------------------------------------------------------------------
    def view(self, state=None):
        s = state or live.load_state(self.path)
        done = [r["stock"] for r in s["rounds"]]
        return {
            "ok": True, "practice": self.practice, "cash": s["cash"], "start_cash": live.START_CASH,
            "share_cap": s.get("share_cap", 0), "backoff": live.backoff_on(s), "rounds": s["rounds"], "done": done,
            "next_stock": next((k for k in sorted(self.plan) if k not in done), None),
            "stocks": {str(k): {"prediction": p["prediction"], "sigma": p["sigma"], "low": p["range"][0], "high": p["range"][1],
                                "wide_quote": list(live.wide_quote(p["prediction"]))} for k, p in sorted(self.plan.items())},
        }

    def _stock(self, value, state):
        try:
            stock = int(value)
        except (TypeError, ValueError):
            raise Refused("Pick a stock from 1 to 10.")
        if stock not in self.plan:
            raise Refused("Pick a stock from 1 to 10.")
        if any(r["stock"] == stock for r in state["rounds"]):
            raise Refused(f"Stock {stock} is already settled. Undo the last round if it needs redoing.")
        return stock

    def _quote(self, bid, ask):
        bid, ask = to_number(bid, "Their bid"), to_number(ask, "Their ask")
        if bid <= 0:
            raise Refused("Their bid must be above zero.")
        if ask <= bid:
            raise Refused("Their ask must be above their bid. Check both against the screen.")
        return bid, ask

    def decide(self, stock, bid, ask):
        s = live.load_state(self.path)
        stock = self._stock(stock, s)
        bid, ask = self._quote(bid, ask)
        d = live.decide(stock, s["cash"], bid, ask, self.plan, backoff=live.backoff_on(s), share_cap=s.get("share_cap", 0))
        notes = list(d["notes"])
        if d["edge"] == 0 and not notes:
            notes.append("no edge: our price is inside their quote, so this is the smallest trade allowed")
        gap = d["mid"] / d["prediction"] - 1
        if abs(gap) > 0.5:
            notes.insert(0, f"their quote is {abs(gap):.0%} {'above' if gap > 0 else 'below'} our price: check it against the screen before going on")
        low, high = d["range"]
        return {"ok": True, "decision": {
            "stock": stock, "bid": bid, "ask": ask, "side": d["side"], "shares": d["shares"], "price": d["price"], "value": d["value"],
            "max_shares": d["max_shares"], "edge": d["edge"], "edge_in_sigmas": d["edge_in_sigmas"], "notes": notes,
            "prediction": d["prediction"], "has_range": low < high, "near_end": d["near_end"],
            "if_right": d["pnl_if_we_are_right"], "at_near_end": d["pnl_at_near_end"],
            "worst": d["pnl_worst_plausible"], "if_their_mid": d["pnl_if_mm_mid_is_right"]}}

    # ---- changing ---------------------------------------------------------------------
    def settle(self, stock, bid, ask, side, shares, truth, confirmed=False):
        with self.lock:
            s = live.load_state(self.path)
            stock = self._stock(stock, s)
            bid, ask = self._quote(bid, ask)
            side = str(side).upper()
            if side not in ("BUY", "SELL"):
                raise Refused("Choose Buy or Sell.")
            shares = to_number(shares, "Shares")
            if shares != int(shares) or shares < 1:
                raise Refused("Shares must be a whole number of at least 1.")
            truth = to_number(truth, "The true price")
            if truth <= 0:
                raise Refused("The true price must be above zero.")
            p = self.plan[stock]
            if abs(truth - p["prediction"]) > FAR * p["sigma"] and not confirmed:
                return {"ok": False, "need_confirm": True,
                        "error": f"{money(truth)} is far from our {money(p['prediction'])}. Check it against the site, then settle again to confirm."}
            was_on = live.backoff_on(s)
            r = live.settle(s, self.plan, stock, bid, ask, side, int(shares), truth)
            live.save_state(self.path, s)
            return {**self.view(s), "round": r, "backoff_triggered": live.backoff_on(s) and not was_on}

    def undo(self):
        with self.lock:
            s = live.load_state(self.path)
            if not s["rounds"]:
                raise Refused("There is no round to undo.")
            r = s["rounds"].pop()
            s["cash"] = r["cash_before"]
            live.save_state(self.path, s)
            return {**self.view(s), "undone": r["stock"]}

    def set_cash(self, cash):
        with self.lock:
            cash = to_number(cash, "Cash")
            if cash < 0:
                raise Refused("Cash cannot be below zero.")
            s = live.load_state(self.path)
            s["cash"] = round(cash, 2)
            live.save_state(self.path, s)
            return self.view(s)

    def set_share_cap(self, cap):
        with self.lock:
            cap = to_number(cap, "The share cap")
            if cap != int(cap) or cap < 0:
                raise Refused("The share cap must be a whole number. Use 0 for no cap.")
            s = live.load_state(self.path)
            s["share_cap"] = int(cap)
            live.save_state(self.path, s)
            return self.view(s)

    def reset(self, word):
        with self.lock:
            if word != "RESET":
                raise Refused("Type RESET in capitals to start a new game.")
            old = live.load_state(self.path)
            s = live.new_state()
            s["share_cap"] = old.get("share_cap", 0)
            live.save_state(self.path, s)
            return self.view(s)


def make_server(game, port=DEFAULT_PORT):
    """Return (server, address). Only this computer can reach it, and only the page it serves can use it."""
    token = secrets.token_urlsafe(18)
    fonts = {p.name: p for p in FONTS.glob("*.woff2")} if FONTS.is_dir() else {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "Calculator"

        def log_message(self, *args):          # keep the terminal quiet
            pass

        def _send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, code=200):
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _allowed(self, need_token):
            # the Host check stops another site reaching this server under a borrowed name;
            # the token stops any other page on this computer from changing the game
            host = self.headers.get("Host", "")
            if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                return False
            return not need_token or secrets.compare_digest(self.headers.get("X-Token", ""), token)

        def do_GET(self):
            path = self.path.split("?")[0]
            if not self._allowed(need_token=path.startswith("/api/")):
                return self._json({"ok": False, "error": "not allowed"}, 403)
            if path == "/":
                html = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", token)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(game.view())
            if path.startswith("/fonts/") and path[7:] in fonts:
                return self._send(200, fonts[path[7:]].read_bytes(), "font/woff2")
            self._json({"ok": False, "error": "not found"}, 404)

        def do_POST(self):
            if not self._allowed(need_token=True) or "application/json" not in self.headers.get("Content-Type", ""):
                return self._json({"ok": False, "error": "not allowed"}, 403)
            try:
                size = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(size)) if 0 < size <= 10_000 else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._json({"ok": False, "error": "That request could not be read."}, 400)
            g = body.get
            try:
                actions = {
                    "/api/decide": lambda: game.decide(g("stock"), g("bid"), g("ask")),
                    "/api/settle": lambda: game.settle(g("stock"), g("bid"), g("ask"), g("side"), g("shares"), g("truth"), bool(g("confirmed"))),
                    "/api/undo": game.undo,
                    "/api/cash": lambda: game.set_cash(g("cash")),
                    "/api/share_cap": lambda: game.set_share_cap(g("cap")),
                    "/api/reset": lambda: game.reset(g("word")),
                }
                if self.path not in actions:
                    return self._json({"ok": False, "error": "not found"}, 404)
                self._json(actions[self.path]())
            except Refused as e:
                self._json({"ok": False, "error": str(e)})
            except Exception as e:             # never leave the page waiting: say what broke
                self._json({"ok": False, "error": f"The calculator hit a problem: {type(e).__name__}: {e}"}, 500)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.token = token
    return server, f"http://127.0.0.1:{server.server_port}/"


def main():
    parser = argparse.ArgumentParser(description="The calculator as a page in your browser.")
    parser.add_argument("--practice", action="store_true", help="a rehearsal, saved separately from the real game")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="print the address instead of opening the browser")
    parser.add_argument("--max-shares", type=int, help="the most shares the site allows in one trade")
    args = parser.parse_args()

    game = Game(args.practice)
    if args.max_shares is not None:
        game.set_share_cap(args.max_shares)
    try:
        server, address = make_server(game, args.port)
    except OSError:
        print(f"Port {args.port} is already in use. If the calculator is already running, use that browser tab.")
        print(f"Otherwise start it on another port:  python3 solutions/ui.py --port {args.port + 35}" + ("  --practice" if args.practice else ""))
        return 1
    view = game.view()
    print("=" * 66)
    print(f"  {'PRACTICE' if args.practice else 'REAL GAME'} calculator is running at  {address}")
    print(f"  {len(view['rounds'])} round(s) saved, cash {money(view['cash'])}")
    print("  Leave this window open. Press Ctrl+C to stop; everything is saved.")
    print("  Do NOT submit a quote on the site.")
    print("=" * 66)
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped; everything so far is saved")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
