# Solutions

One script per stock. Each one explains its dataset's trap in the comment at the top,
fits a model, and prints a prediction with an error estimate for that stock's test row.

```bash
python3 solutions/stock_04.py     # one stock
python3 solutions/run_all.py      # all ten, writes solutions/predictions.csv
```

`predictions.csv` columns:

| Column | Meaning |
|---|---|
| `prediction` | Best guess of the test row's price. |
| `sigma` | One-standard-deviation error for that row (noise plus model uncertainty). |
| `low_68`, `high_68` | Band that should contain the true price about 68% of the time. |
| `low_95`, `high_95` | Band for about 95%. Wider than 2 x sigma where the noise has fat tails (stocks 7, 10). |
| `notebook_recipe`, `notebook_rmse` | What the starter notebook's method (linear regression on the numeric columns) would predict, and the error it would report. Useful for guessing what other teams will quote. |
| `note` | The trap in one line, and the main risk. |

`sigma` only covers what the data can measure. Stocks 2, 6, 8 and 9 predict outside the
range of the training data, so their real risk is larger than `sigma`: read the "Residual
risk" paragraph at the top of each script.

Stock 10 no longer needs `lightgbm`: its full formula was recovered and is fitted directly.

## Game day

```bash
python3 solutions/preflight.py     # before round 1: six checks, PASS or FAIL (about 30 seconds)
python3 solutions/ui.py            # the calculator as a page in your browser
python3 solutions/ui.py --practice # a rehearsal, saved separately from the real game
python3 solutions/live.py          # the same calculator in the terminal, as the fallback
```

`preflight.py` confirms the data files are the ones the predictions were built on, re-runs all
ten models against the frozen numbers in `frozen.json`, checks `predictions.csv`, replays a
scripted game through the calculator and through the page, and checks no old game is saved. If
the organisers hand out new data, the comment at the top of the file says what to do.

`ui.py` starts a small server that only this computer can reach and opens the page. It needs
nothing beyond Python and no internet; its two typefaces are in `ui_fonts/`. Leave its terminal
open. Each round: type the market maker's bid and ask and press Enter, and the order appears as
a ticket, blue for a buy and orange for a sell. Enter the order on the site, then press B or S
and type the shares; the true-price box stays shut until that matches. After settlement, type
the true price and press Enter.

The page does no arithmetic of its own. Every number comes from `live.py`, and both save to the
same file (`game_state.json`, or `practice_state.json` for a rehearsal). If the page or the
browser fails mid-game, run `python3 solutions/live.py`, answer y to continue, and you are on the
same round with the same cash. The sizing rule, the loss limit and the back-off rule are written
out at the top of `live.py`. Do not submit a quote.

## Checks

```bash
python3 solutions/stress_test.py        # do the scripts recover a known answer? (15 to 20 minutes)
python3 solutions/simulate_room.py      # which trade-size cap and sizing rule win most often? (about 3 minutes)
```

`stress_test.py` builds fake copies of each dataset from the formula its script found, with a
known true price, and checks that the script's prediction is unbiased and that its error bars
hold as often as they claim. It ends with what the training data can and cannot rule out for
stocks 6 and 8. Results are saved to `stress_test_results.csv`.

`simulate_room.py` plays the ten rounds thousands of times against a made-up room of teams and
compares caps on our trade size and three sizing rules. Its assumptions about other teams are written at the top of
the file and are easy to change.
