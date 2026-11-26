# QMML Market Making Hackathon

My entry for the QMML Market Making Hackathon (26 November 2026), which **won 1st place out of 55 teams**, turning £100,000 into £524,338: ten prediction models, a trade-sizing calculator, and a record of every round.

The plan in one line: work out what each stock is really worth, never become the market maker, and trade hard against the market maker whenever their quote is far from that value.

> **The one rule I never broke: do not be the market maker.** Every round I submitted a deliberately wide quote, a bid at about half my price and an ask at about double it, so it could never be the tightest in the room. That is why my spread was so large. The money comes from trading against whoever does take the seat when they get the price wrong, and losing almost nothing when they get it right.
>
> **And the second rule: all or nothing.** I was a very risk-averse trader. When my model was confident the market maker was clearly wrong, I put my entire portfolio into the trade, as much as the game allowed (rounds 1, 2, 5, 6, 8 and 10). When it wasn't, I traded the minimum, buying or selling 10 shares (rounds 3, 4, 7 and 9). I only bet big when I was sure.

## Contents

- [The game](#the-game)
- [Strategy](#strategy)
- [The codebase](#the-codebase)
- [The ten stocks](#the-ten-stocks)
- [Running it](#running-it)
- [Round by round](#round-by-round)
- [Result](#result)

## The game

- Ten rounds, one stock per round. Every team starts with £100,000.
- **Quote phase.** Each team may submit a sealed bid and ask. Quoting is optional.
- The team with the tightest spread becomes the **market maker** for that round.
- **Trade phase.** Every other team makes one trade against the market maker: buy at their ask or sell at their bid. A trade is at least 10 shares, and its value can be no more than your cash, capped at £250,000.
- **Settlement.** The true price is revealed. Buyers make (true price − ask) per share, sellers make (bid − true price), and the market maker takes the other side of every trade.
- Cash at or below zero means elimination.

Each stock comes as a dataset: training rows with prices, and one test row without. The true price revealed at settlement is that test row's price. So the game is ten prediction problems, plus the question of how much to bet on each answer.

## Strategy

### Avoid the market-maker seat

The market maker earns half the spread on each share traded with them, but risks every team's full stake times their own error, with no cap. To win the seat in a room of about 70 teams you need a spread narrower than the noise in the price itself. That is pence per share of reward for pounds per share of risk, and one wrong model means elimination.

So I never competed for the seat. Each round I submitted a deliberately wide quote, with a bid at about half my price and an ask at about double it (for stock 1, £67 / £269). A spread that wide can never be the tightest, so it can never win the seat, and the calculator printed it for each stock.

### Trade against a wrong market maker, and size by the edge

Each dataset has a trap that the starter notebook and default models fall into, so the market maker is often far off. Trading against them is lopsided: a buy at their ask wins the size of their mistake if I am right, and loses only about their half-spread if they turn out to be right.

| Where my price sits | Side | Size |
|---|---|---|
| Above their ask | Buy at the ask | (cash / price) × min(1, edge / sizing error) |
| Below their bid | Sell at the bid | (cash / price) × min(1, edge / sizing error) |
| Inside their quote | The side my price leans | the minimum 10 shares |

- **Edge**: the gap between my price and the price I trade at.
- **Sizing error**: roughly how far the true price can land from my price. It is set wider than the model's own error on stocks whose prediction depends on an assumption the data cannot check (2, 7, 8 and 9).
- An edge of one sizing error or more means the full amount, up to the £250,000 limit.

A simulation of a 70-team room found that full size beats a half-cash cap on every measure, including the bad days, because a buy against a wrong market maker risks so little.

### All or nothing in practice

The sizing rule above almost always lands at one of two extremes:

- **The market maker is clearly wrong** (their quote is more than one sizing error from my price): I put my entire portfolio into the trade, up to the £250,000 limit. Every big round in this hackathon was one of these.
- **The market maker is about right** (my price is inside their quote, or only just outside it): I trade the minimum, buying or selling 10 shares on the side my price leans. That keeps me out of the site's random 10-share trade and risks a few pounds at most.

I didn't take big positions on a hunch or on a tight market. The cost of that discipline is a few pounds in the quiet rounds. The benefit, as round 7 shows, is never giving back a large profit when a fairly priced market moves the wrong way.

### Safety rules on top

- **Loss limit**: no trade may lose more than 15% of cash, even if the true price is at the far end of that stock's plausible range and the noise goes two sizing errors against me.
- **Back-off**: stocks 1, 3 and 4 are my surest prices. If the true price misses by more than two sizing errors on two of them, every later trade is halved.
- **Stock 7**: 2% of its training prices are 100 times too large. A short could lose about £5,800 a share if the revealed price is one of those, so I only sell it for a very large edge.
- **Read-back**: before submitting, I type the order back into the calculator. It must say Match.

## The codebase

```
datasets/                  the organisers' data: stock_k_train.csv and stock_k_test.csv for k = 1..10,
                           plus "Copy of export.csv" (two extra columns for stock 8, matched by uid)
solutions/
  common.py                shared helpers: loading, least squares with error bars, the notebook baseline
  stock_01.py .. stock_10.py
                           one model per stock; each file starts by explaining the trap in its dataset
  run_all.py               runs all ten and writes predictions.csv
  predictions.csv          the ten prices with 68% and 95% bands
  live.py                  the trading calculator in the terminal, and the home of every rule
  ui.py, ui.html           the same calculator as a local web page (standard library only, works offline)
  ui_fonts/                the page's typefaces (SIL Open Font License)
  preflight.py             six PASS/FAIL checks to run before round 1
  frozen.json              fingerprints of the data files and the frozen predictions preflight checks against
  stress_test.py           runs every model on synthetic data with a known answer
  stress_test_results.csv  the results: bias and band coverage per stock
  simulate_room.py         Monte Carlo of a 70-team room, used to choose the sizing rule
  room_simulation_results.txt
screenshots/               screenshots from the day, used below
```

### Models

Every stock script returns a prediction, an honest error and a note. They are deliberately transparent, so each one reads as an explanation of its dataset rather than a black box. The methods used across them:

- ordinary and weighted least squares, with a noise model where the noise depends on a feature
- forward selection with BIC model averaging when there are many more features than signal
- category × feature interactions, and a missing-not-at-random indicator
- a robust fit with Student-t weights after repairing unit errors in the prices
- a table join on uid to bring in a second file
- a changepoint, weekly effects and a time-varying coefficient for a time series
- a periodogram scan that found a hidden sine wave, and 2-D partial dependence to recover a formula term by term

### How the predictions were checked

- **Stress test**: each script was run hundreds of times on synthetic data built from a known formula. Every script came out unbiased, and its 68% and 95% bands held at roughly 68% and 95%.
- **Independent rebuild**: a second, separate attempt from the raw data alone landed within £1 of all ten prices.
- **Exhaustive search**: every dataset was scanned for hidden waves, two- and three-way products, row-order effects and uid patterns. Nothing beyond what the scripts use turned up on stocks 1 to 9.
- **Room simulation**: 20,000 simulated games against a mix of notebook, gradient-boosting, sharp and erratic teams were used to choose the sizing rule.

### The calculator

`live.py` holds the rules. `ui.py` serves a page that calls it, so both give identical answers and save to the same file. Each round: type the market maker's bid and ask, and the order appears as a ticket, blue for buy and orange for sell, with what it makes if I am right, in the worst plausible case, and if the market maker is right. I type the order back as the site shows it, and the true-price box stays locked until it matches. After settlement I enter the true price, and it updates cash and applies the back-off rule.

## The ten stocks

| Stock | Trap | Prediction | Sizing error |
|---|---|---|---|
| 1 | None: a plain linear formula | £134.71 | 3.0 |
| 2 | 140 rows, 100 correlated features; test row far outside the data | £101.85 | 8.6 |
| 3 | A curved formula; a decoy feature at 3.7 when all others lie in 0 to 1 | £291.95 | 3.0 |
| 4 | A leaked column that is blank in the test row; noise that depends on x5 | £69.02 | 0.6 |
| 5 | Per-sector slopes, a rare sector, and a blank that means "high" | £137.78 | 5.0 |
| 6 | The test row sits in a gap in the data, at the top of a parabola | £905.70 | 6.0 |
| 7 | 2% of prices are 100 times too large; fat-tailed noise | £58.70 | 4.0 |
| 8 | Two key columns live in a separate file; a product term far outside the data | £146.70 | 11 |
| 9 | Trend, a jump, weekly effects and a growing coefficient, 91 days past the data | £162.86 | 4.0 |
| 10 | 120,000 rows; a hidden wave, a staircase and switching terms | £573.40 | 4.5 |

The opening comment of each `stock_XX.py` explains its dataset in full.

## Running it

Python 3.10 or later.

```bash
python3 -m pip install -r requirements.txt   # for the models; the calculator needs nothing extra
python3 solutions/preflight.py               # ALL CLEAR means the data, models and calculator are as tested
python3 solutions/ui.py                      # the calculator in the browser (add --practice for a rehearsal)
python3 solutions/live.py                    # the same calculator in the terminal
python3 solutions/run_all.py                 # rebuild predictions.csv from the data
```

## Round by round

My team on the site was **Risk Without Return**. Each round below shows the calculator page and the site's execution tape.

| Round | Stock | My quote | Market maker's quote | My trade | My price | True price | Error | Profit | Cash after |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | £67 / £269 | £718.25 / £718.26 | Sell 139 at £718.25 | £134.71 | £135.98 | 0.93% | +£80,935.53 | £180,935.53 |
| 2 | 2 | £51 / £204 | £86.00 / £86.10 | Buy 2,101 at £86.10 | £101.85 | £111.48 | 8.64% | +£53,323.38 | £234,258.91 |
| 3 | 3 | £146 / £584 | £291.00 / £293.00 | Sell 10 at £291.00 | £291.95 | £292.22 | 0.09% | −£12.20 | £234,246.71 |
| 4 | 4 | £35 / £138 | £68.90 / £69.20 | Sell 10 at £68.90 | £69.02 | £68.66 | 0.52% | +£2.40 | £234,249.11 |
| 5 | 5 | £69 / £276 | £120.50 / £121.50 | Buy 1,927 at £121.50 | £137.78 | £138.48 | 0.51% | +£32,720.46 | £266,969.57 |
| 6 | 6 | £453 / £1,811 | £699.00 / £700.00 | Buy 357 at £700.00 | £905.70 | £912.30 | 0.72% | +£75,791.10 | £342,760.67 |
| 7 | 7 | £29 / £117 | £59.00 / £61.00 | Buy 10 at £61.00 | £58.70 | £57.32 | 2.41% | −£36.80 | £342,723.87 |
| 8 | 8 | £73 / £293 | £88.99 / £89.00 | Buy 2,808 at £89.00 | £146.70 | £153.28 | 4.29% | +£180,498.24 | £523,222.11 |
| 9 | 9 | £81 / £326 | £162.80 / £162.90 | Buy 10 at £162.90 | £162.86 | £159.54 | 2.08% | −£33.60 | £523,188.51 |
| 10 | 10 | £287 / £1,147 | £564.95 / £564.96 | Buy 442 at £564.96 | £573.40 | £567.56 | 1.03% | +£1,149.20 | £524,337.71 |

**My quote** is the bid and ask I submitted: about half and double my price, so it could never win the seat. **Error** is how far my prediction was from the true price, as a percentage of the true price.

### Round 1: stock 1

<p>
  <img src="screenshots/round01_calculator.png" alt="Calculator page for round 1: market maker quote 718.25 / 718.26, order SELL 139 at 718.25, matched" width="49%">
  <img src="screenshots/round01_execution_tape.png" alt="Execution tape for round 1: settled at a true price of 135.98; Risk Without Return sold 139 at 718.25" width="40%">
</p>

**My quote.** I submitted **£67 / £269**, a spread of £202, far too wide to win the seat.

**Their quote.** The market maker quoted **£718.25 / £718.26**, a spread of just 1p. They won the seat by being the tightest in the room, but their price was more than five times my prediction of **£134.71**. Stock 1 is the cleanest dataset in the set: a plain linear formula with noise of about £3, and a test row in the middle of the training data. So there was no doubt which side to be on.

**The trade.** With my price far below their bid, the rule says sell, and with an edge of about £584 a share (roughly 195 sizing errors), at full size. I sold **139 shares at £718.25**, a sale worth £99,837 and the most my £100,000 allowed. The calculator flagged that the quote was 433% above my price, so I checked it against the screen before typing the order back and getting a Match.

A short has no ceiling on its loss, so this is normally where to be careful. Here the market maker's own price was the worst case: even if the truth had sat at their mid, the trade lost about £1. If it landed anywhere near my model, it made about £80,000.

**The result.** The true price came in at **£135.98**, £1.27 from my prediction and well inside its error. The sale made **+£80,935.53**, taking cash to **£180,935.53**.

<p><img src="screenshots/round01_after_settlement.png" alt="Calculator after round 1 settled: cash 180,935.53, back-off off, stock 1 SELL 139 at 718.25, true 135.98 against our 134.71, profit 80,935.53" width="50%"></p>

The calculator's books matched the site: cash of £180,935.53, and back-off still off because stock 1 landed well within its error.

**Prediction against the truth.** I predicted **£134.71**; the true price was **£135.98**, an error of **0.93%**.

The tape shows several other teams made exactly the same trade, while a few sold only the minimum 10 shares and made about £5,800. After round 1 I was **joint 2nd**.

I stayed out of the market-maker seat, as planned. This round shows why: the market maker took the other side of 40 trades at a price £582 too high.

### Round 2: stock 2

<p>
  <img src="screenshots/round02_calculator.png" alt="Calculator page for round 2: market maker quote 86.00 / 86.10, order BUY 2,101 at 86.10, matched" width="49%">
  <img src="screenshots/round02_execution_tape.png" alt="Execution tape for round 2: settled at a true price of 111.48; Risk Without Return bought 2,101 from Tick Tock Traders at 86.10" width="40%">
</p>

**My quote.** I submitted **£51 / £204**, a spread of £153, far too wide to win the seat.

**Their quote.** Tick Tock Traders made the market at **£86.00 / £86.10**, a 10p spread. My price was **£101.85**, with a plausible range of £95 to £102. Stock 2 is the hard one: 140 rows, 100 correlated features, and a test row far outside the training data, where models that spread weight across look-alike features land well short. The market maker's quote looked like one of those.

**The trade.** My price was above their ask, so the rule says buy. The edge was £15.75 a share, about 1.8 sizing errors (stock 2's sizing error is set wide, at 8.6, because the prediction depends on the model holding far outside the data). Anything over one sizing error means full size, so I bought **2,101 shares at £86.10**, worth £180,896 and the most my cash allowed. Even the bottom of the plausible range, £95, was well above their ask. That left the worst plausible case at about −£7,700, against +£33,000 if my price was right.

**The result.** The true price was **£111.48**, higher still than my prediction. The buy made **+£53,323.38**, taking cash to **£234,258.91**.

<p><img src="screenshots/round02_after_settlement.png" alt="Calculator after round 2: cash 234,258.91, back-off off; stock 2 BUY 2,101 at 86.10, true 111.48 against our 101.85, profit 53,323.38" width="50%"></p>

**Prediction against the truth.** I predicted **£101.85**; the true price was **£111.48**, an error of **8.64%**.

My prediction missed by £9.63, about 1.1 sizing errors and just above the top of the plausible range. That is the risk I had flagged on this stock, and why its sizing error was set wider than the model's own. Here the miss went in my favour. Stock 2 is not one of the back-off stocks, so sizes stayed at full strength.

Others on the tape bought too, but mostly 10 to 100 shares; one bought 800. Sizing by the edge was what turned a correct direction into a large profit. After round 2 I was **2nd**.

### Round 3: stock 3

<p>
  <img src="screenshots/round03_calculator.png" alt="Calculator page for round 3: market maker quote 291 / 293, order SELL 10 at 291.00 with a no-edge warning, matched" width="49%">
  <img src="screenshots/round03_execution_tape.png" alt="Execution tape for round 3: settled at a true price of 292.22; Risk Without Return sold 10 at 291.00" width="40%">
</p>

**My quote.** I submitted **£146 / £584**, a spread of £438, far too wide to win the seat.

**Their quote.** For the first time, the market maker got it about right: **£291.00 / £293.00**, with my price of **£291.95** sitting inside their quote. Stock 3 has a curved formula and a decoy feature far outside its range. This market maker had evidently modelled the curve and ignored the decoy.

**The trade.** With my price inside their quote there was no edge, so the rule calls for the minimum trade on the side my price leans. £291.95 was just below their mid of £292, so I sold **10 shares at £291.00**. Trading the minimum also avoided the site's random 10-share trade for anyone who doesn't trade, which could have landed on either side. The most at stake was about £69 in the worst plausible case.

**The result.** The true price was **£292.22**, 27p from my prediction. The sale lost **£12.20**, leaving cash at **£234,246.71**.

<p><img src="screenshots/round03_after_settlement.png" alt="Calculator after round 3: cash 234,246.71, back-off off; stock 3 SELL 10 at 291.00, true 292.22 against our 291.95, loss 12.20" width="50%"></p>

**Prediction against the truth.** I predicted **£291.95**; the true price was **£292.22**, an error of **0.09%**.

Stock 3 is one of the three back-off stocks, and it landed well within its error, so sizes stayed at full strength for the rounds ahead. This is the other half of the strategy: when the market maker is right, there is nothing to win, so the job is to lose as little as possible and wait for the next mistake. A team that had tried to make this market would have competed with a sharp quote for a few pence a share. I was still **2nd** after round 3.

### Round 4: stock 4

<p>
  <img src="screenshots/round04_calculator.png" alt="Calculator page for round 4: market maker quote 68.90 / 69.20, order SELL 10 at 68.90 with a no-edge warning, matched" width="49%">
  <img src="screenshots/round04_execution_tape.png" alt="Execution tape for round 4: settled at a true price of 68.66; Risk Without Return sold 10 at 68.90" width="40%">
</p>

**My quote.** I submitted **£35 / £138**, a spread of £103, far too wide to win the seat.

**Their quote.** Another market maker who got it about right: **£68.90 / £69.20**, a 30p spread, with my price of **£69.02** inside it. Stock 4's trap is a column that predicts the price almost perfectly in training but is blank in the test row. This market maker hadn't fallen for it.

**The trade.** As in round 3, there was no edge, so I made the minimum trade on the side my price leaned. £69.02 was just below their mid, so I sold **10 shares at £68.90**.

**The result.** The true price was **£68.66**, 36p from my prediction and well inside its error. The sale made **+£2.40**, taking cash to **£234,249.11**.

<p><img src="screenshots/round04_after_settlement.png" alt="Calculator after round 4: cash 234,249.11, back-off off; four rounds listed, stock 4 SELL 10 at 68.90, true 68.66 against our 69.02, profit 2.40" width="50%"></p>

**Prediction against the truth.** I predicted **£69.02**; the true price was **£68.66**, an error of **0.52%**.

Stock 4 is the last of the three back-off stocks, and all three (1, 3 and 4) landed within two sizing errors. That confirmed the models were working, so sizes stayed at full strength for the big rounds still to come. Two quiet rounds in a row cost me nothing, and I kept my place.

### Round 5: stock 5

<p>
  <img src="screenshots/round05_calculator.png" alt="Calculator page for round 5: market maker quote 120.50 / 121.50, order BUY 1,927 at 121.50, matched" width="49%">
  <img src="screenshots/round05_execution_tape.png" alt="Execution tape for round 5: settled at a true price of 138.48; Risk Without Return bought 1,927 from Optimal minds 2 at 121.50" width="40%">
</p>

**My quote.** I submitted **£69 / £276**, a spread of £207, far too wide to win the seat.

**Their quote.** Optimal minds 2 made the market at **£120.50 / £121.50**, a £1 spread. My price was **£137.78**, with a plausible range of £133 to £138. The gap was smaller than the market makers' mistakes in rounds 1 and 2, but it was still well outside my error. Stock 5 has two traps: a rare sector with its own steep slope, and a blank in the test row that means "high". A quote near £120 is where a model lands if it misses both.

**The trade.** My price was above their ask, so the rule says buy. The edge was £16.28 a share, about 3.3 sizing errors, which is well past the one sizing error needed for full size. I bought **1,927 shares at £121.50**, worth £234,131 and the most my cash allowed. Even the bottom of the plausible range, £133, was £11.50 above their ask. The calculator's worst plausible case was still a profit, +£2,505. The only way to lose was if the market maker's own mid turned out right, and then the loss was about £964.

**The result.** The true price was **£138.48**. The buy made **+£32,720.46**, taking cash to **£266,969.57**.

<p><img src="screenshots/round05_after_settlement.png" alt="Calculator after round 5: cash 266,969.57, back-off off; stock 5 BUY 1,927 at 121.50, true 138.48 against our 137.78, profit 32,720.46" width="50%"></p>

**Prediction against the truth.** I predicted **£137.78**; the true price was **£138.48**, an error of **0.51%**.

The true price landed at the top of my plausible range, which says the blank in the test row really was the "blank means high" kind. Treating that blank as information, rather than filling it with an average, was worth about £5 a share here.

The tape shows a crowd of buyers this time, several of them in size (800 to 1,500 shares), so more teams had spotted this mistake than in round 2. Sizing by the edge still made mine, at 1,927 shares, the largest trade in the part of the tape shown. After round 5 I was still **2nd**.

### Round 6: stock 6

<p>
  <img src="screenshots/round06_calculator.png" alt="Calculator page for round 6: market maker quote 699.00 / 700.00, order BUY 357 at 700.00 with a warning that their price is inside the plausible range, matched" width="49%">
  <img src="screenshots/round06_execution_tape.png" alt="Execution tape for round 6: settled at a true price of 912.30; Risk Without Return bought 357 from Vibes at 700.00" width="40%">
</p>

**My quote.** I submitted **£453 / £1,811**, a spread of £1,358, far too wide to win the seat.

**Their quote.** Vibes made the market at **£699.00 / £700.00**, against my price of **£905.70**: a £206 gap, the biggest mistake since round 1. Stock 6 is the dataset where the test row sits in a gap in the training data, right at the top of a hill no training row reaches. Tree models cannot predict above prices they have seen, so they land at about £690. Vibes' quote looked exactly like that.

**The trade.** My price was above their ask, so the rule says buy. The edge was £205.70 a share, about 34 sizing errors. For the first time, the cap that bound me was the game's £250,000 limit per trade rather than my cash (£266,970): I bought **357 shares at £700.00**, worth £249,900.

The calculator flagged one thing: the bottom of my plausible range for stock 6 is £691, which is what the tree models say if the curve breaks inside the gap, and their price sat just above it. So the trade would win at my price and lose a little at the near end. The numbers made that an easy call. At my price it made about £73,000. At £691 it lost about £3,200, and in the worst plausible case about £7,500, under 3% of my cash. That was well inside the 15% loss limit, so it didn't cut the size.

**The result.** The true price was **£912.30**. The buy made **+£75,791.10**, my biggest round after round 1, taking cash to **£342,760.67**.

<p><img src="screenshots/round06_after_settlement.png" alt="Calculator after round 6: cash 342,760.67, back-off off; stock 6 BUY 357 at 700.00, true 912.30 against our 905.70, profit 75,791.10" width="50%"></p>

**Prediction against the truth.** I predicted **£905.70**; the true price was **£912.30**, an error of **0.72%**.

The curve held across the gap. The true price was at the top of the hill, a little above even the top of my plausible range, and nowhere near the £690 the tree models give. Many teams on the tape bought too, mostly 125 to 300 shares. Mine was the largest trade in the part of the tape shown. After round 6 I was still **2nd**.

### Round 7: stock 7, and taking the lead

<p>
  <img src="screenshots/round07_calculator.png" alt="Calculator page for round 7: market maker quote 59.00 / 61.00, order BUY 10 at 61.00 under the stock 7 rule, matched" width="49%">
  <img src="screenshots/round07_execution_tape.png" alt="Execution tape for round 7: settled at a true price of 57.32; Risk Without Return bought 10 from Latent Alpha at 61.00" width="40%">
</p>

**My quote.** I submitted **£29 / £117**, a spread of £88, far too wide to win the seat.

**Their quote.** Latent Alpha made the market at **£59.00 / £61.00**. My price was **£58.70**, just below their bid. Stock 7 is the dirty dataset: 2% of its training prices are 100 times too large, and the noise has fat tails. This market maker had clearly cleaned the data, because their quote was within a pound of mine. There was no real mistake to trade against.

**The trade.** With my price 30p below their bid, the plain rule would have sold a small amount. But stock 7 has its own rule: never go short for a small edge. If the revealed price were one of the 100-times errors, a short would lose about £5,800 a share. So the calculator switched the order to the minimum buy, and I bought **10 shares at £61.00**. Win or lose, this round was never going to move my cash by more than about £100.

**The result.** The true price was **£57.32**. My 10 shares lost **£36.80**, leaving cash at **£342,723.87**.

<p><img src="screenshots/round07_after_settlement.png" alt="Calculator after round 7: cash 342,723.87, back-off off; stock 7 BUY 10 at 61.00, true 57.32 against our 58.70, loss 36.80" width="50%"></p>

**Prediction against the truth.** I predicted **£58.70**; the true price was **£57.32**, an error of **2.41%**, well within this stock's fat-tailed noise.

**How I took first place.** Going into this round, the team in first was **Out of Sample**. They bought too, but **1,290 shares at £61.00**:

<p><img src="screenshots/round07_execution_tape_out_of_sample.png" alt="Execution tape for round 7: Out of Sample bought 1,290 shares from Latent Alpha at 61.00; Point of no return bought 4,098" width="45%"></p>

At £57.32 that trade lost about **£4,750**, against my £36.80, and it was enough to put me in **1st**.

The difference wasn't the direction. It was the size. The market maker's spread was only £2 and their mid was a pound from the answer, so there was no edge to justify a large position, especially on the one stock with a known tail risk. My sizing rule scales the trade by the edge, so a quote this close to my price gives the minimum. Out of Sample put a large stake on a market that was already priced about right, and the noise went against them. Another team, Point of no return, bought 4,098 shares at £61.00 and lost about £15,000 the same way.

This is the strategy working as designed. When the market maker gets it right, trade the minimum, lose almost nothing, and let the teams who bet big on a fair price give their profits back.

### Round 8: stock 8

<p>
  <img src="screenshots/round08_calculator.png" alt="Calculator page for round 8: market maker quote 88.99 / 89.00, order BUY 2,808 at 89.00, matched" width="49%">
  <img src="screenshots/round08_execution_tape.png" alt="Execution tape for round 8: settled at a true price of 153.28; Risk Without Return bought 2,808 from Machine Team at 89.00" width="40%">
</p>

I went into this round in **1st place**.

**My quote.** I submitted **£73 / £293**, a spread of £220, far too wide to win the seat.

**Their quote.** Machine Team made the market at **£88.99 / £89.00**, a 1p spread. My price was **£146.70**. Stock 8 is the dataset with the missing file: two of the columns that drive the price aren't in the stock 8 files at all, but in a separate file, "Copy of export.csv", matched by row id. On top of that, a product of two columns sits nearly three times beyond anything in training. A model without the extra file, or without the product, lands far too low, and £89 looked like exactly that.

**The trade.** My price was above their ask, so the rule says buy. The edge was £57.70 a share, about 5.2 sizing errors, even with stock 8's sizing error set wide at 11 because of that product term. That is the all-or-nothing case: I bought **2,808 shares at £89.00**, worth £249,912, the most the £250,000 limit allowed.

This was the safest big trade of the day. The bottom of my plausible range, £121, was still £32 above their ask, so the calculator's worst plausible case was a profit of +£61,271. The only losing outcome was the market maker's own mid turning out right, which would have cost £14.

**The result.** The true price was **£153.28**. The buy made **+£180,498.24**, my biggest round by far, taking cash to **£523,222.11**.

<p><img src="screenshots/round08_after_settlement.png" alt="Calculator after round 8: cash 523,222.11, back-off off; stock 8 BUY 2,808 at 89.00, true 153.28 against our 146.70, profit 180,498.24" width="50%"></p>

**Prediction against the truth.** I predicted **£146.70**; the true price was **£153.28**, an error of **4.29%**, comfortably inside the plausible range of £121 to £163.

The true price came in above my prediction, the direction the two borderline extra terms in this dataset would have pushed it. Many teams on the tape bought in size this round, several at the same 2,808 limit, so the mistake was widely spotted. Machine Team took the other side of every one of those trades at £64 a share below the true price. It was the clearest example of the day of why I never wanted the seat.

After round 8 I was **1st**, and I stayed there to the end.

### Round 9: stock 9, and the second-place team takes the seat

<p>
  <img src="screenshots/round09_calculator.png" alt="Calculator page for round 9: market maker quote 162.80 / 162.90, order BUY 10 at 162.90 with a no-edge warning, matched" width="49%">
  <img src="screenshots/round09_execution_tape.png" alt="Execution tape for round 9: settled at a true price of 159.54; Out of Sample is the market maker, Risk Without Return bought 10 from them at 162.90" width="40%">
</p>

**My quote.** I submitted **£81 / £326**, a spread of £245, far too wide to win the seat.

**Their quote.** This round's market maker was **Out of Sample**, the team I had overtaken in round 7 and now in 2nd, about £5,000 behind me. They quoted **£162.80 / £162.90**, a spread of only 10p, tight enough to win the seat outright. My price of **£162.86** sat inside it.

**Why they took the seat.** A team behind on the last rounds has to take more risk to catch up, and making the market is the biggest risk available: you trade against everyone at once. But a market maker who gets the price right earns only about half the spread, here 5p a share. Closing a £5,000 gap on 5p a share means tens of thousands of shares traded against you, and there weren't enough teams trading that much to supply it. Their real chance was the room trading the wrong way against a quote that was right.

**The trade.** With my price inside their quote there was no edge, so I made the minimum trade on the side my price leaned. £162.86 was just above their mid, so I bought **10 shares at £162.90**. I was 1st, so this was not the round to take risk. A minimum trade meant that wherever the price landed, my cash would barely move, and Out of Sample could only catch me through other teams' trades.

**The result.** The true price was **£159.54**, below their bid. My 10 shares lost **£33.60**, leaving cash at **£523,188.51**.

<p><img src="screenshots/round09_after_settlement.png" alt="Calculator after round 9: cash 523,188.51, back-off off; stock 9 BUY 10 at 162.90, true 159.54 against our 162.86, loss 33.60" width="50%"></p>

**Prediction against the truth.** I predicted **£162.86**; the true price was **£159.54**, an error of **2.08%**, within this stock's plausible range of £157 to £163. Stock 9 is the time series that had to be carried 91 days past the end of the data, and the truth came in below the trend.

**How the seat went for Out of Sample.** With the true price below their bid, every team that sold to them made money and they lost it. The tape shows them buying more than 4,800 shares at £162.80 from teams including Global South, Spread Capturers and Latent Alpha. On those trades alone they lost about £15,700. Taking the seat to catch up cost them ground instead, and I kept **1st**.

This round is the whole strategy in miniature. The team chasing me took the market-maker seat with a 10p spread, and the room traded against them. I stayed out of the seat, traded the minimum, and lost £33.60.

### Round 10: stock 10

<p>
  <img src="screenshots/round10_calculator.png" alt="Calculator page for round 10: market maker quote 564.95 / 564.96, order BUY 442 at 564.96, matched" width="49%">
  <img src="screenshots/round10_execution_tape.png" alt="Execution tape for round 10: settled at a true price of 567.56; Risk Without Return bought 442 from The Automan Empire at 564.96" width="40%">
</p>

**My quote.** I submitted **£287 / £1,147**, a spread of £860, far too wide to win the seat.

**Their quote.** The Automan Empire made the market at **£564.95 / £564.96**, a 1p spread. My price was **£573.40**. Stock 10 is the big messy dataset, 120,000 rows with a hidden wave and several switching terms. Their price was well above the room's likely numbers of £540 to £558, so they had found most of the structure, but not all of it.

**The trade.** Going into the last round I was far enough ahead that the win was already secure. I traded by the same rule as every other round anyway. My price was above their ask by £8.44, about 1.9 sizing errors. Anything over one sizing error means full size, so I bought **442 shares at £564.96**, worth £249,712, the most the £250,000 limit allowed. The worst plausible case was a loss of about £256, against +£3,700 if my price was right.

**The result.** The true price was **£567.56**, between their quote and my prediction. The buy made **+£1,149.20**, taking my final cash to **£524,337.71**.

<p><img src="screenshots/round10_after_settlement.png" alt="Calculator after round 10: final cash 524,337.71, back-off never triggered; all ten rounds listed" width="50%"></p>

**Prediction against the truth.** I predicted **£573.40**; the true price was **£567.56**, an error of **1.03%**.

## Result

**1st place out of 55 teams.** I started with £100,000 and finished with **£524,337.71**, a profit of **£424,338**, a return of 424%.

<p>
  <img src="screenshots/final_podium.png" alt="Final podium: 1st Risk Without Return +424,338; 2nd Out of Sample +400,543; 3rd Situational Unawareness +389,340" width="90%">
</p>

| Place | Team | Final portfolio | Profit | My lead (portfolio) | My lead (profit) |
|---|---|---|---|---|---|
| 1st | **Risk Without Return** (me) | £524,338 | +£424,338 | | |
| 2nd | Out of Sample | £500,543 | +£400,543 | £23,795, 4.75% more | 5.94% more |
| 3rd | Situational Unawareness | £489,340 | +£389,340 | £34,998, 7.15% more | 8.99% more |

<p><img src="screenshots/final_leaderboard.png" alt="Final leaderboard of 55 teams ranked by portfolio value, with Risk Without Return 1st on 524,338" width="70%"></p>

### Portfolio value through the game

<p><img src="screenshots/final_portfolio_chart.png" alt="Portfolio value of the leading teams over the ten rounds; Risk Without Return is the blue line" width="45%"></p>

I'm the **blue** line. Each step up is a round where a market maker got the price wrong and I traded at full size. The flat stretches are the rounds where they got it right and I traded 10 shares. The orange line is Out of Sample. Its two dips are the two times they gave ground: round 7, when a large buy on a fairly priced stock went the wrong way, and round 9, when they took the market-maker seat and the room traded against them.

### Where the money came from

- **Six full-size trades** against a clearly wrong market maker (rounds 1, 2, 5, 6, 8 and 10) made **+£424,418**. Round 8 alone made £180,498.
- **Four minimum trades** when the market maker was about right (rounds 3, 4, 7 and 9) cost **£80 in total**.
- **I was never the market maker.** Every round I submitted a quote far too wide to win the seat.
- **The models held up.** My average prediction error across the ten stocks was 2.1%. The back-off rule never triggered, and no trade ever lost more than £37.

In the end the winning margin came down to discipline as much as models. On the chart, Out of Sample's line tracks mine closely for most of the game. The gap opened in the two rounds where they took a big risk on a market that was already priced about right, while I traded the minimum and waited.
