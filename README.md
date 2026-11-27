# QMML Market Making Hackathon: 1st of 55

**£100,000 → £524,338 (+424%), £23,795 ahead of 2nd.**
I was never the market maker: all in on 6 rounds, the minimum trade on the other 4.

<p><img src="screenshots/final_podium.png" alt="Final podium: 1st Risk Without Return +424,338; 2nd Out of Sample +400,543; 3rd Situational Unawareness +389,340" width="90%"></p>

## What worked

1. **Model each stock properly.** Every dataset hid a trap. My predictions averaged a **2.1% error** across all ten.
2. **Never take the market-maker seat.** The market maker carries every team's risk for a few pence of spread. I submitted a quote too wide to ever win it, every round.
3. **All or nothing.** When the market maker was clearly wrong, I put in everything the rules allowed: **+£424,418** over six rounds. When they were about right, I traded 10 shares: **−£80** over four rounds.

## Round by round

My team was **Risk Without Return**. The edge is how far my price was beyond the price I traded at, in sizing errors (σ). One σ or more means full size.

| Round | Their quote | My price | Edge | Decision | My trade | True price | Error | Profit | Cash after | Place |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | £718.25 / £718.26 | £134.71 | 195 σ | **All in** | Sell 139 at £718.25 | £135.98 | 0.93% | +£80,935.53 | £180,935.53 | joint 2nd |
| 2 | £86.00 / £86.10 | £101.85 | 1.8 σ | **All in** | Buy 2,101 at £86.10 | £111.48 | 8.64% | +£53,323.38 | £234,258.91 | 2nd |
| 3 | £291.00 / £293.00 | £291.95 | none | Minimum | Sell 10 at £291.00 | £292.22 | 0.09% | −£12.20 | £234,246.71 | 2nd |
| 4 | £68.90 / £69.20 | £69.02 | none | Minimum | Sell 10 at £68.90 | £68.66 | 0.52% | +£2.40 | £234,249.11 | 2nd |
| 5 | £120.50 / £121.50 | £137.78 | 3.3 σ | **All in** | Buy 1,927 at £121.50 | £138.48 | 0.51% | +£32,720.46 | £266,969.57 | 2nd |
| 6 | £699.00 / £700.00 | £905.70 | 34 σ | **All in** | Buy 357 at £700.00 | £912.30 | 0.72% | +£75,791.10 | £342,760.67 | 2nd |
| 7 | £59.00 / £61.00 | £58.70 | 0.1 σ | Minimum | Buy 10 at £61.00 | £57.32 | 2.41% | −£36.80 | £342,723.87 | **1st** |
| 8 | £88.99 / £89.00 | £146.70 | 5.2 σ | **All in** | Buy 2,808 at £89.00 | £153.28 | 4.29% | +£180,498.24 | £523,222.11 | **1st** |
| 9 | £162.80 / £162.90 | £162.86 | none | Minimum | Buy 10 at £162.90 | £159.54 | 2.08% | −£33.60 | £523,188.51 | **1st** |
| 10 | £564.95 / £564.96 | £573.40 | 1.9 σ | **All in** | Buy 442 at £564.96 | £567.56 | 1.03% | +£1,149.20 | £524,337.71 | **1st** |

**Error** is how far my price was from the true price, as a percentage of the true price. Each round, the quote I submitted was a bid at half my price and an ask at double it (£67 / £269 on stock 1), so it could never be the tightest in the room.

<p><img src="screenshots/final_portfolio_chart.png" alt="Portfolio value of the leading teams over the ten rounds; Risk Without Return is the blue line" width="40%"></p>

I'm the **blue** line. The steps up are the all-in rounds and the flat stretches are the minimum ones. The orange line is Out of Sample, who finished 2nd. Its two dips are rounds 7 and 9.

### Round 1: stock 1

- **Quote and gap:** £718.25 / £718.26, a 1p spread, more than five times my £134.71.
- **Decision:** all in. Sell 139 at £718.25, all the cash I had.
- **Outcome:** true price £135.98 (0.93% off), **+£80,935.53**.
- **Insight:** a short has no ceiling on its loss, but here the market maker's own price was the worst case. Even if their mid had been right, the trade lost about £1.

<details><summary>Screenshots</summary>

<img src="screenshots/round01_calculator.png" alt="Calculator: quote 718.25 / 718.26, SELL 139 at 718.25, matched" width="60%">
<img src="screenshots/round01_execution_tape.png" alt="Execution tape: true price 135.98; Risk Without Return sold 139 at 718.25" width="45%">
<img src="screenshots/round01_after_settlement.png" alt="Calculator after settlement: cash 180,935.53" width="45%">
</details>

### Round 2: stock 2

- **Quote and gap:** Tick Tock Traders at £86.00 / £86.10, against my £101.85. Even the bottom of my plausible range, £95, was above their ask.
- **Decision:** all in. Buy 2,101 at £86.10, worth £180,896.
- **Outcome:** true price £111.48 (8.64% off), **+£53,323.38**.
- **Insight:** the truth landed above the top of my plausible range, my largest miss. It went my way. Other buyers in the screenshot traded 10 to 800 shares, so sizing by the edge is what made this a big round.

<details><summary>Screenshots</summary>

<img src="screenshots/round02_calculator.png" alt="Calculator: quote 86.00 / 86.10, BUY 2,101 at 86.10, matched" width="60%">
<img src="screenshots/round02_execution_tape.png" alt="Execution tape: true price 111.48; Risk Without Return bought 2,101 from Tick Tock Traders at 86.10" width="45%">
<img src="screenshots/round02_after_settlement.png" alt="Calculator after settlement: cash 234,258.91" width="45%">
</details>

### Rounds 3 and 4: stocks 3 and 4

- **Quote and gap:** £291.00 / £293.00 and £68.90 / £69.20. My price sat inside both quotes, so there was no edge.
- **Decision:** minimum. I sold 10 shares in each, on the side my price leaned, which also avoided the site's random 10-share trade.
- **Outcome:** true prices £292.22 (0.09% off) and £68.66 (0.52% off), **−£12.20** and **+£2.40**.
- **Insight:** when the market maker is right there is nothing to win, so lose as little as possible and wait. Stocks 1, 3 and 4 were my back-off checks, and all landed within their error, so sizes stayed full.

<details><summary>Screenshots</summary>

<img src="screenshots/round03_calculator.png" alt="Calculator: quote 291 / 293, SELL 10 at 291.00, no edge" width="60%">
<img src="screenshots/round03_execution_tape.png" alt="Execution tape: true price 292.22; Risk Without Return sold 10 at 291.00" width="45%">
<img src="screenshots/round03_after_settlement.png" alt="Calculator after round 3: cash 234,246.71" width="45%">
<img src="screenshots/round04_calculator.png" alt="Calculator: quote 68.90 / 69.20, SELL 10 at 68.90, no edge" width="60%">
<img src="screenshots/round04_execution_tape.png" alt="Execution tape: true price 68.66; Risk Without Return sold 10 at 68.90" width="45%">
<img src="screenshots/round04_after_settlement.png" alt="Calculator after round 4: cash 234,249.11" width="45%">
</details>

### Round 5: stock 5

- **Quote and gap:** Optimal minds 2 at £120.50 / £121.50, against my £137.78. That was a smaller gap than rounds 1 and 2, but still 3.3 σ.
- **Decision:** all in. Buy 1,927 at £121.50, worth £234,131.
- **Outcome:** true price £138.48 (0.51% off), **+£32,720.46**.
- **Insight:** the calculator's worst plausible case was still a profit, +£2,505. Treating the blank in the test row as "high", rather than filling it with an average, was worth about £5 a share.

<details><summary>Screenshots</summary>

<img src="screenshots/round05_calculator.png" alt="Calculator: quote 120.50 / 121.50, BUY 1,927 at 121.50, matched" width="60%">
<img src="screenshots/round05_execution_tape.png" alt="Execution tape: true price 138.48; Risk Without Return bought 1,927 from Optimal minds 2 at 121.50" width="45%">
<img src="screenshots/round05_after_settlement.png" alt="Calculator after settlement: cash 266,969.57" width="45%">
</details>

### Round 6: stock 6

- **Quote and gap:** Vibes at £699.00 / £700.00, against my £905.70, a £206 gap.
- **Decision:** all in. Buy 357 at £700.00, worth £249,900. For the first time the £250,000 limit per trade capped the size, not my cash.
- **Outcome:** true price £912.30 (0.72% off), **+£75,791.10**.
- **Insight:** the test row sat in a gap in the training data, at the top of a curve no training row reached. The calculator warned that their price was inside my plausible range, but the worst plausible case lost under 3% of my cash, so the trade stayed full size.

<details><summary>Screenshots</summary>

<img src="screenshots/round06_calculator.png" alt="Calculator: quote 699.00 / 700.00, BUY 357 at 700.00, matched" width="60%">
<img src="screenshots/round06_execution_tape.png" alt="Execution tape: true price 912.30; Risk Without Return bought 357 from Vibes at 700.00" width="45%">
<img src="screenshots/round06_after_settlement.png" alt="Calculator after settlement: cash 342,760.67" width="45%">
</details>

### Round 7: stock 7, and taking the lead

- **Quote and gap:** Latent Alpha at £59.00 / £61.00. My £58.70 was 30p below their bid, about 0.1 σ.
- **Decision:** minimum. The plain rule would have sold a little, but stock 7's rule is never to go short for a small edge. In its training data 2% of prices were 100 times too large, and a short would lose about £5,800 a share if the revealed price were one of those. So I bought 10 at £61.00.
- **Outcome:** true price £57.32 (2.41% off), **−£36.80**.

**The lead change.** Out of Sample, in 1st going into this round, bought **1,290 shares at £61.00** and lost about **£4,750** on that trade. That was enough to put me in 1st, and I stayed there to the end. We were on the same side; the difference was size. With a £2 spread and a quote a pound from my price, there was no edge to justify a big position.

<details><summary>Screenshots</summary>

<img src="screenshots/round07_calculator.png" alt="Calculator: quote 59.00 / 61.00, BUY 10 at 61.00 under the stock 7 rule" width="60%">
<img src="screenshots/round07_execution_tape.png" alt="Execution tape: true price 57.32; Risk Without Return bought 10 from Latent Alpha at 61.00" width="45%">
<img src="screenshots/round07_execution_tape_out_of_sample.png" alt="Execution tape: Out of Sample bought 1,290 from Latent Alpha at 61.00" width="45%">
<img src="screenshots/round07_after_settlement.png" alt="Calculator after settlement: cash 342,723.87" width="45%">
</details>

### Round 8: stock 8

- **Quote and gap:** Machine Team at £88.99 / £89.00, against my £146.70, 5.2 σ even with stock 8's sizing error set wide at 11.
- **Decision:** all in. Buy 2,808 at £89.00, worth £249,912, at the £250,000 limit.
- **Outcome:** true price £153.28 (4.29% off), **+£180,498.24**, my biggest round.
- **Insight:** this was the safest big trade of the day. The bottom of my plausible range, £121, was £32 above their ask, so the worst plausible case was still +£61,271. Two of the columns that drive this stock's price live in a separate file.

<details><summary>Screenshots</summary>

<img src="screenshots/round08_calculator.png" alt="Calculator: quote 88.99 / 89.00, BUY 2,808 at 89.00, matched" width="60%">
<img src="screenshots/round08_execution_tape.png" alt="Execution tape: true price 153.28; Risk Without Return bought 2,808 from Machine Team at 89.00" width="45%">
<img src="screenshots/round08_after_settlement.png" alt="Calculator after settlement: cash 523,222.11" width="45%">
</details>

### Round 9: stock 9, and 2nd place takes the seat

- **Quote and gap:** Out of Sample, now 2nd and about £5,000 behind me, made the market at £162.80 / £162.90, a 10p spread. My £162.86 was inside it.
- **Decision:** minimum. Buy 10 at £162.90. I was 1st, so there was nothing to gain from risk.
- **Outcome:** true price £159.54 (2.08% off), **−£33.60**.

**Why the seat didn't work for them.** A market maker who gets the price exactly right earns only about half the spread, here 5p a share. Closing a £5,000 gap that way needs tens of thousands of shares traded against you. In the event the price fell below their bid, so every team that sold to them made money. On the trades visible in the screenshot, more than 4,800 shares bought at £162.80, they lost about £15,700. I stayed out of the seat and lost £33.60.

<details><summary>Screenshots</summary>

<img src="screenshots/round09_calculator.png" alt="Calculator: quote 162.80 / 162.90, BUY 10 at 162.90, no edge" width="60%">
<img src="screenshots/round09_execution_tape.png" alt="Execution tape: true price 159.54; Out of Sample is the market maker" width="45%">
<img src="screenshots/round09_after_settlement.png" alt="Calculator after settlement: cash 523,188.51" width="45%">
</details>

### Round 10: stock 10

- **Quote and gap:** The Automan Empire at £564.95 / £564.96, against my £573.40, 1.9 σ.
- **Decision:** all in by the rule. Buy 442 at £564.96, worth £249,712, at the £250,000 limit.
- **Outcome:** true price £567.56 (1.03% off), **+£1,149.20**, for a final cash of **£524,337.71**.

<details><summary>Screenshots</summary>

<img src="screenshots/round10_calculator.png" alt="Calculator: quote 564.95 / 564.96, BUY 442 at 564.96, matched" width="60%">
<img src="screenshots/round10_execution_tape.png" alt="Execution tape: true price 567.56; Risk Without Return bought 442 from The Automan Empire at 564.96" width="45%">
<img src="screenshots/round10_after_settlement.png" alt="Calculator after the final round: cash 524,337.71" width="45%">
</details>

## Final standings

| Place | Team | Portfolio | Profit | My lead (portfolio) | My lead (profit) |
|---|---|---|---|---|---|
| 1st | **Risk Without Return** | £524,338 | +£424,338 | | |
| 2nd | Out of Sample | £500,543 | +£400,543 | £23,795 (4.75%) | 5.94% |
| 3rd | Situational Unawareness | £489,340 | +£389,340 | £34,998 (7.15%) | 8.99% |

<details><summary>Full leaderboard</summary>

<img src="screenshots/final_leaderboard.png" alt="Final leaderboard of 55 teams ranked by portfolio value" width="70%">
</details>

## What I'd change

- **My plausible ranges were too narrow on the upside.** On stocks 2, 5 and 6 the true price landed at or just above the top of the range. The direction was right every time, but the ranges understated the uncertainty, most of all on stock 2 (8.6% off).
- **The stock 7 no-short rule cost about £570** compared with trading the plain rule. That's cheap insurance against a 100-times price, but it was a real cost.
- **Round 10 didn't need full size.** With the win secure, it put £249,712 at risk for £1,149. A minimum trade would have locked in the result.

## The strategy

**The game.** Ten rounds, one stock each, with £100,000 to start. Teams may submit a sealed bid and ask; the tightest spread becomes the market maker. Everyone else makes one trade against them (at least 10 shares, at most their cash or £250,000), and it settles at the stock's true price: the hidden price of that dataset's test row. So the game is ten prediction problems plus a sizing decision.

**Never the market maker.** The seat earns half the spread on each share but loses every team's stake times its own error, with no cap. In a room of 55 teams the winning spread is narrower than the noise in the price, so the seat pays pennies for pounds of risk.

**Sizing.** If my price is above their ask I buy; below their bid, I sell; inside their quote, I trade 10 shares on the side it leans. The size is:

```
shares = (cash, capped at £250,000) / price  ×  min(1, edge / sizing error)
```

In practice this lands at one of the two extremes: everything, or 10 shares.

**Safety rules.**
- **Loss limit:** no trade may lose more than 15% of cash if the truth lands at the far end of the plausible range.
- **Back-off:** if two of stocks 1, 3 and 4 miss by more than 2 σ, every later trade is halved. It never triggered.
- **Stock 7:** no shorts except on a very large edge.
- **Read-back:** every order is typed back into the calculator and must say Match before it's submitted.

## The ten stocks

| Stock | Trap | My price | Sizing error |
|---|---|---|---|
| 1 | None: a plain linear formula | £134.71 | 3.0 |
| 2 | 140 rows, 100 correlated features, test row far outside the data | £101.85 | 8.6 |
| 3 | Curved formula, decoy feature far outside its range | £291.95 | 3.0 |
| 4 | A leaked column blank in the test row; noise that depends on x5 | £69.02 | 0.6 |
| 5 | Per-sector slopes, a rare sector, a blank that means "high" | £137.78 | 5.0 |
| 6 | Test row in a gap in the data, at the top of a curve | £905.70 | 6.0 |
| 7 | 2% of prices 100 times too large; fat-tailed noise | £58.70 | 4.0 |
| 8 | Two key columns in a separate file; a product far outside the data | £146.70 | 11 |
| 9 | Trend, a jump, weekly effects and a growing coefficient, 91 days ahead | £162.86 | 4.0 |
| 10 | 120,000 rows; a hidden wave, a staircase, switching terms | £573.40 | 4.5 |

The opening comment of each `solutions/stock_XX.py` explains its dataset in full.

## The code

```
datasets/              the organisers' data (train/test per stock, plus "Copy of export.csv" for stock 8)
solutions/
  stock_01.py … 10.py  one model per stock, each explaining its trap
  run_all.py           runs all ten and writes predictions.csv
  live.py              the trading calculator and every rule (terminal)
  ui.py, ui.html       the same calculator as a local web page, used on the day
  preflight.py         six PASS/FAIL checks to run before round 1
  stress_test.py       every model on synthetic data with a known answer
  simulate_room.py     Monte Carlo of a 70-team room, used to choose the sizing rule
screenshots/           everything shown above
```

```bash
python3 -m pip install -r requirements.txt
python3 solutions/preflight.py     # ALL CLEAR means data, models and calculator are as tested
python3 solutions/ui.py            # the calculator in the browser (--practice for a rehearsal)
```

<details><summary>Methods, and how the predictions were checked</summary>

**Methods:** ordinary and weighted least squares with a noise model; forward selection with BIC model averaging; category × feature interactions and a missing-not-at-random indicator; a robust Student-t fit after repairing unit errors; a table join on uid; a changepoint, weekly effects and a time-varying coefficient; a periodogram scan that found a hidden sine wave; and 2-D partial dependence to recover a formula term by term.

**Checks:**
- **Stress test:** every script was run hundreds of times on synthetic data with a known answer. All came out unbiased, with 68% and 95% bands holding at about 68% and 95%.
- **Independent rebuild:** a separate attempt from the raw data alone landed within £1 of all ten prices.
- **Room simulation:** 20,000 simulated games chose full size over a half-cash cap.
</details>
