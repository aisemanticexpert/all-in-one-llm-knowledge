# What each number means

| Number | Definition used by the script | Read it as |
|---|---|---|
| Annual volatility | sqrt(w' C w), C = sample covariance of daily returns x 252 | typical size of a one-year swing |
| 1-day VaR 95% | minus the 5th percentile of the portfolio's daily returns | on 19 days out of 20 the loss was smaller than this |
| 1-day CVaR 95% | average loss on the worst 5% of days | how bad the bad days were |
| Max drawdown | largest fall from a running peak of the cumulative value | worst peak-to-trough loss in the sample |
| Risk share | w_i (C w)_i / (w' C w), sums to 100% | how much of the variance each holding supplies |

## Why two numbers can disagree

- Volatility treats gains and losses alike. VaR and CVaR look only at the loss tail.
- Max drawdown depends on the order of returns; volatility does not.
- A holding can have a small weight and a large risk share when it is volatile
  and moves with the rest of the portfolio. A bond fund usually shows the opposite.

## Limits

`limits` in the input is optional. A limit that is absent is not tested and no
flag is printed for it. The flags the script can raise:

- a holding above `max_position`
- a sector above `max_sector`
- annual volatility above `max_vol`
- one holding supplying more than twice its weight in risk (and over 25% of it)

## What the report cannot tell you

The sample is the offline market's 756 sessions. A different window gives
different numbers. None of them is a forecast.
