# IPS fields

| Field | Type | Allowed | Meaning |
|---|---|---|---|
| objective | text | growth, income, balanced, preservation | what the money is for |
| horizon_years | number | 1 to 50 | years until most of the money is needed |
| risk_tolerance | text | low, medium, high | the client's own description |
| max_drawdown_pct | number | 1 to 80 | largest peak-to-trough fall the client accepts, in percent |
| liquidity_need_pct | number | 0 to 100 | share that must stay in cash for the next 12 months |
| max_position_pct | number | 1 to 100 | largest share any single holding may have |
| rebalance | text | monthly, quarterly, annual | how often weights are reset |
| restricted | list | tickers or sector names | must not be held; `[]` is a valid answer |

Percent fields take a number such as `25`, not `0.25` and not `"25%"`.

## Conflicts the script reports

| Conflict | Why it is flagged |
|---|---|
| tolerance medium with drawdown under 10, or high with drawdown under 20 | the two answers describe different investors |
| objective growth with horizon under 3 years | growth assets can be down for longer than that |
| objective preservation with tolerance high | one of the two is not what the client means |
| liquidity need plus position limit over 100 | the numbers cannot both hold |

A conflict is a question for the client. It is never resolved by the agent.

## Who uses the result

The compliance-precheck skill reads `max_position_pct`, `liquidity_need_pct` and
`restricted` from this JSON. Field names must stay as they are.
