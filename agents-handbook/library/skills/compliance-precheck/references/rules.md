# Pre-check rules

| Rule | Policy field | BLOCK when | SKIP when |
|---|---|---|---|
| R1 fully allocated | none | weights do not sum to 1 within 0.005 | never |
| R2 position limit | max_position_pct | any holding except CASH is above the limit | field absent |
| R3 sector limit | max_sector_pct | any sector's total is above the limit | field absent |
| R4 restricted list | restricted | a held ticker, or its sector, is on the list | never (an empty list passes) |
| R5 cash reserve | liquidity_need_pct | CASH weight is below the need | field absent |
| R6 turnover | max_turnover_pct | one-way turnover is above the limit | field absent, or no `current` weights |

## Edge cases

- **Exactly at the limit passes.** 25.0% against a 25% limit is within the limit.
- **CASH** is exempt from R2 and R3. It counts toward R1 and is what R5 measures.
- **Restricted sectors.** An entry in `restricted` that equals a holding's sector
  name blocks every holding in that sector. Matching ignores case.
- **Turnover** is one-way: half the sum of absolute weight changes. Moving 10%
  from BOND to ALFA is 10% turnover, not 20%.
- **Missing sector** on a holding is treated as sector "Unknown", so several
  such holdings add up under R3. Supply sectors to avoid a false BLOCK.

## What this check does not cover

Suitability, best execution, wash-sale rules, concentration across accounts,
and anything that needs judgement. Those stay with a person.
