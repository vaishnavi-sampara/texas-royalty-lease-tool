# Forecasting guide

How to forecast a lease with the agreed settings, and how accurate the forecast is.

## Use it

```python
import pandas as pd

from forecasting.backtest import cut_off_from_flags
from forecasting.lease_forecast import forecast_lease

production = pd.read_parquet("data/sample/production.parquet")
cut_off = cut_off_from_flags(production)   # latest complete month of the whole table

lease = production[production["lease_key"] == "08-49434-O"]
result = forecast_lease(lease, cut_off)

result.status    # "ok", "caution" or "no_forecast"
result.reasons   # sentences to show the user, empty if the status is ok
result.monthly   # lease_key, year_month, oil_bbl, gas_mcf: one row per month for 30 years
result.summary   # one row for oil and one for gas, with production to date, remaining and EUR
```

Take the cut-off from the whole table, not from the one lease. Otherwise a lease that
stopped reporting looks up to date.

With `no_forecast` the volumes are NaN, not zero. The valuation engine refuses them, so
check the status first.

The same from the command line:

    python -m forecasting.lease_forecast 08-49434-O --input data/sample/production.parquet

## Settings

The agreed settings are in `forecasting/defaults.py`. Change them there and nowhere else.

| Setting | Value |
|---|---|
| Method | Modified hyperbolic decline, for oil and gas |
| b | 0.5 to 2 |
| Terminal decline | 7% a year (an agreed assumption; the backtest can't test it) |

## Rules changed in the tuning

| Rule | Before | Now | Why |
|---|---|---|---|
| Start of the forecast | On the fitted curve | At the level of the last 6 months. The gap to the curve halves every 12 months. | The curve was often well above or below what the lease produced lately |
| Last peak used to start the fit window | At least 50% of the maximum | At least 70% | A small restart was treated as a new start, and 5-year forecasts came out too low |
| Slowest decline | Could be level | Never slower than the terminal decline | Level forecasts were too high after 5 years |
| Caution for a short history | Under 24 months | Under 12 months | Leases with 12 to 23 months were about as accurate as leases with no caution |
| Caution for a poor fit | Total error over 30% | Over 35% | Fits just over 30% off were only a little less accurate |
| Caution for not declining | Yes | Removed | The curve now always declines |

## Accuracy before and after

All District 08 leases in the Nov 10, 2026 data. Each number is the median error on total
production over the test window, with the median bias in brackets. Below zero means the
forecast is too low.

| Test window | Stream | Leases | Before | After |
|---|---|---|---|---|
| 1 year (2025-08 to 2026-07) | Oil | 22,680 | 23.6% (+0.2%) | 19.6% (+0.4%) |
| 1 year (2025-08 to 2026-07) | Gas | 21,417 | 31.7% (-6.3%) | 27.4% (-4.2%) |
| 5 years (2020-08 to 2025-07) | Oil | 16,425 | 39.3% (-12.0%) | 37.0% (-9.5%) |
| 5 years (2020-08 to 2025-07) | Gas | 15,204 | 44.6% (-17.5%) | 41.1% (-14.0%) |

The rules were chosen on a sixth of the leases with test windows that end in July 2025 or
earlier. The 1-year result is on months that were not used to choose them. The 5-year
window was used, so that result is less independent.

Forecasts of more than double the actual, before and after:

| Test window | Oil | Gas |
|---|---|---|
| 1 year | 9.1% to 7.3% | 12.1% to 10.8% |
| 5 years | 9.8% to 10.2% | 11.6% to 11.7% |

Share of forecasts more than 50% off:

| Test window | No caution | With a caution |
|---|---|---|
| 1 year | 14% | 40% |
| 5 years | 28% | 56% |

To run it again (needs the full production table, see docs/pipeline_guide.md):

    python -m forecasting.tuning_backtest
    python -m forecasting.tuning_backtest --cut-off 2025-07 --test-months 60

## Limits

- In the tuning sample, about half of the misses of more than 50% (1 year, before the tuning)
  were on leases that stopped producing for 3 months or more, or produced over 50% more than
  the year before. The lease's own history can't show that in advance.
- Only leases that reported every month of the test window are scored.
- Nothing has been tested beyond 5 years, but the forecast runs for 30.
