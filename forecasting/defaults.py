"""The agreed forecast settings, in one place.

They were chosen in the method comparison (forecasting/compare_methods.py):
- Method: modified hyperbolic decline, the same for oil and gas.
- b: from 0.5 to 2.
- Terminal decline: 7% a year. This is an agreed assumption. It mostly acts
  after the test window, so the backtest can't show whether it is right.
"""

from __future__ import annotations

from forecasting.arps_fits import monthly_nominal_decline

B_MIN = 0.5   # lower limit on b
B_MAX = 2.0   # upper limit on b
ANNUAL_TERMINAL_DECLINE = 0.07   # slowest decline allowed, as an annual percentage (0.07 = 7%)

B_BOUNDS = (B_MIN, B_MAX)
TERMINAL_DECLINE = monthly_nominal_decline(ANNUAL_TERMINAL_DECLINE)   # nominal, monthly
