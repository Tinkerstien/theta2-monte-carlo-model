# Theta-2 Style Monte Carlo Model

Educational recreation of a short-term probabilistic price model inspired by the "Theta 2" interface in the video.

The original video shows a model that:
- Estimates recent volatility from past returns
- Simulates thousands of future price paths
- Reports the probability the price will be higher or lower after a horizon
- Visualizes a dense "fan" of possible paths

This repository contains a clean, understandable Python implementation of that idea using **Geometric Brownian Motion** (the standard random-walk model used in finance).

## Quick Start

```bash
pip install -r requirements.txt
python theta2_model.py
```

It will:
1. Download recent data for Bitcoin (`BTC-USD`) and SPY
2. Estimate recent realized volatility
3. Run 2,000 Monte Carlo paths
4. Print P(up) / P(down)
5. Save two plots per asset:
   - `*_fan.png` — the fan of possible future paths
   - `*_dist.png` — histogram of ending prices

## How to Use With Fidelity (or any brokerage)

The same code works for any stock or ETF that yfinance can download:

```python
from theta2_model import run_model

# Example: Apple
run_model("AAPL", lookback=60, horizon_steps=60, interval="1m", period="1d")

# Example: a Fidelity mutual fund or ETF (use the ticker)
run_model("FXAIX", lookback=20, horizon_steps=5, interval="1d", period="6mo")
```

**Important notes for traditional investments:**
- Markets are closed overnight and on weekends → use daily or 5-minute data instead of 1-minute.
- Volatility is much lower than Bitcoin.
- With pure random-walk (zero drift) the probability is very close to 50/50. Any edge would have to come from a better drift estimate, mean-reversion, or other features — this simple version does not have those.
- This is **not** a trading system. It is a visualization of uncertainty.

## What the Model Actually Does (Plain English)

1. Look at the last 60 price changes (log returns).
2. Measure how big those changes typically are (volatility).
3. Pretend the future will have similar sized random ups and downs.
4. Simulate thousands of possible futures.
5. Count how many of those futures end higher vs lower than today.

The fan plot is exactly what you saw in the video — many possible paths spreading out from the current price.

## Customization

Open `theta2_model.py` and change:
- `ticker`
- `lookback` (how many past periods to measure volatility)
- `horizon_steps` (how far into the future to simulate)
- `n_paths` (more paths = smoother probabilities)
- `drift` (set a small positive or negative expected return per step if you have a view)

## Disclaimer

This is educational code only. Past volatility is not a reliable predictor of future direction. Do not use this as the basis for real investment decisions. Markets can and do behave differently from pure random walks.
