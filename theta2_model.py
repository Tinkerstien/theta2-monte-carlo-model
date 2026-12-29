"""
Theta-2 Style Monte Carlo Price Path Model
==========================================

This is an educational recreation of the kind of short-term probabilistic
model shown in the "Theta 2" video.

What the original appears to do (from the UI formulas):
- Estimate recent realized volatility (σ̂) from past returns
- Simulate many future return paths using a stochastic model
- Count how many paths end higher / lower than the starting price
- Visualize the "fan" of possible future prices

This version:
- Uses Geometric Brownian Motion (GBM) with zero drift for simplicity
  (you can add a small drift if you want)
- Estimates volatility from the last N periods of log returns
- Runs Monte Carlo simulations
- Reports P(up) and P(down) after a chosen horizon
- Plots the fan of paths + histogram of ending prices

Works for Bitcoin or any stock/ETF (e.g. from Fidelity).
Note: This is NOT financial advice. Short-term direction probabilities
based only on recent volatility are close to 50/50 for efficient markets
and should not be used as a trading signal by themselves.
"""

import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta

def get_recent_data(ticker: str, period: str = "5d", interval: str = "1m"):
    """Fetch recent price data. For BTC use 'BTC-USD', for stocks use 'SPY', 'AAPL', etc."""
    data = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker or try a longer period.")
    return data['Close'].dropna()

def estimate_volatility(prices: pd.Series, lookback: int = 60):
    """
    Estimate realized volatility from the most recent `lookback` log returns.
    Matches the spirit of the σ̂_60 in the video.
    Returns the per-period standard deviation of log returns.
    """
    # Ensure we have a clean Series
    prices = prices.squeeze()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    recent = log_returns.iloc[-lookback:] if len(log_returns) >= lookback else log_returns
    per_period_vol = float(recent.std())
    return per_period_vol, recent

def simulate_paths(S0: float, vol_per_period: float, n_steps: int, n_paths: int = 2000, drift: float = 0.0, seed: int = 42):
    """
    Simulate future price paths using Geometric Brownian Motion.
    dS = μ S dt + σ S dW
    Discretized with log returns ~ Normal(drift - 0.5*vol^2, vol)
    """
    np.random.seed(seed)
    # Mean of log return per step
    mu = drift - 0.5 * vol_per_period**2
    # Generate all random shocks at once
    shocks = np.random.normal(mu, vol_per_period, size=(n_paths, n_steps))
    # Cumulative log returns
    cum_log = np.cumsum(shocks, axis=1)
    # Prices
    paths = S0 * np.exp(cum_log)
    # Include starting price
    paths = np.hstack([np.full((n_paths, 1), S0), paths])
    return paths

def analyze_paths(paths: np.ndarray):
    """Compute probability of ending higher or lower, and some stats."""
    final_prices = paths[:, -1]
    S0 = paths[0, 0]
    n_up = np.sum(final_prices > S0)
    n_down = np.sum(final_prices < S0)
    n_flat = len(final_prices) - n_up - n_down
    p_up = n_up / len(final_prices)
    p_down = n_down / len(final_prices)
    return {
        "p_up": p_up,
        "p_down": p_down,
        "n_up": n_up,
        "n_down": n_down,
        "mean_final": final_prices.mean(),
        "median_final": np.median(final_prices),
        "std_final": final_prices.std(),
        "final_prices": final_prices
    }

def plot_fan(paths: np.ndarray, ticker: str, horizon_steps: int, interval: str, save_path: str = "fan_plot.png"):
    """Plot a sample of the simulated paths (the 'fan')."""
    plt.figure(figsize=(12, 6))
    # Plot a subset for clarity (max 200 paths)
    n_plot = min(200, paths.shape[0])
    for i in range(n_plot):
        plt.plot(paths[i], color='steelblue', alpha=0.15, linewidth=0.8)
    # Highlight mean path
    mean_path = paths.mean(axis=0)
    plt.plot(mean_path, color='orange', linewidth=2.5, label='Mean path')
    plt.axhline(paths[0, 0], color='white', linestyle='--', alpha=0.7, label='Starting price')
    plt.title(f"{ticker} — Monte Carlo Fan of Possible Paths\n({paths.shape[0]:,} simulations, {horizon_steps} steps of {interval})", 
              color='white', fontsize=14)
    plt.xlabel(f"Steps ahead ({interval})", color='white')
    plt.ylabel("Price", color='white')
    plt.legend(facecolor='black', edgecolor='gray', labelcolor='white')
    plt.gca().set_facecolor('black')
    plt.gcf().set_facecolor('black')
    plt.tick_params(colors='white')
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor='black')
    plt.close()
    print(f"Saved fan plot to {save_path}")

def plot_distribution(final_prices: np.ndarray, S0: float, ticker: str, save_path: str = "distribution.png"):
    """Histogram of ending prices."""
    plt.figure(figsize=(10, 5))
    plt.hist(final_prices, bins=60, color='steelblue', alpha=0.8, edgecolor='none')
    plt.axvline(S0, color='orange', linestyle='--', linewidth=2, label=f'Start: {S0:,.2f}')
    plt.axvline(final_prices.mean(), color='lime', linestyle='-', linewidth=2, label=f'Mean: {final_prices.mean():,.2f}')
    plt.title(f"{ticker} — Distribution of Ending Prices", color='white')
    plt.xlabel("Ending Price", color='white')
    plt.ylabel("Frequency", color='white')
    plt.legend(facecolor='black', edgecolor='gray', labelcolor='white')
    plt.gca().set_facecolor('black')
    plt.gcf().set_facecolor('black')
    plt.tick_params(colors='white')
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor='black')
    plt.close()
    print(f"Saved distribution plot to {save_path}")

def run_model(ticker: str = "BTC-USD", 
              lookback: int = 60, 
              horizon_steps: int = 120, 
              n_paths: int = 2000,
              interval: str = "1m",
              period: str = "1d"):
    """
    Full pipeline.
    For stocks during market hours, 1m data works. Outside hours use '5m' or '1h' and longer period.
    """
    print(f"\n=== Running model for {ticker} ===")
    prices = get_recent_data(ticker, period=period, interval=interval)
    prices = prices.squeeze()  # in case of MultiIndex
    S0 = float(prices.iloc[-1])
    print(f"Current price (S0): {S0:,.2f}")
    
    vol, recent_rets = estimate_volatility(prices, lookback=lookback)
    print(f"Estimated per-period volatility (last {lookback} returns): {vol:.6f}")
    print(f"  (approx. {vol*100:.3f}% per {interval})")
    
    paths = simulate_paths(S0, vol, n_steps=horizon_steps, n_paths=n_paths)
    stats = analyze_paths(paths)
    
    print(f"\nAfter {horizon_steps} steps:")
    print(f"  P(up)   = {stats['p_up']:.3f}  ({stats['n_up']:,} / {n_paths:,})")
    print(f"  P(down) = {stats['p_down']:.3f}  ({stats['n_down']:,} / {n_paths:,})")
    print(f"  Mean ending price: {stats['mean_final']:,.2f}")
    print(f"  Median ending price: {stats['median_final']:,.2f}")
    
    plot_fan(paths, ticker, horizon_steps, interval, f"{ticker.replace('-', '_')}_fan.png")
    plot_distribution(stats['final_prices'], S0, ticker, f"{ticker.replace('-', '_')}_dist.png")
    
    return stats, S0, vol

if __name__ == "__main__":
    # Example 1: Bitcoin (like the video)
    # Note: 1-minute data is limited to last few days on yfinance free tier
    try:
        run_model("BTC-USD", lookback=60, horizon_steps=120, n_paths=2000, interval="1m", period="1d")
    except Exception as e:
        print(f"BTC 1m failed ({e}), falling back to 5m...")
        run_model("BTC-USD", lookback=60, horizon_steps=24, n_paths=2000, interval="5m", period="5d")
    
    # Example 2: A Fidelity-friendly stock / ETF (SPY)
    print("\n" + "="*60)
    try:
        run_model("SPY", lookback=60, horizon_steps=120, n_paths=2000, interval="1m", period="1d")
    except Exception as e:
        print(f"SPY 1m failed ({e}), falling back to daily...")
        run_model("SPY", lookback=20, horizon_steps=5, n_paths=2000, interval="1d", period="3mo")
