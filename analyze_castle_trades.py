"""
Analyze CASTLE-specific trading performance by extracting trade-level data
"""

import pandas as pd
import numpy as np
from ou_drift_params import OU_DRIFT_PARAMS
from ou_stock_params import STOCK_PARAMS

# Load market data
df = pd.read_csv('Round Data/Round1/Round_1.csv')

# Filter CASTLE data
castle_data = df[df['product'] == 'CASTLE_STOCKS'].copy()
castle_data = castle_data.sort_values('timestamp')

# Get parameters
params = OU_DRIFT_PARAMS['CASTLE_STOCKS']
thresholds = STOCK_PARAMS['CASTLE_STOCKS']

# Calculate z-scores
timestamps = castle_data['timestamp'].values
# Calculate mid price
mid_prices = (castle_data['bid_price_1'] + castle_data['ask_price_1']) / 2
prices = mid_prices.values
drift_mean = params['trend_intercept'] + params['mu'] * timestamps
residuals = prices - drift_mean
z_scores = residuals / params['sigma']

# Identify entry signals at different thresholds
test_thresholds = [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5]

print("=" * 80)
print("CASTLE TRADING SIGNAL ANALYSIS")
print("=" * 80)
print()

for entry_z in test_thresholds:
    # Count signals
    long_signals = np.sum(z_scores < -entry_z)
    short_signals = np.sum(z_scores > entry_z)
    total_signals = long_signals + short_signals
    
    # Estimate opportunity frequency
    freq_pct = (total_signals / len(z_scores)) * 100
    
    # Calculate average z-score magnitude at signals
    long_z_values = z_scores[z_scores < -entry_z]
    short_z_values = z_scores[z_scores > entry_z]
    
    avg_long_z = np.mean(np.abs(long_z_values)) if len(long_z_values) > 0 else 0
    avg_short_z = np.mean(np.abs(short_z_values)) if len(short_z_values) > 0 else 0
    
    print(f"Threshold: {entry_z:.1f}σ")
    print(f"  Long signals:  {long_signals:>4}  (avg z: {avg_long_z:.2f}σ)")
    print(f"  Short signals: {short_signals:>4}  (avg z: {avg_short_z:.2f}σ)")
    print(f"  Total signals: {total_signals:>4}  ({freq_pct:.1f}% of ticks)")
    print()

# Summary statistics
print("=" * 80)
print("CASTLE CHARACTERISTICS")
print("=" * 80)
print(f"Total ticks:        {len(z_scores)}")
print(f"Mean reversion:     κ={params['kappa']:.4f}, half-life={params['half_life']:.1f}")
print(f"Drift:              μ={params['mu']:.4f}")
print(f"Volatility:         σ={params['sigma']:.4f}")
print()
print(f"Z-score stats:")
print(f"  Mean:             {np.mean(z_scores):.3f}")
print(f"  Std:              {np.std(z_scores):.3f}")
print(f"  Min:              {np.min(z_scores):.3f}")
print(f"  Max:              {np.max(z_scores):.3f}")
print(f"  |Z| > 1.5σ:       {np.sum(np.abs(z_scores) > 1.5)} times ({np.sum(np.abs(z_scores) > 1.5)/len(z_scores)*100:.1f}%)")
print(f"  |Z| > 2.0σ:       {np.sum(np.abs(z_scores) > 2.0)} times ({np.sum(np.abs(z_scores) > 2.0)/len(z_scores)*100:.1f}%)")
print(f"  |Z| > 2.5σ:       {np.sum(np.abs(z_scores) > 2.5)} times ({np.sum(np.abs(z_scores) > 2.5)/len(z_scores)*100:.1f}%)")
print()

# Average spread
spreads = castle_data['ask_price_1'] - castle_data['bid_price_1']
print(f"Spread stats:")
print(f"  Mean spread:      {spreads.mean():.4f}")
print(f"  Median spread:    {spreads.median():.4f}")
print(f"  Round-trip cost:  {spreads.mean() * 2:.4f}")
print(f"  Breakeven z:      {(spreads.mean() * 2) / params['sigma']:.2f}σ")
