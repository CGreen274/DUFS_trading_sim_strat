"""
Optimize entry/exit thresholds and cost multiplier for pairs trading strategy.
Runs grid search over parameter combinations and reports best PnL.
"""

import pandas as pd
import numpy as np
from itertools import product

# Load data
df = pd.read_csv('Round Data/Round1/Round_1.csv')
df['mid_price'] = (df['bid_price_1'] + df['ask_price_1']) / 2

# Prepare JOHNS and CUTHS data
pivot = df.pivot(index='timestamp', columns='product', values='mid_price').sort_index()
a = pivot['JOHNS_STOCKS'].dropna()
b = pivot['CUTHS_STOCKS'].dropna()
idx = a.index.intersection(b.index)
a = a.loc[idx]
b = b.loc[idx]

# Get bid/ask data
johns_df = df[df['product'] == 'JOHNS_STOCKS'].sort_values('timestamp')
cuths_df = df[df['product'] == 'CUTHS_STOCKS'].sort_values('timestamp')
execution_df = pd.merge(
    johns_df[['timestamp', 'bid_price_1', 'ask_price_1']],
    cuths_df[['timestamp', 'bid_price_1', 'ask_price_1']],
    on='timestamp',
    suffixes=('_johns', '_cuths')
)

# OLS calibration
X = np.vstack([b.values, np.ones(len(b))]).T
beta, alpha = np.linalg.lstsq(X, a.values, rcond=None)[0]
print(f"Calibrated beta: {beta:.4f}, alpha: {alpha:.2f}")

# Compute residual and z-score
S = a - (beta * b + alpha)
ROLL = 120
mu = S.rolling(ROLL, min_periods=ROLL//2).mean()
sigma = S.rolling(ROLL, min_periods=ROLL//2).std()
z = (S - mu) / sigma

# Merge with execution prices
sig_df = pd.DataFrame({'A': a, 'B': b, 'S': S, 'z': z}).dropna()
sig_with_exec = sig_df.merge(
    execution_df[['timestamp', 'bid_price_1_johns', 'ask_price_1_johns', 
                  'bid_price_1_cuths', 'ask_price_1_cuths']], 
    left_index=True, 
    right_on='timestamp'
).set_index('timestamp')


def backtest(entry_z, exit_z, cost_mult, min_hold=3, cooldown=3, base_qty=2):
    """Run backtest with given parameters."""
    state = 'flat'
    entry_tick = None
    last_exit_tick = -10
    pos_A = 0
    pos_B = 0
    cash = 0.0
    trades = 0
    
    for i, (ts, row) in enumerate(sig_with_exec.iterrows()):
        a_mid = row['A']
        b_mid = row['B']
        zz = row['z']
        a_bid = row['bid_price_1_johns']
        a_ask = row['ask_price_1_johns']
        b_bid = row['bid_price_1_cuths']
        b_ask = row['ask_price_1_cuths']
        
        # Cost gating
        spread_a = a_ask - a_bid
        spread_b = b_ask - b_bid
        qtyB = max(1, int(round(abs(beta) * base_qty)))
        round_trip_cost = (spread_a * base_qty + spread_b * qtyB) / 2.0
        residual_dev = abs(row['S'])
        cost_cleared = residual_dev > cost_mult * round_trip_cost
        
        can_enter = i - last_exit_tick > cooldown
        
        if state == 'flat':
            if can_enter and cost_cleared and zz >= entry_z:
                # Short residual
                qtyA = base_qty
                if beta < 0:
                    pos_A -= qtyA; cash += qtyA * a_bid
                    pos_B -= qtyB; cash += qtyB * b_bid
                else:
                    pos_A -= qtyA; cash += qtyA * a_bid
                    pos_B += qtyB; cash -= qtyB * b_ask
                state = 'short'
                entry_tick = i
                trades += 1
                
            elif can_enter and cost_cleared and zz <= -entry_z:
                # Long residual
                qtyA = base_qty
                if beta < 0:
                    pos_A += qtyA; cash -= qtyA * a_ask
                    pos_B += qtyB; cash -= qtyB * b_ask
                else:
                    pos_A += qtyA; cash -= qtyA * a_ask
                    pos_B -= qtyB; cash += qtyB * b_bid
                state = 'long'
                entry_tick = i
                trades += 1
        
        elif state == 'short':
            held = i - entry_tick if entry_tick else 0
            if held >= min_hold and zz <= exit_z:
                # Cover shorts
                if pos_A < 0:
                    cash -= abs(pos_A) * a_ask
                if pos_B < 0:
                    cash -= abs(pos_B) * b_ask
                pos_A = 0
                pos_B = 0
                state = 'flat'
                last_exit_tick = i
                trades += 1
        
        elif state == 'long':
            held = i - entry_tick if entry_tick else 0
            if held >= min_hold and zz >= -exit_z:
                # Close longs
                if pos_A > 0:
                    cash += pos_A * a_bid
                if pos_B > 0:
                    cash += pos_B * b_bid
                pos_A = 0
                pos_B = 0
                state = 'flat'
                last_exit_tick = i
                trades += 1
    
    # Final MTM
    final_pnl = cash + pos_A * a_mid + pos_B * b_mid
    return final_pnl, trades


# Grid search
print("\n" + "="*80)
print("OPTIMIZING ENTRY_Z, EXIT_Z, and COST_MULT")
print("="*80)

entry_z_range = [1.5, 2.0, 2.5, 3.0, 3.5]
exit_z_range = [0.25, 0.5, 0.75]
cost_mult_range = [1.0, 1.5, 2.0, 2.5]

results = []
best_pnl = -float('inf')
best_params = None

total_combos = len(entry_z_range) * len(exit_z_range) * len(cost_mult_range)
print(f"Testing {total_combos} parameter combinations...\n")

for i, (entry_z, exit_z, cost_mult) in enumerate(product(entry_z_range, exit_z_range, cost_mult_range)):
    pnl, trades = backtest(entry_z, exit_z, cost_mult)
    results.append({
        'entry_z': entry_z,
        'exit_z': exit_z,
        'cost_mult': cost_mult,
        'pnl': pnl,
        'trades': trades
    })
    
    if pnl > best_pnl:
        best_pnl = pnl
        best_params = (entry_z, exit_z, cost_mult)
    
    # Progress indicator
    if (i + 1) % 10 == 0:
        print(f"Tested {i+1}/{total_combos} combinations...")

# Convert to DataFrame and sort
results_df = pd.DataFrame(results).sort_values('pnl', ascending=False)

print("\n" + "="*80)
print("TOP 10 PARAMETER COMBINATIONS")
print("="*80)
print(results_df.head(10).to_string(index=False))

print("\n" + "="*80)
print("BEST PARAMETERS")
print("="*80)
print(f"Entry Z-Score:  {best_params[0]}")
print(f"Exit Z-Score:   {best_params[1]}")
print(f"Cost Mult:      {best_params[2]}")
print(f"Best PnL:       {best_pnl:.2f}")
best_row = results_df.iloc[0]
print(f"Total Trades:   {int(best_row['trades'])}")
print(f"Avg PnL/Trade:  {best_pnl / (best_row['trades']/2):.2f}" if best_row['trades'] > 0 else "")

print("\n" + "="*80)
print("WORST 5 PARAMETER COMBINATIONS")
print("="*80)
print(results_df.tail(5).to_string(index=False))

# Save results
results_df.to_csv('optimization_results.csv', index=False)
print("\n✅ Full results saved to 'optimization_results.csv'")
