"""
Comprehensive Z-Score Optimization for All Stocks

Uses CURRENT z-score thresholds as starting point, then searches
in 0.2σ increments ±5 steps around each threshold.

Strategy:
1. Start from current entry_z threshold for each stock
2. Test ±1.0σ around that threshold (0.2σ steps, 11 total points)
3. Optimize each stock independently
4. Report best combination
"""

import subprocess
import shutil
import numpy as np
import pandas as pd
from ou_drift_params import OU_DRIFT_PARAMS
from ou_stock_params import STOCK_PARAMS

def generate_search_range(current_threshold, step=0.2, num_steps=5):
    """Generate search range around current threshold
    
    Args:
        current_threshold: Starting z-score threshold
        step: Increment size (default 0.2σ)
        num_steps: Steps in each direction (default 5)
    
    Returns:
        Array of thresholds from (current - 5*0.2) to (current + 5*0.2)
    """
    lower = current_threshold - (num_steps * step)
    upper = current_threshold + (num_steps * step)
    num_points = 2 * num_steps + 1  # 11 points total
    return np.linspace(lower, upper, num_points)

def run_backtest_with_params(stock_params_dict):
    """Run backtest with given parameters and return PnL"""
    # Generate param file content
    param_code = '"""\nStock-Specific OU Trading Parameters (OPTIMIZATION)\n"""\n\nSTOCK_PARAMS = {\n'
    
    for product, params in stock_params_dict.items():
        param_code += f"    '{product}': {{\n"
        param_code += f"        'entry_z': {params['entry_z']:.3f},\n"
        param_code += f"        'exit_z': {params['exit_z']:.3f},\n"
        param_code += f"        'min_hold_ticks': {params['min_hold_ticks']},\n"
        param_code += f"        'max_hold_ticks': {params['max_hold_ticks']},\n"
        param_code += f"        'entry_z_conservative': {params.get('entry_z_conservative', 2.5):.3f},\n"
        param_code += f"        'entry_z_aggressive': {params.get('entry_z_aggressive', 2.0):.3f}\n"
        param_code += f"    }},\n"
    
    param_code += "}\n"
    
    # Backup and write
    shutil.copy('ou_stock_params.py', 'ou_stock_params.py.backup')
    with open('ou_stock_params.py', 'w') as f:
        f.write(param_code)
    
    # Run backtest
    try:
        result = subprocess.run(
            ['python3', 'main.py', '--algo', 'ou_drift_hold_strategy.py', 
             '--round', 'Round Data/Round1/Round_1.csv'],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        # Parse PnL
        output_lines = result.stdout.strip().split('\n')
        pnl_line = [line for line in output_lines if 'PnL:' in line]
        
        if pnl_line:
            pnl = float(pnl_line[0].split('PnL:')[1].strip())
        else:
            pnl = -9999  # Error case
            
    except Exception as e:
        print(f"    ERROR: {e}")
        pnl = -9999
    
    # Restore original
    shutil.move('ou_stock_params.py.backup', 'ou_stock_params.py')
    
    return pnl

# ============================================================================
# MAIN OPTIMIZATION
# ============================================================================

print("=" * 100)
print("MULTI-STOCK Z-SCORE OPTIMIZATION")
print("=" * 100)
print()

# Get all tradeable stocks (exclude CASTLE which is buy-and-hold)
tradeable_stocks = [p for p in OU_DRIFT_PARAMS.keys() if p != 'CASTLE_STOCKS']

# Phase 1: Use current thresholds as starting point
print("PHASE 1: Using current z-score thresholds as starting point")
print("-" * 100)

initial_thresholds = {}
search_ranges = {}

for product in tradeable_stocks:
    current = STOCK_PARAMS[product]['entry_z']
    initial_thresholds[product] = current
    search_ranges[product] = generate_search_range(current, step=0.2, num_steps=5)
    
    print(f"{product:20s} → Current: {current:.2f}σ, Search range: [{search_ranges[product][0]:.2f}, {search_ranges[product][-1]:.2f}] (step=0.2σ)")

print()

# Phase 2: Optimize each stock independently
print("PHASE 2: Independent optimization per stock")
print("-" * 100)
print()

best_thresholds = STOCK_PARAMS.copy()
baseline_pnl = run_backtest_with_params(best_thresholds)
print(f"Baseline PnL (current params): {baseline_pnl:.2f}")
print()

optimization_results = {}

for target_stock in tradeable_stocks:
    print(f"\nOptimizing {target_stock}...")
    print(f"  Testing {len(search_ranges[target_stock])} thresholds...")
    
    stock_results = []
    
    for threshold in search_ranges[target_stock]:
        # Create test params (modify only target stock)
        test_params = best_thresholds.copy()
        test_params[target_stock] = test_params[target_stock].copy()
        test_params[target_stock]['entry_z'] = threshold
        
        # Run backtest
        pnl = run_backtest_with_params(test_params)
        stock_results.append({
            'threshold': threshold,
            'pnl': pnl
        })
        
        print(f"    {threshold:.2f}σ → PnL: {pnl:>8.2f}")
    
    # Find best threshold for this stock
    best_result = max(stock_results, key=lambda x: x['pnl'])
    optimization_results[target_stock] = {
        'original': best_thresholds[target_stock]['entry_z'],
        'optimized': best_result['threshold'],
        'improvement': best_result['pnl'] - baseline_pnl,
        'all_results': stock_results
    }
    
    # Update best thresholds
    if best_result['pnl'] > baseline_pnl:
        best_thresholds[target_stock]['entry_z'] = best_result['threshold']
        baseline_pnl = best_result['pnl']
        print(f"  ✓ IMPROVED: {best_result['threshold']:.2f}σ → PnL: {best_result['pnl']:.2f} (+{best_result['pnl'] - baseline_pnl:.2f})")
    else:
        print(f"  • No improvement, keeping original {best_thresholds[target_stock]['entry_z']:.2f}σ")

# Phase 3: Test final combination
print("\n" + "=" * 100)
print("PHASE 3: Final optimized combination")
print("=" * 100)
print()

final_pnl = run_backtest_with_params(best_thresholds)

print(f"{'Stock':<20s} {'Original':<12s} {'Optimized':<12s} {'Change':<12s}")
print("-" * 100)

for product in tradeable_stocks:
    if product in optimization_results:
        orig = optimization_results[product]['original']
        opt = optimization_results[product]['optimized']
        change = opt - orig
        print(f"{product:<20s} {orig:<12.2f} {opt:<12.2f} {change:+.2f}σ")

print()
print("=" * 100)
print(f"BASELINE PnL:    {run_backtest_with_params(STOCK_PARAMS):.2f}")
print(f"OPTIMIZED PnL:   {final_pnl:.2f}")
print(f"IMPROVEMENT:     {final_pnl - run_backtest_with_params(STOCK_PARAMS):+.2f}")
print("=" * 100)

# Save optimized parameters
print("\nSaving optimized parameters to ou_stock_params_optimized.py...")

param_code = '"""\nStock-Specific OU Trading Parameters (OPTIMIZED)\n\nGenerated by optimize_all_stocks.py\n"""\n\nSTOCK_PARAMS = {\n'

for product, params in best_thresholds.items():
    param_code += f"    '{product}': {{\n"
    param_code += f"        'entry_z': {params['entry_z']:.3f},\n"
    param_code += f"        'exit_z': {params['exit_z']:.3f},\n"
    param_code += f"        'min_hold_ticks': {params['min_hold_ticks']},\n"
    param_code += f"        'max_hold_ticks': {params['max_hold_ticks']},\n"
    param_code += f"        'entry_z_conservative': {params.get('entry_z_conservative', 2.5):.3f},\n"
    param_code += f"        'entry_z_aggressive': {params.get('entry_z_aggressive', 2.0):.3f}\n"
    param_code += f"    }},\n"

param_code += "}\n"

with open('ou_stock_params_optimized.py', 'w') as f:
    f.write(param_code)

print("✓ Saved to ou_stock_params_optimized.py")

# Save detailed results to CSV
results_df = pd.DataFrame([
    {
        'stock': stock,
        'original_threshold': res['original'],
        'optimized_threshold': res['optimized'],
        'improvement': res['improvement']
    }
    for stock, res in optimization_results.items()
])

results_df.to_csv('optimization_results.csv', index=False)
print("✓ Detailed results saved to optimization_results.csv")
