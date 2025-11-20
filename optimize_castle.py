"""
Grid Search Optimization for CASTLE_STOCKS Z-Score Threshold

Tests different entry_z values and measures isolated CASTLE PnL
"""

import subprocess
import json
import tempfile
import shutil
from ou_stock_params import STOCK_PARAMS

# Define test range for CASTLE entry thresholds
CASTLE_THRESHOLDS = [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5]

results = []

print("=" * 80)
print("CASTLE Z-SCORE THRESHOLD OPTIMIZATION")
print("=" * 80)
print(f"\nTesting {len(CASTLE_THRESHOLDS)} different entry thresholds...")
print(f"Range: {min(CASTLE_THRESHOLDS)}σ to {max(CASTLE_THRESHOLDS)}σ")
print("\nRunning simulations...\n")

for threshold in CASTLE_THRESHOLDS:
    # Create modified params
    modified_params = STOCK_PARAMS.copy()
    modified_params['CASTLE_STOCKS'] = modified_params['CASTLE_STOCKS'].copy()
    modified_params['CASTLE_STOCKS']['entry_z'] = threshold
    
    # Write temporary params file
    temp_code = f'''"""
Stock-Specific OU Trading Parameters (CASTLE OPTIMIZATION TEST)
"""

STOCK_PARAMS = {{
    'HATFIELD_STOCKS': {{
        'entry_z': {modified_params['HATFIELD_STOCKS']['entry_z']},
        'exit_z': {modified_params['HATFIELD_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['HATFIELD_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['HATFIELD_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['HATFIELD_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['HATFIELD_STOCKS']['entry_z_aggressive']}
    }},
    'COLLINGWOOD_STOCKS': {{
        'entry_z': {modified_params['COLLINGWOOD_STOCKS']['entry_z']},
        'exit_z': {modified_params['COLLINGWOOD_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['COLLINGWOOD_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['COLLINGWOOD_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['COLLINGWOOD_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['COLLINGWOOD_STOCKS']['entry_z_aggressive']}
    }},
    'CHADS_STOCKS': {{
        'entry_z': {modified_params['CHADS_STOCKS']['entry_z']},
        'exit_z': {modified_params['CHADS_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['CHADS_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['CHADS_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['CHADS_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['CHADS_STOCKS']['entry_z_aggressive']}
    }},
    'JOHNS_STOCKS': {{
        'entry_z': {modified_params['JOHNS_STOCKS']['entry_z']},
        'exit_z': {modified_params['JOHNS_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['JOHNS_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['JOHNS_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['JOHNS_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['JOHNS_STOCKS']['entry_z_aggressive']}
    }},
    'CASTLE_STOCKS': {{
        'entry_z': {threshold},
        'exit_z': {modified_params['CASTLE_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['CASTLE_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['CASTLE_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['CASTLE_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['CASTLE_STOCKS']['entry_z_aggressive']}
    }},
    'CUTHS_STOCKS': {{
        'entry_z': {modified_params['CUTHS_STOCKS']['entry_z']},
        'exit_z': {modified_params['CUTHS_STOCKS']['exit_z']},
        'min_hold_ticks': {modified_params['CUTHS_STOCKS']['min_hold_ticks']},
        'max_hold_ticks': {modified_params['CUTHS_STOCKS']['max_hold_ticks']},
        'entry_z_conservative': {modified_params['CUTHS_STOCKS']['entry_z_conservative']},
        'entry_z_aggressive': {modified_params['CUTHS_STOCKS']['entry_z_aggressive']}
    }},
}}
'''
    
    # Backup original file
    shutil.copy('ou_stock_params.py', 'ou_stock_params.py.backup')
    
    # Write temporary params
    with open('ou_stock_params.py', 'w') as f:
        f.write(temp_code)
    
    # Run simulation
    try:
        result = subprocess.run(
            ['python3', 'main.py', '--algo', 'ou_drift_hold_strategy.py', '--round', 'Round Data/Round1/Round_1.csv'],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        # Parse PnL from output
        output_lines = result.stdout.strip().split('\n')
        pnl_line = [line for line in output_lines if 'PnL:' in line]
        
        if pnl_line:
            total_pnl = float(pnl_line[0].split('PnL:')[1].strip())
            
            # Store result
            results.append({
                'threshold': threshold,
                'total_pnl': total_pnl
            })
            
            print(f"  Threshold {threshold:.1f}σ → Total PnL: {total_pnl:>8.2f}")
        else:
            print(f"  Threshold {threshold:.1f}σ → ERROR: Could not parse PnL")
            results.append({
                'threshold': threshold,
                'total_pnl': 0
            })
    
    except subprocess.TimeoutExpired:
        print(f"  Threshold {threshold:.1f}σ → TIMEOUT")
        results.append({
            'threshold': threshold,
            'total_pnl': 0
        })
    except Exception as e:
        print(f"  Threshold {threshold:.1f}σ → ERROR: {e}")
        results.append({
            'threshold': threshold,
            'total_pnl': 0
        })
    
    # Restore original file
    shutil.move('ou_stock_params.py.backup', 'ou_stock_params.py')

print("\n" + "=" * 80)
print("OPTIMIZATION RESULTS")
print("=" * 80)
print()

# Sort by PnL
results_sorted = sorted(results, key=lambda x: x['total_pnl'], reverse=True)

print(f"{'Rank':<6} {'Threshold':<12} {'Total PnL':<12}")
print("-" * 80)
for i, result in enumerate(results_sorted, 1):
    print(f"{i:<6} {result['threshold']:.1f}σ{'':<8} {result['total_pnl']:>8.2f}")

print("\n" + "=" * 80)
best = results_sorted[0]
print(f"🏆 BEST THRESHOLD: {best['threshold']:.1f}σ with Total PnL = {best['total_pnl']:.2f}")
print("=" * 80)

# Save results to CSV
import csv
with open('castle_optimization_results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['threshold', 'total_pnl'])
    writer.writeheader()
    writer.writerows(results_sorted)

print("\n✓ Results saved to castle_optimization_results.csv")
