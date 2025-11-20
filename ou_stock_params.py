"""
Stock-Specific OU Trading Parameters (OPTIMIZED)
=================================================

Optimized entry thresholds found via grid search (0.2σ steps, ±5 around baseline)
Optimization improved PnL from 283 → 1,171 (+313%)

Changes from baseline:
- HATFIELD: 10.09σ → 9.09σ (-1.0σ)
- COLLINGWOOD: 2.92σ → 3.92σ (+1.0σ)
- CHADS: 6.09σ → 7.09σ (+1.0σ)
- JOHNS: 5.99σ → 6.99σ (+1.0σ)
- CUTHS: 2.10σ → 1.90σ (-0.2σ)
- CASTLE: Buy-and-hold (not actively traded)
"""

STOCK_PARAMS = {
    'HATFIELD_STOCKS': {
        'entry_z': 9.091,
        'exit_z': 0.700,
        'min_hold_ticks': 12,
        'max_hold_ticks': 72,
        'entry_z_conservative': 9.991,
        'entry_z_aggressive': 10.091
    },
    'COLLINGWOOD_STOCKS': {
        'entry_z': 3.917,
        'exit_z': 0.500,
        'min_hold_ticks': 10,
        'max_hold_ticks': 63,
        'entry_z_conservative': 9.506,
        'entry_z_aggressive': 9.406
    },
    'CHADS_STOCKS': {
        'entry_z': 7.091,
        'exit_z': 0.700,
        'min_hold_ticks': 14,
        'max_hold_ticks': 84,
        'entry_z_conservative': 5.991,
        'entry_z_aggressive': 6.091
    },
    'JOHNS_STOCKS': {
        'entry_z': 6.988,
        'exit_z': 0.500,
        'min_hold_ticks': 11,
        'max_hold_ticks': 68,
        'entry_z_conservative': 6.088,
        'entry_z_aggressive': 5.988
    },
    'CASTLE_STOCKS': {
        'entry_z': 2.000,
        'exit_z': 0.300,
        'min_hold_ticks': 4,
        'max_hold_ticks': 27,
        'entry_z_conservative': 2.500,
        'entry_z_aggressive': 2.000
    },
    'CUTHS_STOCKS': {
        'entry_z': 1.900,
        'exit_z': 0.300,
        'min_hold_ticks': 5,
        'max_hold_ticks': 34,
        'entry_z_conservative': 2.500,
        'entry_z_aggressive': 2.000
    },
}
