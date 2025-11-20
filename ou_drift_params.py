"""
OU Model Parameters with Drift - Calibrated from Historical Data
======================================================================

Each stock is modeled as an Ornstein-Uhlenbeck process with linear drift:
    dX_t = κ(θ(t) - X_t)dt + σ dW_t
    where θ(t) = θ_0 + μ·t

Parameters:
- kappa (κ): Mean reversion speed (1/ticks) - higher = faster reversion
- theta (θ): Long-term equilibrium level of detrended price
- mu (μ): Drift rate in price per tick - trend component
- sigma (σ): Volatility per √tick - random fluctuation magnitude
- half_life: Time for 50% reversion (ticks) = ln(2)/κ
- trend_intercept: Initial price level at t=0

Trading Interpretation:
- Current drift-adjusted level: θ(t) = trend_intercept + mu * t
- Deviation from equilibrium: residual = price - θ(t)
- Expected reversion: deviation should decay as exp(-κ * Δt)
- Entry signal: |residual| / sigma > threshold (e.g., 2.5σ)
- Exit signal: |residual| / sigma < exit_threshold (e.g., 0.5σ)
"""

OU_DRIFT_PARAMS = {
    'HATFIELD_STOCKS': {
        'kappa': 0.01901868,
        'theta': 0.00506666,
        'mu': 0.01385074,
        'sigma': 0.77757331,
        'half_life': 36.4456,
        'trend_intercept': 91.63470270,
        'n_observations': 1000
    },
    'COLLINGWOOD_STOCKS': {
        'kappa': 0.02167435,
        'theta': -0.09893970,
        'mu': 0.01413298,
        'sigma': 0.78965504,
        'half_life': 31.9801,
        'trend_intercept': 86.78444444,
        'n_observations': 1000
    },
    'CHADS_STOCKS': {
        'kappa': 0.01647930,
        'theta': -0.70830376,
        'mu': 0.02572636,
        'sigma': 1.30106883,
        'half_life': 42.0617,
        'trend_intercept': 200.69795796,
        'n_observations': 1000
    },
    'JOHNS_STOCKS': {
        'kappa': 0.02032634,
        'theta': -0.98213677,
        'mu': 0.03215447,
        'sigma': 1.27991117,
        'half_life': 34.1009,
        'trend_intercept': 88.65368769,
        'n_observations': 1000
    },
    'CASTLE_STOCKS': {
        'kappa': 0.05008489,
        'theta': 0.03677864,
        'mu': 0.00708056,
        'sigma': 0.50080860,
        'half_life': 13.8394,
        'trend_intercept': 200.19618018,
        'n_observations': 1000
    },
    'CUTHS_STOCKS': {
        'kappa': 0.04076099,
        'theta': -0.36112985,
        'mu': -0.01202156,
        'sigma': 0.74233198,
        'half_life': 17.0052,
        'trend_intercept': 142.01778979,
        'n_observations': 1000
    },
}
