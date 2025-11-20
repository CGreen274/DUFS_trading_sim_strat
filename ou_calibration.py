"""
Ornstein-Uhlenbeck Model Calibration with Drift
================================================

This module calibrates an OU process with linear drift for each stock:
    dX_t = κ(θ(t) - X_t)dt + σ dW_t
    where θ(t) = θ_0 + μ·t (drifting equilibrium level)

The model captures:
- Mean reversion speed (kappa): how quickly price returns to equilibrium
- Drift rate (mu): the trend in the equilibrium level over time  
- Long-term mean (theta): the initial equilibrium level
- Volatility (sigma): random fluctuation magnitude

Usage:
    from ou_calibration import calibrate_ou_with_drift, load_market_data
    
    # Load historical data
    df = load_market_data("Round Data/Round1/Round_1.csv")
    
    # Calibrate for all stocks
    params = calibrate_ou_with_drift(df)
    
    # Access parameters for a specific stock
    stock_params = params['HATFIELD_STOCKS']
    kappa = stock_params['kappa']
    theta = stock_params['theta']
    mu = stock_params['mu']
    sigma = stock_params['sigma']
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


def load_market_data(csv_path: str) -> pd.DataFrame:
    """
    Load market data from CSV file.
    
    Args:
        csv_path: Path to CSV file with columns: timestamp, bid_price_1, ask_price_1, product
        
    Returns:
        DataFrame with columns: timestamp, product, mid_price
    """
    df = pd.read_csv(csv_path)
    
    # Calculate mid price
    df['mid_price'] = (df['bid_price_1'] + df['ask_price_1']) / 2.0
    
    # Keep only essential columns
    df = df[['timestamp', 'product', 'mid_price']].copy()
    
    return df


def detrend_series(prices: np.ndarray, timestamps: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Remove linear trend from price series.
    
    Args:
        prices: Array of mid prices
        timestamps: Array of timestamps (for trend estimation)
        
    Returns:
        (detrended_prices, drift_rate, intercept)
    """
    # Fit linear trend: price = intercept + drift_rate * time using least squares
    # y = mx + b  =>  prices = slope * timestamps + intercept
    n = len(timestamps)
    sum_t = np.sum(timestamps)
    sum_p = np.sum(prices)
    sum_tp = np.sum(timestamps * prices)
    sum_t2 = np.sum(timestamps ** 2)
    
    # Compute slope and intercept
    slope = (n * sum_tp - sum_t * sum_p) / (n * sum_t2 - sum_t ** 2)
    intercept = (sum_p - slope * sum_t) / n
    
    # Remove trend
    trend = intercept + slope * timestamps
    detrended = prices - trend
    
    return detrended, slope, intercept


def fit_ou_to_residuals(residuals: np.ndarray, dt: float = 1.0) -> Tuple[float, float, float]:
    """
    Fit Ornstein-Uhlenbeck process to detrended residuals using discrete-time AR(1).
    
    The OU process dX = κ(θ - X)dt + σ dW discretizes to:
        X_{t+1} = X_t + κ(θ - X_t)Δt + σ√Δt ε_t
    
    Rearranging: X_{t+1} = (1 - κΔt)X_t + κθΔt + σ√Δt ε_t
    
    This is AR(1): X_{t+1} = a·X_t + b + noise
    where: a = 1 - κΔt,  b = κθΔt,  noise ~ N(0, σ²Δt)
    
    Args:
        residuals: Detrended price series (should have mean ~0)
        dt: Time step size (default 1 tick)
        
    Returns:
        (kappa, theta, sigma) - mean reversion speed, long-term level, volatility
    """
    X_t = residuals[:-1]
    X_t1 = residuals[1:]
    
    # Fit AR(1): X_{t+1} = a·X_t + b + ε
    # Use least squares: [a, b] = (X'X)^{-1} X'Y
    n = len(X_t)
    X_matrix = np.column_stack([X_t, np.ones(n)])
    Y = X_t1
    
    # Solve normal equations
    coeffs = np.linalg.lstsq(X_matrix, Y, rcond=None)[0]
    a, b = coeffs
    
    # Calculate residuals (innovations)
    predictions = a * X_t + b
    innovations = X_t1 - predictions
    
    # Extract OU parameters
    # a = 1 - κΔt  =>  κ = (1 - a) / Δt
    kappa = (1 - a) / dt
    
    # Prevent negative or zero kappa (no mean reversion)
    if kappa <= 0:
        kappa = 1e-6
    
    # b = κθΔt  =>  θ = b / (κΔt)
    theta = b / (kappa * dt) if kappa > 1e-10 else 0.0
    
    # σ²Δt = Var(innovations)  =>  σ = sqrt(Var(innovations) / Δt)
    sigma = np.std(innovations) / np.sqrt(dt)
    
    return kappa, theta, sigma


def calculate_half_life(kappa: float) -> float:
    """
    Calculate mean reversion half-life in ticks.
    
    Half-life = ln(2) / κ
    
    Args:
        kappa: Mean reversion speed
        
    Returns:
        Half-life in ticks (time for deviation to decay by 50%)
    """
    if kappa <= 0:
        return np.inf
    return np.log(2) / kappa


def calibrate_ou_with_drift(df: pd.DataFrame, dt: float = 1.0) -> Dict[str, Dict[str, float]]:
    """
    Calibrate OU model with drift for each stock in the dataset.
    
    Process:
    1. Extract mid prices for each stock
    2. Detrend to remove linear drift
    3. Fit OU process to detrended residuals
    4. Package parameters for trading strategy
    
    Args:
        df: DataFrame with columns [timestamp, product, mid_price]
        dt: Time step (default 1 tick)
        
    Returns:
        Dictionary mapping product name to parameters:
        {
            'PRODUCT_NAME': {
                'kappa': mean reversion speed (1/ticks),
                'theta': long-term mean level of residuals,
                'mu': drift rate (price units per tick),
                'sigma': volatility (price units per √tick),
                'half_life': mean reversion half-life (ticks),
                'trend_intercept': initial price level,
                'n_observations': number of data points used
            }
        }
    """
    products = df['product'].unique()
    results = {}
    
    for product in products:
        # Extract price series for this stock
        product_df = df[df['product'] == product].sort_values('timestamp')
        timestamps = product_df['timestamp'].values
        prices = product_df['mid_price'].values
        
        if len(prices) < 50:
            print(f"⚠️  Skipping {product}: insufficient data ({len(prices)} points)")
            continue
        
        # Step 1: Detrend to extract drift
        residuals, drift_rate, intercept = detrend_series(prices, timestamps)
        
        # Step 2: Fit OU to residuals
        kappa, theta, sigma = fit_ou_to_residuals(residuals, dt)
        
        # Step 3: Calculate derived metrics
        half_life = calculate_half_life(kappa)
        
        # Step 4: Store results
        results[product] = {
            'kappa': kappa,
            'theta': theta,
            'mu': drift_rate,
            'sigma': sigma,
            'half_life': half_life,
            'trend_intercept': intercept,
            'n_observations': len(prices)
        }
        
        # Print summary
        print(f"✓ {product:20s} | κ={kappa:.6f} | μ={drift_rate:.6f} | σ={sigma:.3f} | half-life={half_life:.1f} ticks")
    
    return results


def save_params_to_file(params: Dict[str, Dict[str, float]], output_path: str = "ou_drift_params.py"):
    """
    Save calibrated parameters to a Python file for import by trading strategy.
    
    Args:
        params: Dictionary of OU parameters from calibrate_ou_with_drift()
        output_path: Path to output .py file
    """
    lines = [
        '"""',
        'OU Model Parameters with Drift - Calibrated from Historical Data',
        '=' * 70,
        '',
        'Each stock is modeled as an Ornstein-Uhlenbeck process with linear drift:',
        '    dX_t = κ(θ(t) - X_t)dt + σ dW_t',
        '    where θ(t) = θ_0 + μ·t',
        '',
        'Parameters:',
        '- kappa (κ): Mean reversion speed (1/ticks) - higher = faster reversion',
        '- theta (θ): Long-term equilibrium level of detrended price',
        '- mu (μ): Drift rate in price per tick - trend component',
        '- sigma (σ): Volatility per √tick - random fluctuation magnitude',
        '- half_life: Time for 50% reversion (ticks) = ln(2)/κ',
        '- trend_intercept: Initial price level at t=0',
        '',
        'Trading Interpretation:',
        '- Current drift-adjusted level: θ(t) = trend_intercept + mu * t',
        '- Deviation from equilibrium: residual = price - θ(t)',
        '- Expected reversion: deviation should decay as exp(-κ * Δt)',
        '- Entry signal: |residual| / sigma > threshold (e.g., 2.5σ)',
        '- Exit signal: |residual| / sigma < exit_threshold (e.g., 0.5σ)',
        '"""',
        '',
        'OU_DRIFT_PARAMS = {'
    ]
    
    for product, p in params.items():
        lines.append(f"    '{product}': {{")
        lines.append(f"        'kappa': {p['kappa']:.8f},")
        lines.append(f"        'theta': {p['theta']:.8f},")
        lines.append(f"        'mu': {p['mu']:.8f},")
        lines.append(f"        'sigma': {p['sigma']:.8f},")
        lines.append(f"        'half_life': {p['half_life']:.4f},")
        lines.append(f"        'trend_intercept': {p['trend_intercept']:.8f},")
        lines.append(f"        'n_observations': {p['n_observations']}")
        lines.append("    },")
    
    lines.append("}")
    lines.append("")
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"\n✅ Parameters saved to '{output_path}'")
    print(f"   Import with: from ou_drift_params import OU_DRIFT_PARAMS")


def print_summary_statistics(params: Dict[str, Dict[str, float]]):
    """
    Print summary statistics across all stocks.
    
    Args:
        params: Dictionary of OU parameters from calibrate_ou_with_drift()
    """
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    kappas = [p['kappa'] for p in params.values()]
    mus = [p['mu'] for p in params.values()]
    sigmas = [p['sigma'] for p in params.values()]
    half_lives = [p['half_life'] for p in params.values() if np.isfinite(p['half_life'])]
    
    print(f"\nMean Reversion Speed (κ):")
    print(f"  Mean: {np.mean(kappas):.6f}  |  Median: {np.median(kappas):.6f}")
    print(f"  Min:  {np.min(kappas):.6f}  |  Max:    {np.max(kappas):.6f}")
    
    print(f"\nDrift Rate (μ):")
    print(f"  Mean: {np.mean(mus):.6f}  |  Median: {np.median(mus):.6f}")
    print(f"  Min:  {np.min(mus):.6f}  |  Max:    {np.max(mus):.6f}")
    
    print(f"\nVolatility (σ):")
    print(f"  Mean: {np.mean(sigmas):.4f}  |  Median: {np.median(sigmas):.4f}")
    print(f"  Min:  {np.min(sigmas):.4f}  |  Max:    {np.max(sigmas):.4f}")
    
    if half_lives:
        print(f"\nHalf-Life (ticks):")
        print(f"  Mean: {np.mean(half_lives):.1f}  |  Median: {np.median(half_lives):.1f}")
        print(f"  Min:  {np.min(half_lives):.1f}  |  Max:    {np.max(half_lives):.1f}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    """
    Example usage: Run this file directly to calibrate OU models.
    
    Command line:
        python ou_calibration.py
    """
    print("="*80)
    print("OU MODEL CALIBRATION WITH DRIFT")
    print("="*80)
    
    # Load data
    csv_path = "Round Data/Round1/Round_1.csv"
    print(f"\nLoading data from: {csv_path}")
    df = load_market_data(csv_path)
    print(f"✓ Loaded {len(df)} observations for {df['product'].nunique()} products")
    
    # Calibrate models
    print(f"\nCalibrating OU models with drift...\n")
    params = calibrate_ou_with_drift(df)
    
    # Print summary
    print_summary_statistics(params)
    
    # Save to file
    save_params_to_file(params)
    
    print("\n✓ Calibration complete!")
    print("\nNext steps:")
    print("  1. Review parameters in 'ou_drift_params.py'")
    print("  2. Import in your trading strategy:")
    print("     from ou_drift_params import OU_DRIFT_PARAMS")
    print("  3. Calculate signals:")
    print("     theta_t = params['trend_intercept'] + params['mu'] * current_tick")
    print("     residual = current_price - theta_t")
    print("     z_score = residual / params['sigma']")
    print("     # Enter when |z_score| > 2.5, exit when |z_score| < 0.5")
