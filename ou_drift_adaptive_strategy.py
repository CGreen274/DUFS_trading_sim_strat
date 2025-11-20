"""
OU Drift Adaptive Strategy - PERCENTILE THRESHOLDS + TURNING POINT CONFIRMATION
================================================================================

Adaptive strategy that uses rolling percentiles of |z-score| to set dynamic
entry/exit thresholds, with turning point detection for improved entry timing.

Key Features:
1. Rolling window of |z| to compute p90 (entry) and p35 (exit/scale-out)
2. Entry requires BOTH |z| > p90 AND turning point confirmation (z-slope reversal)
3. Exit on opposite signal OR |z| < p35 (partial mean reversion)
4. Same scaling + hold-until-opposite logic as fixed strategy

Advantages:
- Automatically adapts to regime changes (tightens in calm, widens in volatile)
- Turning point filter reduces premature fading
- Percentile targets maintain consistent signal frequency across regimes
- No overfitting to specific σ values
"""

from datamodel import *
from ou_drift_params import OU_DRIFT_PARAMS
from ou_stock_params import STOCK_PARAMS
from typing import Dict, Optional
from collections import deque


class Trader:
    def __init__(self):
        # ========== ADJUSTABLE PARAMETERS ==========
        
        # Buy-and-Hold Stocks (no active trading)
        self.BUY_AND_HOLD_STOCKS = {'CASTLE_STOCKS'}  # Just hold until maturity
        self.buy_and_hold_executed = set()  # Track which we've bought
        
        # Adaptive Percentile Configuration
        self.ADAPTIVE_ENABLED = True      # Enable percentile thresholds
        self.PERCENTILE_WINDOW = 400      # Rolling window size for percentile calculation
        self.ENTRY_PERCENTILE = 85        # Entry at 85th percentile of |z| (was 90, lowered for more trades)
        self.EXIT_PERCENTILE = 50         # Exit/scale-out at 50th percentile (was 35, raised to hold longer)
        self.MIN_WINDOW_FOR_ADAPT = 100   # Minimum samples before switching from fixed to adaptive (was 50, extended warmup)
        self.TURNING_POINT_REQUIRED = False # Require z-slope reversal for entry (disabled for testing)
        self.TURNING_LOOKBACK = 3         # Ticks to confirm slope change
        
        # Fallback fixed thresholds (used during warmup)
        self.USE_STOCK_SPECIFIC = True    # Use tailored thresholds per stock during warmup
        self.GLOBAL_ENTRY_Z = 2.5         # Fallback entry threshold
        self.GLOBAL_MIN_HOLD = 8          # Minimum hold period (ticks)
        self.GLOBAL_MAX_HOLD = 150        # Maximum hold period (ticks)
        
        # Position Management - Scaling Strategy
        self.SCALE_IN_ENABLED = True      # Enable scaling into positions
        self.INITIAL_POSITION_SIZE = 5    # Initial entry size
        self.SCALE_SIZE = 5               # Additional size per scale-in
        self.MAX_POSITION_PER_STOCK = 30  # Maximum total position
        
        # Scaling Thresholds (more levels for larger position)
        self.SCALE_2_MULTIPLIER = 1.2     # Add more at 1.2x entry threshold
        self.SCALE_3_MULTIPLIER = 1.4     # Add more at 1.4x entry threshold
        self.SCALE_4_MULTIPLIER = 1.6     # Add more at 1.6x entry threshold
        self.SCALE_5_MULTIPLIER = 1.8     # Add more at 1.8x entry threshold
        self.SCALE_6_MULTIPLIER = 2.0     # Add more at 2.0x entry threshold
        
        # Risk Controls
        self.MAX_SPREAD_TICKS = 2         # Skip trades if spread > this
        self.SCALE_COOLDOWN_TICKS = 3     # Wait between scale-ins
        self.EXIT_COOLDOWN_TICKS = 5      # Wait after full exit before re-entry
        
        # Adverse Movement Stop
        self.ADVERSE_STOP_SIGMA = 2.0     # Exit if z-score moves this much against us from entry
        
        # ===========================================
        
        # State tracking
        self.tick_count = 0
        self.positions_state: Dict[str, Dict] = {}
        self.cooldown_until: Dict[str, int] = {}
        
        # Adaptive tracking per product
        self.z_history: Dict[str, deque] = {}        # Rolling |z| values
        self.z_raw_history: Dict[str, deque] = {}    # Rolling z values (signed) for slope
        
    def _calculate_drift_adjusted_mean(self, product: str, current_tick: int) -> float:
        """Calculate the drift-adjusted equilibrium level: θ(t) = θ₀ + μ·t"""
        params = OU_DRIFT_PARAMS[product]
        theta_t = params['trend_intercept'] + params['mu'] * current_tick
        return theta_t
    
    def _calculate_z_score(self, product: str, current_price: float, current_tick: int) -> float:
        """Calculate standardized deviation from drift-adjusted mean."""
        params = OU_DRIFT_PARAMS[product]
        theta_t = self._calculate_drift_adjusted_mean(product, current_tick)
        residual = current_price - theta_t
        z_score = residual / params['sigma']
        return z_score
    
    def _update_z_history(self, product: str, z: float):
        """Update rolling z-score history for percentile calculation."""
        if product not in self.z_history:
            self.z_history[product] = deque(maxlen=self.PERCENTILE_WINDOW)
            self.z_raw_history[product] = deque(maxlen=self.TURNING_LOOKBACK + 1)
        
        self.z_history[product].append(abs(z))
        self.z_raw_history[product].append(z)
    
    def _percentile(self, values, p):
        """Compute percentile p (0-100) from list of values."""
        if len(values) == 0:
            return 0.0
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = int(k)
        c = f + 1
        if c >= len(sorted_vals):
            return sorted_vals[-1]
        d0 = sorted_vals[f] * (c - k)
        d1 = sorted_vals[c] * (k - f)
        return d0 + d1
    
    def _get_adaptive_thresholds(self, product: str) -> Dict[str, float]:
        """Get adaptive percentile-based thresholds or fallback to fixed."""
        # Stock-specific hold times (use from STOCK_PARAMS if available)
        if self.USE_STOCK_SPECIFIC and product in STOCK_PARAMS:
            params = STOCK_PARAMS[product]
            min_hold = params['min_hold_ticks']
            max_hold = params['max_hold_ticks']
            fallback_entry = params['entry_z']
        else:
            min_hold = self.GLOBAL_MIN_HOLD
            max_hold = self.GLOBAL_MAX_HOLD
            fallback_entry = self.GLOBAL_ENTRY_Z
        
        # Check if we have enough data for adaptive
        if not self.ADAPTIVE_ENABLED or product not in self.z_history:
            return {
                'entry_z': fallback_entry,
                'exit_z': fallback_entry * 0.3,  # Conservative exit
                'min_hold_ticks': min_hold,
                'max_hold_ticks': max_hold
            }
        
        history = self.z_history[product]
        if len(history) < self.MIN_WINDOW_FOR_ADAPT:
            # Warmup: use fixed thresholds
            return {
                'entry_z': fallback_entry,
                'exit_z': fallback_entry * 0.3,
                'min_hold_ticks': min_hold,
                'max_hold_ticks': max_hold
            }
        
        # Compute percentile thresholds
        entry_z = self._percentile(list(history), self.ENTRY_PERCENTILE)
        exit_z = self._percentile(list(history), self.EXIT_PERCENTILE)
        
        # Clamp to reasonable bounds (safety)
        entry_z = max(1.5, min(entry_z, 15.0))
        exit_z = max(0.5, min(exit_z, entry_z * 0.6))
        
        return {
            'entry_z': entry_z,
            'exit_z': exit_z,
            'min_hold_ticks': min_hold,
            'max_hold_ticks': max_hold
        }
    
    def _detect_turning_point(self, product: str, current_z: float) -> bool:
        """Detect if z-score is at a turning point (slope reversal)."""
        if not self.TURNING_POINT_REQUIRED:
            return True  # Always allow entry if turning point not required
        
        if product not in self.z_raw_history:
            return False
        
        history = list(self.z_raw_history[product])
        if len(history) < self.TURNING_LOOKBACK + 1:
            return False  # Not enough data yet
        
        # Check slope change: compute deltas
        # For long entry (z < 0): want z rising (becoming less negative) = turning up from bottom
        # For short entry (z > 0): want z falling (becoming less positive) = turning down from top
        
        recent = history[-self.TURNING_LOOKBACK:]
        if len(recent) < 2:
            return False
        
        # Compute average slope before and after
        mid = len(recent) // 2
        early_slope = recent[mid] - recent[0]
        late_slope = recent[-1] - recent[mid]
        
        # Long entry (z < 0): slope was negative (falling) now positive (rising)
        if current_z < 0:
            return early_slope < 0 and late_slope > 0
        # Short entry (z > 0): slope was positive (rising) now negative (falling)
        elif current_z > 0:
            return early_slope > 0 and late_slope < 0
        
        return False
    
    def _check_adverse_stop(self, product: str, current_z: float) -> bool:
        """Check if position has moved adversely beyond stop threshold."""
        if product not in self.positions_state:
            return False
        
        pos_info = self.positions_state[product]
        entry_z = pos_info['entry_z']
        direction = pos_info['direction']
        
        # Long position: adverse = z drops even more
        if direction > 0:
            if current_z < entry_z - self.ADVERSE_STOP_SIGMA:
                return True
        # Short position: adverse = z rises even more
        elif direction < 0:
            if current_z > entry_z + self.ADVERSE_STOP_SIGMA:
                return True
        
        return False
    
    def run(self, state: State) -> List[Order]:
        orders = []
        self.tick_count += 1
        
        for product in state.products:
            # Buy-and-Hold Logic for CASTLE
            if product in self.BUY_AND_HOLD_STOCKS:
                if product not in self.buy_and_hold_executed:
                    ob = state.orderbook.get(product)
                    if ob and ob["SELL"]:
                        best_ask = min(ob["SELL"].keys())
                        orders.append(Order(product, best_ask, self.MAX_POSITION_PER_STOCK))
                        self.buy_and_hold_executed.add(product)
                continue
            
            # Skip if no OU parameters
            if product not in OU_DRIFT_PARAMS:
                continue
            
            # Get orderbook
            ob = state.orderbook.get(product)
            if not ob or not ob["BUY"] or not ob["SELL"]:
                continue
            
            # Get prices
            best_bid = max(ob["BUY"].keys())
            best_ask = min(ob["SELL"].keys())
            mid_price = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid
            
            # Check spread cost
            tight_spread = spread <= self.MAX_SPREAD_TICKS
            
            # Calculate signal
            z_score = self._calculate_z_score(product, mid_price, self.tick_count)
            
            # Update history for adaptive thresholds
            self._update_z_history(product, z_score)
            
            # Get adaptive thresholds
            thresholds = self._get_adaptive_thresholds(product)
            
            # Get current position
            current_pos = state.positions.get(product, 0)
            has_position = product in self.positions_state
            
            # Track holding period
            if has_position:
                pos_info = self.positions_state[product]
                ticks_held = self.tick_count - pos_info['entry_tick']
                can_exit = ticks_held >= thresholds['min_hold_ticks']
                force_exit = ticks_held >= thresholds['max_hold_ticks']
            else:
                can_exit = False
                force_exit = False
            
            # Check adverse stop
            adverse_stop = self._check_adverse_stop(product, z_score)
            
            # ===================
            # EXIT LOGIC - OPPOSITE SIGNAL ONLY (same as fixed strategy)
            # ===================
            if has_position and current_pos != 0:
                pos_info = self.positions_state[product]
                direction = pos_info['direction']
                should_exit = False
                exit_reason = ""
                
                # Exit LONG only when we get a SHORT signal (z > +entry_threshold)
                if direction > 0 and can_exit and z_score > thresholds['entry_z']:
                    should_exit = True
                    exit_reason = "opposite_signal"
                
                # Exit SHORT only when we get a LONG signal (z < -entry_threshold)
                elif direction < 0 and can_exit and z_score < -thresholds['entry_z']:
                    should_exit = True
                    exit_reason = "opposite_signal"
                
                # Time stop (emergency exit)
                if not should_exit and force_exit:
                    should_exit = True
                    exit_reason = "time_stop"
                
                # Adverse movement stop (risk management)
                if not should_exit and can_exit and adverse_stop:
                    should_exit = True
                    exit_reason = "adverse_stop"
                
                if should_exit:
                    # Flatten entire position
                    if current_pos > 0:
                        orders.append(Order(product, best_bid, -current_pos))
                    else:
                        orders.append(Order(product, best_ask, -current_pos))
                    
                    # Clear state and set cooldown
                    del self.positions_state[product]
                    self.cooldown_until[product] = self.tick_count + self.EXIT_COOLDOWN_TICKS
                    
                    continue  # Don't enter on same tick
            
            # ===================
            # SCALE-IN LOGIC (up to 6 levels to reach max position of 30)
            # ===================
            if self.SCALE_IN_ENABLED and has_position and current_pos != 0:
                pos_info = self.positions_state[product]
                scale_level = pos_info.get('scale_level', 1)
                last_scale_tick = pos_info.get('last_scale_tick', pos_info['entry_tick'])
                direction = pos_info['direction']
                
                ticks_since_scale = self.tick_count - last_scale_tick
                can_scale = ticks_since_scale >= self.SCALE_COOLDOWN_TICKS
                can_add_more = abs(current_pos) < self.MAX_POSITION_PER_STOCK
                
                if can_scale and can_add_more and tight_spread:
                    entry_z_threshold = thresholds['entry_z']
                    
                    # Long position: scale in if z drops further
                    if direction > 0 and z_score < 0:
                        # Scale level 2 at 1.2x threshold
                        if scale_level == 1 and abs(z_score) > entry_z_threshold * self.SCALE_2_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 2
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 3 at 1.4x threshold
                        elif scale_level == 2 and abs(z_score) > entry_z_threshold * self.SCALE_3_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 3
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 4 at 1.6x threshold
                        elif scale_level == 3 and abs(z_score) > entry_z_threshold * self.SCALE_4_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 4
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 5 at 1.8x threshold
                        elif scale_level == 4 and abs(z_score) > entry_z_threshold * self.SCALE_5_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 5
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 6 at 2.0x threshold
                        elif scale_level == 5 and abs(z_score) > entry_z_threshold * self.SCALE_6_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 6
                                pos_info['last_scale_tick'] = self.tick_count
                    
                    # Short position: scale in if z rises further
                    elif direction < 0 and z_score > 0:
                        # Scale level 2
                        if scale_level == 1 and abs(z_score) > entry_z_threshold * self.SCALE_2_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_bid, -qty_to_add))
                                pos_info['scale_level'] = 2
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 3
                        elif scale_level == 2 and abs(z_score) > entry_z_threshold * self.SCALE_3_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_bid, -qty_to_add))
                                pos_info['scale_level'] = 3
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 4
                        elif scale_level == 3 and abs(z_score) > entry_z_threshold * self.SCALE_4_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_bid, -qty_to_add))
                                pos_info['scale_level'] = 4
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 5
                        elif scale_level == 4 and abs(z_score) > entry_z_threshold * self.SCALE_5_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_bid, -qty_to_add))
                                pos_info['scale_level'] = 5
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 6
                        elif scale_level == 5 and abs(z_score) > entry_z_threshold * self.SCALE_6_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_bid, -qty_to_add))
                                pos_info['scale_level'] = 6
                                pos_info['last_scale_tick'] = self.tick_count
                
                continue  # Don't start new position if already in one
            
            # ===================
            # ENTRY LOGIC - PERCENTILE THRESHOLD + TURNING POINT
            # ===================
            
            # Skip if in cooldown
            in_cooldown = self.tick_count < self.cooldown_until.get(product, 0)
            if in_cooldown:
                continue
            
            # Skip if spread too wide
            if not tight_spread:
                continue
            
            # Only enter if flat
            if current_pos != 0:
                continue
            
            # Check for entry signals: |z| > entry_z AND turning point
            if abs(z_score) > thresholds['entry_z']:
                # Check turning point confirmation
                is_turning = self._detect_turning_point(product, z_score)
                
                if is_turning:
                    qty = min(self.INITIAL_POSITION_SIZE, self.MAX_POSITION_PER_STOCK)
                    
                    # Z-score highly positive → SELL
                    if z_score > thresholds['entry_z']:
                        orders.append(Order(product, best_bid, -qty))
                        self.positions_state[product] = {
                            'entry_tick': self.tick_count,
                            'entry_z': z_score,
                            'direction': -1,
                            'entry_price': best_bid,
                            'total_quantity': -qty,
                            'scale_level': 1,
                            'last_scale_tick': self.tick_count
                        }
                    
                    # Z-score highly negative → BUY
                    elif z_score < -thresholds['entry_z']:
                        orders.append(Order(product, best_ask, qty))
                        self.positions_state[product] = {
                            'entry_tick': self.tick_count,
                            'entry_z': z_score,
                            'direction': 1,
                            'entry_price': best_ask,
                            'total_quantity': qty,
                            'scale_level': 1,
                            'last_scale_tick': self.tick_count
                        }
        
        return orders
