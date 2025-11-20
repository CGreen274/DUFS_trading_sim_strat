"""
OU Drift Mean Reversion Strategy with Stock-Specific Parameters
================================================================

Trades individual stocks based on deviations from their drift-adjusted equilibrium,
using tailored thresholds for each stock's unique characteristics.

Strategy Logic:
1. Track drift-adjusted mean for each stock: θ(t) = θ₀ + μ·t
2. Calculate deviation: residual = price - θ(t)
3. Standardize: z-score = residual / σ
4. Enter when |z-score| exceeds stock-specific threshold
5. Exit when |z-score| reverts below stock-specific exit threshold
6. Apply stock-specific hold periods and cooldown to reduce churn

Key advantage: Exploits mean reversion while respecting underlying trend and
each stock's unique speed of reversion and spread costs.
"""

from datamodel import *
from ou_drift_params import OU_DRIFT_PARAMS
from ou_stock_params import STOCK_PARAMS
from typing import Dict, Optional


class Trader:
    def __init__(self):
        # ========== ADJUSTABLE PARAMETERS ==========
        
        # Stock-Specific Thresholds (set USE_STOCK_SPECIFIC = False to use global defaults)
        self.USE_STOCK_SPECIFIC = True    # Use tailored thresholds per stock
        
        # Global Entry/Exit Thresholds (used only if USE_STOCK_SPECIFIC = False)
        self.GLOBAL_ENTRY_Z = 2.5         # Enter when |z-score| > this
        self.GLOBAL_EXIT_Z = 0.5          # Exit when |z-score| < this
        self.GLOBAL_MIN_HOLD = 8          # Minimum hold period (ticks)
        self.GLOBAL_MAX_HOLD = 100        # Maximum hold period (ticks)
        
        # Position Management - Scaling Strategy
        self.SCALE_IN_ENABLED = True      # Enable scaling into positions as deviation increases
        self.INITIAL_POSITION_SIZE = 2    # Initial entry size (small)
        self.SCALE_SIZE = 2               # Additional size per scale-in
        self.MAX_POSITION_PER_STOCK = 8   # Maximum total position across all entries
        
        # Scaling Thresholds (multiples of entry_z)
        self.SCALE_2_MULTIPLIER = 1.3     # Add more at 1.3x entry threshold
        self.SCALE_3_MULTIPLIER = 1.6     # Add more at 1.6x entry threshold
        
        # Risk Controls
        self.MAX_SPREAD_TICKS = 2         # Skip trades if spread > this (execution cost control)
        self.SCALE_COOLDOWN_TICKS = 3     # Wait between scale-ins to get better prices
        self.EXIT_COOLDOWN_TICKS = 5      # Wait after full exit before re-entry
        
        # Adverse Movement Stop
        self.ADVERSE_STOP_SIGMA = 1.5     # Exit if z-score moves this much against us
        
        # ===========================================
        
        # State tracking
        self.tick_count = 0
        self.positions_state: Dict[str, Dict] = {}
        # positions_state[product] = {
        #     'entry_tick': int,
        #     'entry_z': float,
        #     'direction': 1 or -1,
        #     'entry_price': float,
        #     'total_quantity': int,
        #     'scale_level': int (1, 2, or 3),
        #     'last_scale_tick': int
        # }
        self.cooldown_until: Dict[str, int] = {}
        
    def _calculate_drift_adjusted_mean(self, product: str, current_tick: int) -> float:
        """
        Calculate the drift-adjusted equilibrium level: θ(t) = θ₀ + μ·t
        
        Args:
            product: Stock name
            current_tick: Current timestamp
            
        Returns:
            Expected equilibrium price at this time
        """
        params = OU_DRIFT_PARAMS[product]
        theta_t = params['trend_intercept'] + params['mu'] * current_tick
        return theta_t
    
    def _calculate_z_score(self, product: str, current_price: float, current_tick: int) -> float:
        """
        Calculate standardized deviation from drift-adjusted mean.
        
        Args:
            product: Stock name
            current_price: Current mid price
            current_tick: Current timestamp
            
        Returns:
            z-score (positive = above equilibrium, negative = below)
        """
        params = OU_DRIFT_PARAMS[product]
        
        # Calculate drift-adjusted equilibrium
        theta_t = self._calculate_drift_adjusted_mean(product, current_tick)
        
        # Calculate residual (deviation)
        residual = current_price - theta_t
        
        # Standardize by volatility
        z_score = residual / params['sigma']
        
        return z_score
    
    def _check_adverse_stop(self, product: str, current_z: float) -> bool:
        """
        Check if position has moved adversely beyond stop threshold.
        
        For long positions: we entered when z < -ENTRY_THRESHOLD (price too low)
            Adverse = z moves even more negative (price drops further)
        For short positions: we entered when z > +ENTRY_THRESHOLD (price too high)
            Adverse = z moves even more positive (price rises further)
        
        Args:
            product: Stock name
            current_z: Current z-score
            
        Returns:
            True if should exit due to adverse move
        """
        if product not in self.positions_state:
            return False
        
        pos_info = self.positions_state[product]
        entry_z = pos_info['entry_z']
        direction = pos_info['direction']
        
        # Long position (bought when z was negative)
        if direction > 0:
            # Adverse = z drops even more (price keeps falling)
            if current_z < entry_z - self.ADVERSE_STOP_SIGMA:
                return True
        
        # Short position (sold when z was positive)
        elif direction < 0:
            # Adverse = z rises even more (price keeps rising)
            if current_z > entry_z + self.ADVERSE_STOP_SIGMA:
                return True
        
        return False
    
    def _get_thresholds(self, product: str) -> Dict[str, float]:
        """
        Get entry/exit thresholds and hold periods for a specific product.
        
        Returns dict with keys: entry_z, exit_z, min_hold_ticks, max_hold_ticks
        """
        if self.USE_STOCK_SPECIFIC and product in STOCK_PARAMS:
            params = STOCK_PARAMS[product]
            return {
                'entry_z': params['entry_z'],
                'exit_z': params['exit_z'],
                'min_hold_ticks': params['min_hold_ticks'],
                'max_hold_ticks': params['max_hold_ticks']
            }
        else:
            # Use global defaults
            return {
                'entry_z': self.GLOBAL_ENTRY_Z,
                'exit_z': self.GLOBAL_EXIT_Z,
                'min_hold_ticks': self.GLOBAL_MIN_HOLD,
                'max_hold_ticks': self.GLOBAL_MAX_HOLD
            }
    
    def run(self, state: State) -> List[Order]:
        orders = []
        self.tick_count += 1
        
        for product in state.products:
            # Skip if no OU parameters for this product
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
            
            # Get stock-specific thresholds
            thresholds = self._get_thresholds(product)
            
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
            # EXIT LOGIC
            # ===================
            if has_position and current_pos != 0:
                should_exit = False
                exit_reason = ""
                
                # Normal mean reversion exit
                if can_exit and abs(z_score) < thresholds['exit_z']:
                    should_exit = True
                    exit_reason = "reversion"
                
                # Time stop
                elif force_exit:
                    should_exit = True
                    exit_reason = "time_stop"
                
                # Adverse movement stop
                elif can_exit and adverse_stop:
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
            # SCALE-IN LOGIC (if enabled and already have position)
            # ===================
            if self.SCALE_IN_ENABLED and has_position and current_pos != 0:
                pos_info = self.positions_state[product]
                scale_level = pos_info.get('scale_level', 1)
                last_scale_tick = pos_info.get('last_scale_tick', pos_info['entry_tick'])
                direction = pos_info['direction']
                
                # Check if enough time has passed since last scale
                ticks_since_scale = self.tick_count - last_scale_tick
                can_scale = ticks_since_scale >= self.SCALE_COOLDOWN_TICKS
                
                # Check if we have room for more position
                can_add_more = abs(current_pos) < self.MAX_POSITION_PER_STOCK
                
                if can_scale and can_add_more and tight_spread:
                    entry_z_threshold = thresholds['entry_z']
                    
                    # Long position (direction = 1): scale in if z drops further (more negative)
                    if direction > 0 and z_score < 0:
                        # Scale level 2: at 1.3x entry threshold
                        if scale_level == 1 and abs(z_score) > entry_z_threshold * self.SCALE_2_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 2
                                pos_info['last_scale_tick'] = self.tick_count
                        
                        # Scale level 3: at 1.6x entry threshold
                        elif scale_level == 2 and abs(z_score) > entry_z_threshold * self.SCALE_3_MULTIPLIER:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                            if qty_to_add > 0:
                                orders.append(Order(product, best_ask, qty_to_add))
                                pos_info['scale_level'] = 3
                                pos_info['last_scale_tick'] = self.tick_count
                    
                    # Short position (direction = -1): scale in if z rises further (more positive)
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
                
                continue  # Don't start new position if already in one
            
            # ===================
            # ENTRY LOGIC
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
            
            # Check for entry signals using stock-specific threshold
            if abs(z_score) > thresholds['entry_z']:
                qty = min(self.INITIAL_POSITION_SIZE, self.MAX_POSITION_PER_STOCK)
                
                # Z-score is highly positive → price above equilibrium → SELL (expect mean reversion down)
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
                
                # Z-score is highly negative → price below equilibrium → BUY (expect mean reversion up)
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
