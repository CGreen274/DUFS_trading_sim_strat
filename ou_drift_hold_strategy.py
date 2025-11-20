"""
OU Drift Mean Reversion Strategy - HOLD UNTIL OPPOSITE SIGNAL
==============================================================

Alternative strategy that holds positions until an OPPOSITE signal appears,
rather than exiting when price reverts to mean.

Strategy Logic:
1. Enter LONG when z-score < -entry_threshold (price below drift mean)
2. Enter SHORT when z-score > +entry_threshold (price above drift mean)
3. EXIT LONG only when we get a SHORT signal (price now above +entry_threshold)
4. EXIT SHORT only when we get a LONG signal (price now below -entry_threshold)
5. This lets positions "ride the wave" through mean reversion and beyond

Key difference from standard strategy:
- Standard: Exit at mean (z ~ 0) → captures reversion only
- This: Hold through mean → captures full swing from extreme to extreme
"""

from datamodel import *
from ou_drift_params import OU_DRIFT_PARAMS
from ou_stock_params import STOCK_PARAMS
from typing import Dict, Optional


class Trader:
    def __init__(self):
        # ========== ADJUSTABLE PARAMETERS ==========
        
        # Buy-and-Hold Stocks (no active trading)
        self.BUY_AND_HOLD_STOCKS = {'CASTLE_STOCKS'}  # Just hold until maturity
        self.buy_and_hold_executed = set()  # Track which we've bought
        
        # Stock-Specific Thresholds
        self.USE_STOCK_SPECIFIC = True    # Use tailored thresholds per stock
        
        # Global Entry Thresholds (used only if USE_STOCK_SPECIFIC = False)
        self.GLOBAL_ENTRY_Z = 2.5         # Enter when |z-score| > this
        self.GLOBAL_MIN_HOLD = 8          # Minimum hold period (ticks)
        self.GLOBAL_MAX_HOLD = 150        # Maximum hold period (ticks)
        
        # Position Management - Scaling Strategy
        self.SCALE_IN_ENABLED = True      # Enable scaling into positions
        self.INITIAL_POSITION_SIZE = 5    # Initial entry size
        self.SCALE_SIZE = 5               # Additional size per scale-in
        self.MAX_POSITION_PER_STOCK = 30  # Maximum total position (increased from 8)
        
        # Scaling Thresholds (more levels for larger position)
        self.SCALE_2_MULTIPLIER = 1.2     # Add more at 1.2x entry threshold
        self.SCALE_3_MULTIPLIER = 1.4     # Add more at 1.4x entry threshold
        self.SCALE_4_MULTIPLIER = 1.6     # Add more at 1.6x entry threshold
        self.SCALE_5_MULTIPLIER = 1.8     # Add more at 1.8x entry threshold
        self.SCALE_6_MULTIPLIER = 2.0     # Add more at 2.0x entry threshold

        # Inverted (persistence-based) scaling: accumulate position over time if extreme persists
        self.INVERTED_SCALING_ENABLED = False  # Set True to use persistence schedule instead of deeper extremes
        # Number of consecutive ticks beyond entry threshold required to add each additional tranche
        # Mapping: after entry (scale_level 1) wait PERSISTENCE_SCHEDULE[0] ticks to add tranche 2, etc.
        self.PERSISTENCE_SCHEDULE = [3, 6, 9, 12, 15]  # Five waits for moving from level 1->2->...->6
        
        # Risk Controls
        self.MAX_SPREAD_TICKS = 2         # Skip trades if spread > this
        self.SCALE_COOLDOWN_TICKS = 3     # Wait between scale-ins
        self.EXIT_COOLDOWN_TICKS = 5      # Wait after full exit before re-entry
        
        # Adverse Movement Stop (still need some protection)
        self.ADVERSE_STOP_SIGMA = 2.0     # Exit if z-score moves this much against us
        
        # ===========================================
        
        # State tracking
        self.tick_count = 0
        self.positions_state: Dict[str, Dict] = {}
        # positions_state[product] = {
        #     'entry_tick': int,
        #     'entry_z': float,
        #     'direction': 1 or -1,  (1=long, -1=short)
        #     'entry_price': float,
        #     'total_quantity': int,
        #     'scale_level': int,
        #     'last_scale_tick': int
        # }
        self.cooldown_until: Dict[str, int] = {}

        # Debug / Diagnostics configuration
        self.DEBUG_WINDOW = (600, 750)  # (start_tick, end_tick) inclusive range to capture detailed metrics
        self.debug_records: list = []
        self.DEBUG_ENABLED = True  # Set False to disable logging without removing code
        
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
    
    def _get_thresholds(self, product: str) -> Dict[str, float]:
        """Get entry/exit thresholds and hold periods for a specific product."""
        if self.USE_STOCK_SPECIFIC and product in STOCK_PARAMS:
            params = STOCK_PARAMS[product]
            return {
                'entry_z': params['entry_z'],
                'min_hold_ticks': params['min_hold_ticks'],
                'max_hold_ticks': params['max_hold_ticks']
            }
        else:
            return {
                'entry_z': self.GLOBAL_ENTRY_Z,
                'min_hold_ticks': self.GLOBAL_MIN_HOLD,
                'max_hold_ticks': self.GLOBAL_MAX_HOLD
            }
    
    def run(self, state: State) -> List[Order]:
        orders = []
        self.tick_count += 1
        
        for product in state.products:
            # Buy-and-Hold Logic for CASTLE
            if product in self.BUY_AND_HOLD_STOCKS:
                if product not in self.buy_and_hold_executed:
                    # Buy initial position at market on first tick
                    ob = state.orderbook.get(product)
                    if ob and ob["SELL"]:
                        best_ask = min(ob["SELL"].keys())
                        # Buy max position immediately
                        orders.append(Order(product, best_ask, self.MAX_POSITION_PER_STOCK))
                        self.buy_and_hold_executed.add(product)
                # Skip any further trading logic for this stock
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
            # EXIT LOGIC - OPPOSITE SIGNAL ONLY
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
                elif force_exit:
                    should_exit = True
                    exit_reason = "time_stop"
                
                # Adverse movement stop (risk management)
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
            # SCALE-IN LOGIC (up to 6 levels to reach max position of 30)
            # ===================
            if self.SCALE_IN_ENABLED and has_position and current_pos != 0:
                pos_info = self.positions_state[product]
                scale_level = pos_info.get('scale_level', 1)
                last_scale_tick = pos_info.get('last_scale_tick', pos_info['entry_tick'])
                direction = pos_info['direction']
                # Track persistence of extreme condition
                prev_persist = pos_info.get('persist_ticks', 0)
                still_extreme = (direction > 0 and z_score < -thresholds['entry_z']) or (direction < 0 and z_score > thresholds['entry_z'])
                if still_extreme:
                    pos_info['persist_ticks'] = prev_persist + 1
                else:
                    pos_info['persist_ticks'] = 0
                
                ticks_since_scale = self.tick_count - last_scale_tick
                can_scale = ticks_since_scale >= self.SCALE_COOLDOWN_TICKS
                can_add_more = abs(current_pos) < self.MAX_POSITION_PER_STOCK
                
                if can_scale and can_add_more and tight_spread:
                    if self.INVERTED_SCALING_ENABLED:
                        # Persistence-based scaling: add next tranche if extreme persists long enough
                        persist_ticks = pos_info.get('persist_ticks', 0)
                        if scale_level <= 6:
                            required = self.PERSISTENCE_SCHEDULE[scale_level - 1] if scale_level - 1 < len(self.PERSISTENCE_SCHEDULE) else 999999
                        else:
                            required = 999999
                        if persist_ticks >= required:
                            qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - abs(current_pos))
                            if qty_to_add > 0:
                                if direction > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                                else:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                                pos_info['scale_level'] = scale_level + 1
                                pos_info['last_scale_tick'] = self.tick_count
                                pos_info['persist_ticks'] = 0  # reset after scaling
                    else:
                        entry_z_threshold = thresholds['entry_z']
                        # Original deeper-extreme scaling logic retained if inverted disabled
                        if direction > 0 and z_score < 0:
                            if scale_level == 1 and abs(z_score) > entry_z_threshold * self.SCALE_2_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['scale_level'] = 2
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                            elif scale_level == 2 and abs(z_score) > entry_z_threshold * self.SCALE_3_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['scale_level'] = 3
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                            elif scale_level == 3 and abs(z_score) > entry_z_threshold * self.SCALE_4_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['scale_level'] = 4
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                            elif scale_level == 4 and abs(z_score) > entry_z_threshold * self.SCALE_5_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['scale_level'] = 5
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                            elif scale_level == 5 and abs(z_score) > entry_z_threshold * self.SCALE_6_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK - current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_ask, qty_to_add))
                                    pos_info['scale_level'] = 6
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) + qty_to_add
                        elif direction < 0 and z_score > 0:
                            if scale_level == 1 and abs(z_score) > entry_z_threshold * self.SCALE_2_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['scale_level'] = 2
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                            elif scale_level == 2 and abs(z_score) > entry_z_threshold * self.SCALE_3_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['scale_level'] = 3
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                            elif scale_level == 3 and abs(z_score) > entry_z_threshold * self.SCALE_4_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['scale_level'] = 4
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                            elif scale_level == 4 and abs(z_score) > entry_z_threshold * self.SCALE_5_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['scale_level'] = 5
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                            elif scale_level == 5 and abs(z_score) > entry_z_threshold * self.SCALE_6_MULTIPLIER:
                                qty_to_add = min(self.SCALE_SIZE, self.MAX_POSITION_PER_STOCK + current_pos)
                                if qty_to_add > 0:
                                    orders.append(Order(product, best_bid, -qty_to_add))
                                    pos_info['scale_level'] = 6
                                    pos_info['last_scale_tick'] = self.tick_count
                                    pos_info['total_quantity'] = pos_info.get('total_quantity', current_pos) - qty_to_add
                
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
            
            # Check for entry signals
            if abs(z_score) > thresholds['entry_z']:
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

            # ===================
            # DEBUG METRICS COLLECTION
            # ===================
            if self.DEBUG_ENABLED and self.DEBUG_WINDOW[0] <= self.tick_count <= self.DEBUG_WINDOW[1]:
                # Compute unrealized PnL approximation using positions_state (captures same-tick entries/scales)
                if product in self.positions_state:
                    pos_info = self.positions_state[product]
                    direction = pos_info['direction']
                    qty = abs(pos_info.get('total_quantity', state.positions.get(product, 0)))
                    entry_price = pos_info['entry_price']
                    if direction > 0:
                        unrealized = (mid_price - entry_price) * qty
                    elif direction < 0:
                        unrealized = (entry_price - mid_price) * qty
                    else:
                        unrealized = 0.0
                    ticks_held = self.tick_count - pos_info['entry_tick']
                    entry_z = pos_info['entry_z']
                else:
                    unrealized = 0.0
                    qty = 0
                    direction = 0
                    ticks_held = 0
                    entry_z = 0.0
                self.debug_records.append({
                    'tick': self.tick_count,
                    'product': product,
                    'mid_price': mid_price,
                    'spread': spread,
                    'z_score': z_score,
                    'entry_z': entry_z,
                    'position_qty': qty,
                    'direction': direction,
                    'ticks_held': ticks_held,
                    'unrealized_pnl': unrealized
                })

        # Flush debug records to CSV at end of window
        if self.DEBUG_ENABLED and self.tick_count == self.DEBUG_WINDOW[1] and self.debug_records:
            try:
                import csv
                with open('debug_metrics_window_{}_{}.csv'.format(*self.DEBUG_WINDOW), 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(self.debug_records[0].keys()))
                    writer.writeheader()
                    writer.writerows(self.debug_records)
            except Exception as e:
                pass  # Silent fail for diagnostics file
        
        return orders
