from datamodel import *
import numpy as np

class Trader:
    def __init__(self):
        # Parameters
        self.PAIR_A = 'JOHNS_STOCKS'
        self.PAIR_B = 'CUTHS_STOCKS'
        self.ROLL = 120
        self.BASE_QTY = 2
        self.MIN_HOLD = 3
        self.COOLDOWN = 3
        
        # Reversion-based entry: enter when expected reversion > costs
        self.REVERSION_BUFFER = 3.0  # Increased: need 3× spread cost in expected profit
        self.EXIT_THRESHOLD = 0.3    # Tighter exit to lock in gains quickly
        
        # Spread filtering: only trade when spreads are tight
        self.MAX_SPREAD_A = 2        # Don't trade if JOHNS spread > 2
        self.MAX_SPREAD_B = 2        # Don't trade if CUTHS spread > 2
        
        # Passive order placement (earn spread instead of crossing it)
        self.USE_PASSIVE_ORDERS = False  # Disable for now - matching engine doesn't support resting orders
        self.SPREAD_CAPTURE = 0.3        # Aim to capture this fraction of the spread
        
        # State tracking
        self.state = 'flat'  # 'long', 'short', 'flat'
        self.entry_z = None
        self.entry_tick = None
        self.last_exit_tick = -10
        self.tick_count = 0
        
        # Price history for calibration and signals
        self.a_prices = []
        self.b_prices = []
        self.spread_history = []
        
        # Calibrated hedge (computed once we have enough data)
        self.beta = None
        self.alpha = None
        self.calibrated = False
        
    def _get_mid_price(self, orderbook):
        """Extract mid price from orderbook."""
        if not orderbook["BUY"] or not orderbook["SELL"]:
            return None
        best_bid = max(orderbook["BUY"].keys())
        best_ask = min(orderbook["SELL"].keys())
        return (best_bid + best_ask) / 2.0
    
    def _calibrate_hedge(self):
        """OLS on levels: A ≈ beta * B + alpha."""
        if len(self.a_prices) < self.ROLL:
            return False
        
        a = np.array(self.a_prices)
        b = np.array(self.b_prices)
        
        # OLS
        X = np.vstack([b, np.ones(len(b))]).T
        result = np.linalg.lstsq(X, a, rcond=None)
        self.beta, self.alpha = result[0]
        self.calibrated = True
        return True
    
    def _compute_residual_z(self):
        """Compute rolling z-score of residual S = A - (beta*B + alpha)."""
        if not self.calibrated or len(self.spread_history) < self.ROLL // 2:
            return None
        
        recent = self.spread_history[-self.ROLL:]
        mu = np.mean(recent)
        sigma = np.std(recent)
        
        if sigma < 1e-6:
            return None
        
        current_s = self.spread_history[-1]
        z = (current_s - mu) / sigma
        return z
    
    def run(self, state):
        orders = []
        self.tick_count += 1
        
        # Get mid prices
        ob_a = state.orderbook.get(self.PAIR_A)
        ob_b = state.orderbook.get(self.PAIR_B)
        
        if not ob_a or not ob_b:
            return orders
        
        a_mid = self._get_mid_price(ob_a)
        b_mid = self._get_mid_price(ob_b)
        
        if a_mid is None or b_mid is None:
            return orders
        
        # Track prices
        self.a_prices.append(a_mid)
        self.b_prices.append(b_mid)
        
        # Calibrate hedge once we have enough data
        if not self.calibrated and len(self.a_prices) >= self.ROLL:
            self._calibrate_hedge()
        
        # Compute residual spread
        if self.calibrated:
            residual = a_mid - (self.beta * b_mid + self.alpha)
            self.spread_history.append(residual)
        else:
            return orders
        
        # Compute z-score
        z = self._compute_residual_z()
        if z is None:
            return orders
        
        # Get current positions
        pos_a = state.positions.get(self.PAIR_A, 0)
        pos_b = state.positions.get(self.PAIR_B, 0)
        
        # Get best prices for execution
        best_bid_a = max(ob_a["BUY"].keys())
        best_ask_a = min(ob_a["SELL"].keys())
        best_bid_b = max(ob_b["BUY"].keys())
        best_ask_b = min(ob_b["SELL"].keys())
        
        # Cooldown enforcement
        can_enter = self.tick_count - self.last_exit_tick > self.COOLDOWN
        
        # Calculate spreads and expected reversion
        spread_a = best_ask_a - best_bid_a
        spread_b = best_ask_b - best_bid_b
        qtyB_estimate = max(1, int(round(abs(self.beta) * self.BASE_QTY)))
        round_trip_cost = (spread_a * self.BASE_QTY + spread_b * qtyB_estimate) / 2.0
        
        # Compute rolling mean (expected reversion target)
        if len(self.spread_history) >= self.ROLL // 2:
            recent = self.spread_history[-self.ROLL:]
            mu = np.mean(recent)
            sigma = np.std(recent)
        else:
            return orders
        
        # Expected reversion = distance from current residual to mean
        expected_reversion = abs(residual - mu)
        
        # Spread filtering: only trade when spreads are reasonable
        spread_too_wide = (spread_a > self.MAX_SPREAD_A or spread_b > self.MAX_SPREAD_B)
        
        # Entry criterion: expected reversion > spread cost × buffer
        entry_threshold = round_trip_cost * self.REVERSION_BUFFER
        should_enter = expected_reversion > entry_threshold and not spread_too_wide
        
        if self.state == 'flat':
            # Entry logic based on reversion vs cost
            if can_enter and should_enter and residual > mu:
                # Short residual: expect it to fall back to mean
                qtyA = self.BASE_QTY
                qtyB = max(1, int(round(abs(self.beta) * self.BASE_QTY)))
                
                if self.USE_PASSIVE_ORDERS:
                    # Place passive orders to earn spread
                    # Sell A: place inside the spread (below ask, above bid)
                    sell_price_a = int(best_ask_a - self.SPREAD_CAPTURE * spread_a)
                    # For B leg: depends on beta sign
                    if self.beta < 0:
                        # Sell B: place inside spread
                        sell_price_b = int(best_ask_b - self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_A, sell_price_a, -qtyA))
                        orders.append(Order(self.PAIR_B, sell_price_b, -qtyB))
                    else:
                        # Buy B: place inside spread
                        buy_price_b = int(best_bid_b + self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_A, sell_price_a, -qtyA))
                        orders.append(Order(self.PAIR_B, buy_price_b, qtyB))
                else:
                    # Aggressive crossing (original logic)
                    if self.beta < 0:
                        orders.append(Order(self.PAIR_A, best_bid_a, -qtyA))
                        orders.append(Order(self.PAIR_B, best_bid_b, -qtyB))
                    else:
                        orders.append(Order(self.PAIR_A, best_bid_a, -qtyA))
                        orders.append(Order(self.PAIR_B, best_ask_b, qtyB))
                
                self.state = 'short'
                self.entry_z = expected_reversion
                self.entry_tick = self.tick_count
                
            elif can_enter and should_enter and residual < mu:
                # Long residual: expect it to rise back to mean
                qtyA = self.BASE_QTY
                qtyB = max(1, int(round(abs(self.beta) * self.BASE_QTY)))
                
                if self.USE_PASSIVE_ORDERS:
                    # Place passive orders to earn spread
                    # Buy A: place inside the spread (above bid, below ask)
                    buy_price_a = int(best_bid_a + self.SPREAD_CAPTURE * spread_a)
                    if self.beta < 0:
                        # Buy B: place inside spread
                        buy_price_b = int(best_bid_b + self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_A, buy_price_a, qtyA))
                        orders.append(Order(self.PAIR_B, buy_price_b, qtyB))
                    else:
                        # Sell B: place inside spread
                        sell_price_b = int(best_ask_b - self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_A, buy_price_a, qtyA))
                        orders.append(Order(self.PAIR_B, sell_price_b, -qtyB))
                else:
                    # Aggressive crossing (original logic)
                    if self.beta < 0:
                        orders.append(Order(self.PAIR_A, best_ask_a, qtyA))
                        orders.append(Order(self.PAIR_B, best_ask_b, qtyB))
                    else:
                        orders.append(Order(self.PAIR_A, best_ask_a, qtyA))
                        orders.append(Order(self.PAIR_B, best_bid_b, -qtyB))
                
                self.state = 'long'
                self.entry_z = expected_reversion
                self.entry_tick = self.tick_count
        
        elif self.state == 'short':
            # Exit when residual reverts close to mean
            held = self.tick_count - self.entry_tick if self.entry_tick else 0
            if held >= self.MIN_HOLD and abs(residual - mu) < self.EXIT_THRESHOLD * sigma:
                # Flatten - cover shorts with passive orders if possible
                if self.USE_PASSIVE_ORDERS:
                    # Try to exit passively (earn spread on exit too)
                    if pos_a < 0:
                        # Cover short A: buy inside spread
                        buy_price_a = int(best_bid_a + self.SPREAD_CAPTURE * spread_a)
                        orders.append(Order(self.PAIR_A, buy_price_a, -pos_a))
                    if pos_b < 0:
                        # Cover short B: buy inside spread
                        buy_price_b = int(best_bid_b + self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_B, buy_price_b, -pos_b))
                else:
                    # Aggressive exit
                    if pos_a < 0:
                        orders.append(Order(self.PAIR_A, best_ask_a, -pos_a))
                    if pos_b < 0:
                        orders.append(Order(self.PAIR_B, best_ask_b, -pos_b))
                
                self.state = 'flat'
                self.last_exit_tick = self.tick_count
                self.entry_z = None
                self.entry_tick = None
        
        elif self.state == 'long':
            # Exit when residual reverts close to mean
            held = self.tick_count - self.entry_tick if self.entry_tick else 0
            if held >= self.MIN_HOLD and abs(residual - mu) < self.EXIT_THRESHOLD * sigma:
                # Flatten - close longs with passive orders if possible
                if self.USE_PASSIVE_ORDERS:
                    # Try to exit passively (earn spread on exit too)
                    if pos_a > 0:
                        # Sell A: place inside spread
                        sell_price_a = int(best_ask_a - self.SPREAD_CAPTURE * spread_a)
                        orders.append(Order(self.PAIR_A, sell_price_a, -pos_a))
                    if pos_b > 0:
                        # Sell B: place inside spread
                        sell_price_b = int(best_ask_b - self.SPREAD_CAPTURE * spread_b)
                        orders.append(Order(self.PAIR_B, sell_price_b, -pos_b))
                else:
                    # Aggressive exit
                    if pos_a > 0:
                        orders.append(Order(self.PAIR_A, best_bid_a, -pos_a))
                    if pos_b > 0:
                        orders.append(Order(self.PAIR_B, best_bid_b, -pos_b))
                
                self.state = 'flat'
                self.last_exit_tick = self.tick_count
                self.entry_z = None
                self.entry_tick = None
        
        return orders
