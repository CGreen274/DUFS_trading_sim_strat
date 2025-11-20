from datamodel import *
import numpy as np

class Trader:
    def __init__(self):
        # RSI parameters
        self.RSI_PERIOD = 28
        self.RSI_OVERSOLD = 18
        self.RSI_OVERBOUGHT = 82
        
        # Position management
        self.BASE_QTY = 4
        self.MAX_POSITION = 12  # Single clip per stock
        self.MIN_HOLD_TICKS = 6
        self.MAX_HOLD_TICKS = 40
        self.COOLDOWN_TICKS = 5
        self.NEUTRAL_LOWER = 47
        self.NEUTRAL_UPPER = 53
        self.SPREAD_THRESHOLD = 2
        
        # Price history for each product
        self.price_history = {}
        self.position_entry_tick = {}
        self.cooldown_until = {}
        self.tick_count = 0
        
    def _calculate_rsi(self, prices):
        """Calculate RSI from price history."""
        if len(prices) < self.RSI_PERIOD + 1:
            return None
        
        # Get recent prices
        recent = prices[-(self.RSI_PERIOD + 1):]
        
        # Calculate price changes
        deltas = np.diff(recent)
        
        # Separate gains and losses
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        # Calculate average gain and loss
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        
        # Avoid division by zero
        if avg_loss == 0:
            return 100
        
        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def run(self, state):
        orders = []
        self.tick_count += 1
        
        for product in state.products:
            # Get orderbook
            ob = state.orderbook.get(product)
            if not ob or not ob["BUY"] or not ob["SELL"]:
                continue
            
            # Get prices
            best_bid = max(ob["BUY"].keys())
            best_ask = min(ob["SELL"].keys())
            mid_price = (best_bid + best_ask) / 2.0
            
            # Track price history
            if product not in self.price_history:
                self.price_history[product] = []
            self.price_history[product].append(mid_price)
            
            # Need enough history for RSI
            if len(self.price_history[product]) < self.RSI_PERIOD + 1:
                continue
            
            # Calculate RSI
            rsi = self._calculate_rsi(self.price_history[product])
            if rsi is None:
                continue
            
            # Get current position
            current_pos = state.positions.get(product, 0)
            entry_tick = self.position_entry_tick.get(product)
            held_ticks = self.tick_count - entry_tick if entry_tick is not None else 0
            in_cooldown = self.tick_count < self.cooldown_until.get(product, 0)
            
            # Check spread
            spread = best_ask - best_bid
            tight_spread = spread <= self.SPREAD_THRESHOLD
            
            # Exit logic prioritised to prevent churn once flat
            can_exit = current_pos != 0 and (entry_tick is None or held_ticks >= self.MIN_HOLD_TICKS)
            neutral_exit = can_exit and self.NEUTRAL_LOWER <= rsi <= self.NEUTRAL_UPPER
            timed_exit = current_pos != 0 and entry_tick is not None and held_ticks >= self.MAX_HOLD_TICKS
            if neutral_exit or timed_exit:
                exit_qty = min(self.BASE_QTY, abs(current_pos))
                if current_pos > 0:
                    orders.append(Order(product, best_bid, -exit_qty))
                    new_pos = current_pos - exit_qty
                else:
                    orders.append(Order(product, best_ask, exit_qty))
                    new_pos = current_pos + exit_qty
                if new_pos == 0:
                    self.position_entry_tick.pop(product, None)
                    self.cooldown_until[product] = self.tick_count + self.COOLDOWN_TICKS
                continue
            
            # Skip new entries while in cooldown or if spread is wide
            if in_cooldown or not tight_spread:
                continue
            
            # Trading logic
            # Only enter new trades when flat to limit churn
            if current_pos == 0:
                # RSI oversold: look to buy
                if rsi <= self.RSI_OVERSOLD:
                    qty = min(self.BASE_QTY, self.MAX_POSITION)
                    if qty > 0:
                        orders.append(Order(product, best_ask, qty))
                        self.position_entry_tick[product] = self.tick_count
                # RSI overbought: look to sell
                elif rsi >= self.RSI_OVERBOUGHT:
                    qty = min(self.BASE_QTY, self.MAX_POSITION)
                    if qty > 0:
                        orders.append(Order(product, best_bid, -qty))
                        self.position_entry_tick[product] = self.tick_count
        
        return orders
