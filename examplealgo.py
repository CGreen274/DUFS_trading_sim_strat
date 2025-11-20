from datamodel import *

class Trader:
    def __init__(self):
        self.tick_count = 0
        
    def run(self, state):
        self.tick_count += 1
        orders = []
        
        # Simple market making strategy
        for product in state.products:
            # Get orderbook
            listings = Listing(state.orderbook[product], product)
            best_bid = list(listings.buy_orders.keys())[0]
            best_ask = list(listings.sell_orders.keys())[0]
            
            # Calculate mid-price
            mid_price = (best_bid + best_ask) / 2
            
            # Check current position
            current_pos = state.positions.get(product, 0)
            
            # Simple logic: stay near neutral position
            if current_pos < 5:
                # Place a small buy order
                orders.append(Order(product, best_bid, 2))
            elif current_pos > 5:
                # Place a small sell order
                orders.append(Order(product, best_ask, -2))
        
        return orders
