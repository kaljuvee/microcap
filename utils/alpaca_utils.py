"""Alpaca paper trading utilities for the microcap trading system."""

import os
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import pandas as pd

try:
    import alpaca_trade_api as tradeapi
    from alpaca_trade_api.rest import APIError
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    tradeapi = None
    APIError = Exception

logger = logging.getLogger(__name__)


class AlpacaTradingClient:
    """Alpaca paper trading client for microcap trading system."""
    
    def __init__(self, api_key: Optional[str] = None, secret_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        Initialize Alpaca trading client.
        
        Args:
            api_key: Alpaca API key (defaults to environment variable)
            secret_key: Alpaca secret key (defaults to environment variable)
            base_url: Alpaca base URL (defaults to paper trading)
        """
        if not ALPACA_AVAILABLE:
            raise ImportError("alpaca-trade-api is required but not installed. Run: pip install alpaca-trade-api")
        
        self.api_key = api_key or os.getenv('ALPACA_PAPER_API_KEY')
        self.secret_key = secret_key or os.getenv('ALPACA_PAPER_SECRET_KEY')
        self.base_url = base_url or os.getenv('ALPACA_BASE_URL', 'https://paper-api.alpaca.markets')
        
        if not self.api_key or not self.secret_key:
            raise ValueError("Alpaca API credentials not found. Set ALPACA_PAPER_API_KEY and ALPACA_PAPER_SECRET_KEY environment variables.")
        
        try:
            self.api = tradeapi.REST(
                key_id=self.api_key,
                secret_key=self.secret_key,
                base_url=self.base_url,
                api_version='v2'
            )
            
            # Test connection
            account = self.api.get_account()
            logger.info(f"Connected to Alpaca account: {account.id}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Alpaca client: {e}")
            raise
    
    def get_account_info(self) -> Dict:
        """Get account information."""
        try:
            account = self.api.get_account()
            
            return {
                'account_id': account.id,
                'status': account.status,
                'currency': account.currency,
                'buying_power': float(account.buying_power),
                'cash': float(account.cash),
                'portfolio_value': float(account.portfolio_value),
                'equity': float(account.equity),
                'last_equity': float(account.last_equity),
                'day_trade_count': int(account.day_trade_count),
                'pattern_day_trader': account.pattern_day_trader,
                'trading_blocked': account.trading_blocked,
                'transfers_blocked': account.transfers_blocked,
                'account_blocked': account.account_blocked
            }
            
        except Exception as e:
            logger.error(f"Error getting account info: {e}")
            return {}
    
    def get_positions(self) -> List[Dict]:
        """Get current positions."""
        try:
            positions = self.api.list_positions()
            
            position_list = []
            for position in positions:
                pos_dict = {
                    'symbol': position.symbol,
                    'qty': float(position.qty),
                    'side': position.side,
                    'market_value': float(position.market_value),
                    'cost_basis': float(position.cost_basis),
                    'unrealized_pl': float(position.unrealized_pl),
                    'unrealized_plpc': float(position.unrealized_plpc),
                    'avg_entry_price': float(position.avg_entry_price),
                    'current_price': float(position.current_price)
                }
                position_list.append(pos_dict)
            
            return position_list
            
        except Exception as e:
            logger.error(f"Error getting positions: {e}")
            return []
    
    def place_order(
        self,
        symbol: str,
        qty: Union[int, float],
        side: str,
        order_type: str = 'market',
        time_in_force: str = 'day',
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None
    ) -> Optional[Dict]:
        """
        Place an order.
        
        Args:
            symbol: Stock symbol
            qty: Quantity to trade
            side: 'buy' or 'sell'
            order_type: 'market', 'limit', 'stop', 'stop_limit'
            time_in_force: 'day', 'gtc', 'ioc', 'fok'
            limit_price: Limit price for limit orders
            stop_price: Stop price for stop orders
            
        Returns:
            Order dictionary or None if failed
        """
        try:
            # Validate inputs
            if side not in ['buy', 'sell']:
                raise ValueError(f"Invalid side: {side}")
            
            if order_type not in ['market', 'limit', 'stop', 'stop_limit']:
                raise ValueError(f"Invalid order type: {order_type}")
            
            # Round quantity to avoid fractional shares issues
            qty = int(qty) if qty >= 1 else 1
            
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                type=order_type,
                time_in_force=time_in_force,
                limit_price=limit_price,
                stop_price=stop_price
            )
            
            order_dict = {
                'id': order.id,
                'symbol': order.symbol,
                'qty': float(order.qty),
                'side': order.side,
                'order_type': order.order_type,
                'time_in_force': order.time_in_force,
                'status': order.status,
                'created_at': order.created_at,
                'limit_price': float(order.limit_price) if order.limit_price else None,
                'stop_price': float(order.stop_price) if order.stop_price else None
            }
            
            logger.info(f"Order placed: {side} {qty} {symbol} ({order_type})")
            return order_dict
            
        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return None
    
    def get_orders(self, status: str = 'all', limit: int = 100) -> List[Dict]:
        """Get orders."""
        try:
            orders = self.api.list_orders(status=status, limit=limit)
            
            order_list = []
            for order in orders:
                order_dict = {
                    'id': order.id,
                    'symbol': order.symbol,
                    'qty': float(order.qty),
                    'filled_qty': float(order.filled_qty),
                    'side': order.side,
                    'order_type': order.order_type,
                    'time_in_force': order.time_in_force,
                    'status': order.status,
                    'created_at': order.created_at,
                    'filled_avg_price': float(order.filled_avg_price) if order.filled_avg_price else None
                }
                order_list.append(order_dict)
            
            return order_list
            
        except Exception as e:
            logger.error(f"Error getting orders: {e}")
            return []
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        try:
            self.api.cancel_order(order_id)
            logger.info(f"Order canceled: {order_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error canceling order {order_id}: {e}")
            return False
    
    def get_portfolio_history(self, period: str = '1M') -> Optional[pd.DataFrame]:
        """Get portfolio history."""
        try:
            portfolio_history = self.api.get_portfolio_history(period=period)
            
            if not portfolio_history.timestamp:
                logger.warning("No portfolio history data available")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame({
                'timestamp': [datetime.fromtimestamp(ts) for ts in portfolio_history.timestamp],
                'equity': portfolio_history.equity,
                'profit_loss': portfolio_history.profit_loss,
                'profit_loss_pct': portfolio_history.profit_loss_pct
            })
            
            df.set_index('timestamp', inplace=True)
            return df
            
        except Exception as e:
            logger.error(f"Error getting portfolio history: {e}")
            return None
    
    def implement_stop_loss(self, stop_loss_percentage: float = 0.15) -> List[Dict]:
        """
        Implement stop-loss orders for all positions.
        
        Args:
            stop_loss_percentage: Stop loss percentage (0.15 = 15%)
            
        Returns:
            List of stop-loss orders placed
        """
        try:
            positions = self.get_positions()
            stop_orders = []
            
            for position in positions:
                if position['side'] == 'long' and position['qty'] > 0:
                    symbol = position['symbol']
                    qty = position['qty']
                    entry_price = position['avg_entry_price']
                    stop_price = entry_price * (1 - stop_loss_percentage)
                    
                    # Check if stop-loss order already exists
                    existing_orders = self.get_orders(status='open')
                    has_stop_order = any(
                        order['symbol'] == symbol and 
                        order['side'] == 'sell' and 
                        order['order_type'] in ['stop', 'stop_limit']
                        for order in existing_orders
                    )
                    
                    if not has_stop_order:
                        stop_order = self.place_order(
                            symbol=symbol,
                            qty=qty,
                            side='sell',
                            order_type='stop',
                            stop_price=stop_price,
                            time_in_force='gtc'
                        )
                        
                        if stop_order:
                            stop_orders.append(stop_order)
                            logger.info(f"Stop-loss order placed for {symbol}: "
                                       f"sell {qty} shares at ${stop_price:.2f}")
            
            return stop_orders
            
        except Exception as e:
            logger.error(f"Error implementing stop-loss orders: {e}")
            return []


def create_alpaca_client() -> Optional[AlpacaTradingClient]:
    """Create Alpaca client if credentials are available."""
    try:
        return AlpacaTradingClient()
    except Exception as e:
        logger.warning(f"Could not create Alpaca client: {e}")
        return None


# Global client instance
alpaca_client = create_alpaca_client() if ALPACA_AVAILABLE else None

