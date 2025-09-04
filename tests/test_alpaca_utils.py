"""Unit tests for Alpaca utilities module."""

import pytest
import os
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Mock the alpaca_trade_api import
with patch.dict('sys.modules', {'alpaca_trade_api': MagicMock()}):
    from utils.alpaca_utils import AlpacaTradingClient, create_alpaca_client


class TestAlpacaTradingClient:
    """Test cases for AlpacaTradingClient class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Set test environment variables
        os.environ['ALPACA_PAPER_API_KEY'] = 'test-key'
        os.environ['ALPACA_PAPER_SECRET_KEY'] = 'test-secret'
        os.environ['ALPACA_BASE_URL'] = 'https://paper-api.alpaca.markets'
    
    def teardown_method(self):
        """Clean up test fixtures."""
        # Clean up environment variables
        for key in ['ALPACA_PAPER_API_KEY', 'ALPACA_PAPER_SECRET_KEY', 'ALPACA_BASE_URL']:
            if key in os.environ:
                del os.environ[key]
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_init_success(self, mock_tradeapi):
        """Test successful initialization."""
        # Mock the REST client and account
        mock_rest = Mock()
        mock_account = Mock()
        mock_account.id = 'test-account-123'
        mock_rest.get_account.return_value = mock_account
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        
        assert client.api_key == 'test-key'
        assert client.secret_key == 'test-secret'
        assert client.base_url == 'https://paper-api.alpaca.markets'
        assert client.api == mock_rest
        
        # Verify REST client was initialized correctly
        mock_tradeapi.REST.assert_called_once_with(
            key_id='test-key',
            secret_key='test-secret',
            base_url='https://paper-api.alpaca.markets',
            api_version='v2'
        )
    
    def test_init_missing_credentials(self):
        """Test initialization with missing credentials."""
        # Remove environment variables
        if 'ALPACA_PAPER_API_KEY' in os.environ:
            del os.environ['ALPACA_PAPER_API_KEY']
        
        with pytest.raises(ValueError, match="Alpaca API credentials not found"):
            AlpacaTradingClient()
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_get_account_info(self, mock_tradeapi):
        """Test getting account information."""
        # Setup mocks
        mock_rest = Mock()
        mock_account = Mock()
        mock_account.id = 'test-account-123'
        mock_account.status = 'ACTIVE'
        mock_account.currency = 'USD'
        mock_account.buying_power = '10000.00'
        mock_account.cash = '5000.00'
        mock_account.portfolio_value = '15000.00'
        mock_account.equity = '15000.00'
        mock_account.last_equity = '14800.00'
        mock_account.day_trade_count = '0'
        mock_account.pattern_day_trader = False
        mock_account.trading_blocked = False
        mock_account.transfers_blocked = False
        mock_account.account_blocked = False
        
        mock_rest.get_account.return_value = mock_account
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        account_info = client.get_account_info()
        
        assert account_info['account_id'] == 'test-account-123'
        assert account_info['status'] == 'ACTIVE'
        assert account_info['buying_power'] == 10000.0
        assert account_info['cash'] == 5000.0
        assert account_info['portfolio_value'] == 15000.0
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_get_positions(self, mock_tradeapi):
        """Test getting positions."""
        # Setup mocks
        mock_rest = Mock()
        mock_position = Mock()
        mock_position.symbol = 'AAPL'
        mock_position.qty = '100'
        mock_position.side = 'long'
        mock_position.market_value = '15000.00'
        mock_position.cost_basis = '14000.00'
        mock_position.unrealized_pl = '1000.00'
        mock_position.unrealized_plpc = '0.0714'
        mock_position.avg_entry_price = '140.00'
        mock_position.current_price = '150.00'
        
        mock_rest.list_positions.return_value = [mock_position]
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        positions = client.get_positions()
        
        assert len(positions) == 1
        assert positions[0]['symbol'] == 'AAPL'
        assert positions[0]['qty'] == 100.0
        assert positions[0]['market_value'] == 15000.0
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_place_order(self, mock_tradeapi):
        """Test placing an order."""
        # Setup mocks
        mock_rest = Mock()
        mock_order = Mock()
        mock_order.id = 'order-123'
        mock_order.symbol = 'AAPL'
        mock_order.qty = '10'
        mock_order.side = 'buy'
        mock_order.order_type = 'market'
        mock_order.time_in_force = 'day'
        mock_order.status = 'new'
        mock_order.created_at = datetime.now()
        mock_order.limit_price = None
        mock_order.stop_price = None
        
        mock_rest.submit_order.return_value = mock_order
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        order = client.place_order(
            symbol='AAPL',
            qty=10,
            side='buy',
            order_type='market'
        )
        
        assert order is not None
        assert order['symbol'] == 'AAPL'
        assert order['qty'] == 10.0
        assert order['side'] == 'buy'
        
        # Verify submit_order was called correctly
        mock_rest.submit_order.assert_called_once_with(
            symbol='AAPL',
            qty=10,
            side='buy',
            type='market',
            time_in_force='day',
            limit_price=None,
            stop_price=None
        )
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_place_order_invalid_side(self, mock_tradeapi):
        """Test placing order with invalid side."""
        mock_rest = Mock()
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        order = client.place_order(
            symbol='AAPL',
            qty=10,
            side='invalid',
            order_type='market'
        )
        
        assert order is None
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_cancel_order(self, mock_tradeapi):
        """Test canceling an order."""
        mock_rest = Mock()
        mock_rest.cancel_order.return_value = None
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        result = client.cancel_order('order-123')
        
        assert result is True
        mock_rest.cancel_order.assert_called_once_with('order-123')
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_get_orders(self, mock_tradeapi):
        """Test getting orders."""
        mock_rest = Mock()
        mock_order = Mock()
        mock_order.id = 'order-123'
        mock_order.symbol = 'AAPL'
        mock_order.qty = '10'
        mock_order.filled_qty = '10'
        mock_order.side = 'buy'
        mock_order.order_type = 'market'
        mock_order.time_in_force = 'day'
        mock_order.status = 'filled'
        mock_order.created_at = datetime.now()
        mock_order.filled_avg_price = '150.00'
        
        mock_rest.list_orders.return_value = [mock_order]
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        orders = client.get_orders()
        
        assert len(orders) == 1
        assert orders[0]['symbol'] == 'AAPL'
        assert orders[0]['status'] == 'filled'
    
    @patch('utils.alpaca_utils.tradeapi')
    def test_implement_stop_loss(self, mock_tradeapi):
        """Test implementing stop-loss orders."""
        # Setup mocks
        mock_rest = Mock()
        
        # Mock position
        mock_position = Mock()
        mock_position.symbol = 'AAPL'
        mock_position.qty = '100'
        mock_position.side = 'long'
        mock_position.market_value = '15000.00'
        mock_position.cost_basis = '14000.00'
        mock_position.unrealized_pl = '1000.00'
        mock_position.unrealized_plpc = '0.0714'
        mock_position.avg_entry_price = '140.00'
        mock_position.current_price = '150.00'
        
        mock_rest.list_positions.return_value = [mock_position]
        mock_rest.list_orders.return_value = []  # No existing orders
        
        # Mock order placement
        mock_order = Mock()
        mock_order.id = 'stop-order-123'
        mock_order.symbol = 'AAPL'
        mock_order.qty = '100'
        mock_order.side = 'sell'
        mock_order.order_type = 'stop'
        mock_order.time_in_force = 'gtc'
        mock_order.status = 'new'
        mock_order.created_at = datetime.now()
        mock_order.limit_price = None
        mock_order.stop_price = None
        
        mock_rest.submit_order.return_value = mock_order
        mock_rest.get_account.return_value = Mock(id='test')
        mock_tradeapi.REST.return_value = mock_rest
        
        client = AlpacaTradingClient()
        stop_orders = client.implement_stop_loss(0.15)  # 15% stop loss
        
        assert len(stop_orders) == 1
        
        # Verify stop order was placed with correct parameters
        expected_stop_price = 140.0 * (1 - 0.15)  # 119.0
        mock_rest.submit_order.assert_called_once_with(
            symbol='AAPL',
            qty=100,
            side='sell',
            type='stop',
            time_in_force='gtc',
            limit_price=None,
            stop_price=expected_stop_price
        )


def test_create_alpaca_client():
    """Test creating Alpaca client."""
    with patch('utils.alpaca_utils.AlpacaTradingClient') as mock_client_class:
        mock_client_class.return_value = Mock()
        
        client = create_alpaca_client()
        assert client is not None
        mock_client_class.assert_called_once()


def test_create_alpaca_client_failure():
    """Test creating Alpaca client with failure."""
    with patch('utils.alpaca_utils.AlpacaTradingClient') as mock_client_class:
        mock_client_class.side_effect = Exception("Connection failed")
        
        client = create_alpaca_client()
        assert client is None

