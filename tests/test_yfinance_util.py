"""Unit tests for yfinance utility module."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import shutil

from utils.yfinance_util import YFinanceDataProvider, get_stock_data, get_current_price


class TestYFinanceDataProvider:
    """Test cases for YFinanceDataProvider class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.provider = YFinanceDataProvider(cache_dir=self.temp_dir, cache_ttl=1800)
        
        # Sample stock data
        dates = pd.date_range(start='2023-01-01', end='2023-01-10', freq='D')
        self.sample_data = pd.DataFrame({
            'Open': [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
            'High': [105, 106, 107, 108, 109, 110, 111, 112, 113, 114],
            'Low': [99, 100, 101, 102, 103, 104, 105, 106, 107, 108],
            'Close': [104, 105, 106, 107, 108, 109, 110, 111, 112, 113],
            'Adj Close': [104, 105, 106, 107, 108, 109, 110, 111, 112, 113],
            'Volume': [1000000, 1100000, 1200000, 1300000, 1400000, 1500000, 1600000, 1700000, 1800000, 1900000]
        }, index=dates)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_init(self):
        """Test YFinanceDataProvider initialization."""
        assert self.provider.cache_dir == self.temp_dir
        assert self.provider.cache_ttl == 1800
        assert self.provider.cache_dir.exists()
    
    def test_cache_path_generation(self):
        """Test cache path generation."""
        cache_path = self.provider._get_cache_path("AAPL", "2023-01-01", "2023-12-31")
        expected_path = self.temp_dir / "AAPL_2023-01-01_2023-12-31.pkl"
        assert cache_path == expected_path
    
    def test_cache_validity(self):
        """Test cache validity checking."""
        # Non-existent cache should be invalid
        cache_path = self.temp_dir / "test_cache.pkl"
        assert not self.provider._is_cache_valid(cache_path)
        
        # Create a fresh cache file
        cache_path.touch()
        assert self.provider._is_cache_valid(cache_path)
    
    def test_cache_save_load(self):
        """Test cache save and load functionality."""
        cache_path = self.temp_dir / "test_cache.pkl"
        
        # Save data to cache
        self.provider._save_to_cache(self.sample_data, cache_path)
        assert cache_path.exists()
        
        # Load data from cache
        loaded_data = self.provider._load_from_cache(cache_path)
        assert loaded_data is not None
        pd.testing.assert_frame_equal(loaded_data, self.sample_data)
    
    @patch('yfinance.Ticker')
    def test_get_stock_data_success(self, mock_ticker_class):
        """Test successful stock data retrieval."""
        # Setup mock
        mock_ticker = Mock()
        mock_ticker.history.return_value = self.sample_data
        mock_ticker_class.return_value = mock_ticker
        
        # Test data retrieval
        data = self.provider.get_stock_data("AAPL", period="1y", use_cache=False)
        
        assert data is not None
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0
        assert 'Close' in data.columns
        assert 'Adj Close' in data.columns
        
        # Verify ticker was called correctly
        mock_ticker_class.assert_called_once_with("AAPL")
        mock_ticker.history.assert_called_once_with(period="1y")
    
    @patch('yfinance.Ticker')
    def test_get_stock_data_empty_response(self, mock_ticker_class):
        """Test handling of empty data response."""
        mock_ticker = Mock()
        mock_ticker.history.return_value = pd.DataFrame()  # Empty DataFrame
        mock_ticker_class.return_value = mock_ticker
        
        data = self.provider.get_stock_data("INVALID", use_cache=False)
        assert data is None
    
    @patch('yfinance.Ticker')
    def test_get_current_price(self, mock_ticker_class):
        """Test current price retrieval."""
        mock_ticker = Mock()
        mock_ticker.info = {'currentPrice': 150.0}
        mock_ticker_class.return_value = mock_ticker
        
        price = self.provider.get_current_price("AAPL")
        assert price == 150.0
    
    @patch('yfinance.Ticker')
    def test_get_current_price_fallback(self, mock_ticker_class):
        """Test current price retrieval with fallback to history."""
        mock_ticker = Mock()
        mock_ticker.info = {}  # No current price
        mock_ticker.history.return_value = self.sample_data
        mock_ticker_class.return_value = mock_ticker
        
        price = self.provider.get_current_price("AAPL")
        assert price is not None
        assert price == self.sample_data['Close'].iloc[-1]
    
    def test_clean_data(self):
        """Test data cleaning functionality."""
        # Create test data with issues
        dirty_data = pd.DataFrame({
            'Open': [100, np.nan, 102, 103],
            'High': [105, 101, np.nan, 108],
            'Low': [99, 100, 101, 102],
            'Close': [104, 101, 102, 107],
            'Volume': [1000000, 1100000, 1200000, 1300000]
        })
        
        cleaned_data = self.provider._clean_data(dirty_data)
        
        # Check that Adj Close is added
        assert 'Adj Close' in cleaned_data.columns
        
        # Check that data is not empty
        assert len(cleaned_data) > 0
    
    def test_calculate_returns(self):
        """Test returns calculation."""
        returns = self.provider.calculate_returns(self.sample_data)
        
        assert isinstance(returns, pd.Series)
        assert len(returns) == len(self.sample_data) - 1  # One less due to pct_change
        assert not returns.isnull().all()
    
    def test_calculate_volatility(self):
        """Test volatility calculation."""
        volatility = self.provider.calculate_volatility(self.sample_data, window=5)
        
        assert isinstance(volatility, float)
        assert volatility >= 0
        assert not np.isnan(volatility)
    
    def test_clear_cache(self):
        """Test cache clearing functionality."""
        # Create some cache files
        cache_file1 = self.temp_dir / "test1.pkl"
        cache_file2 = self.temp_dir / "test2.pkl"
        cache_file1.touch()
        cache_file2.touch()
        
        # Clear cache
        self.provider.clear_cache()
        
        # Check that cache files are removed
        assert not cache_file1.exists()
        assert not cache_file2.exists()


def test_convenience_functions():
    """Test convenience functions."""
    with patch('utils.yfinance_util.yfinance_provider') as mock_provider:
        mock_provider.get_stock_data.return_value = pd.DataFrame({'Close': [100, 101, 102]})
        mock_provider.get_current_price.return_value = 150.0
        
        # Test get_stock_data
        data = get_stock_data("AAPL")
        mock_provider.get_stock_data.assert_called_once_with("AAPL")
        
        # Test get_current_price
        price = get_current_price("AAPL")
        mock_provider.get_current_price.assert_called_once_with("AAPL")
        assert price == 150.0

