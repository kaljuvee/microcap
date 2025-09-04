"""Enhanced yfinance utilities for market data with caching and error handling."""

import os
import logging
import pickle
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
import yfinance as yf
import numpy as np

logger = logging.getLogger(__name__)


class YFinanceDataProvider:
    """Enhanced yfinance data provider with caching and robust error handling."""
    
    def __init__(self, cache_dir: Optional[Path] = None, cache_ttl: int = 3600):
        """
        Initialize the data provider.
        
        Args:
            cache_dir: Directory for caching data (default: ./data/cache)
            cache_ttl: Cache time-to-live in seconds (default: 1 hour)
        """
        self.cache_dir = cache_dir or Path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl = cache_ttl
        
    def _get_cache_path(self, symbol: str, start_date: str, end_date: str) -> Path:
        """Generate cache file path for given parameters."""
        cache_key = f"{symbol}_{start_date}_{end_date}.pkl"
        return self.cache_dir / cache_key
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cache file is still valid based on TTL."""
        if not cache_path.exists():
            return False
        
        cache_age = time.time() - cache_path.stat().st_mtime
        return cache_age < self.cache_ttl
    
    def _save_to_cache(self, data: pd.DataFrame, cache_path: Path) -> None:
        """Save data to cache file."""
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.debug(f"Saved data to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache {cache_path}: {e}")
    
    def _load_from_cache(self, cache_path: Path) -> Optional[pd.DataFrame]:
        """Load data from cache file."""
        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
            logger.debug(f"Loaded data from cache: {cache_path}")
            return data
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_path}: {e}")
            return None
    
    def get_stock_data(
        self,
        symbol: str,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
        period: str = "1y",
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Get stock data for a given symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date for data retrieval
            end_date: End date for data retrieval
            period: Period for data if dates not specified (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with OHLCV data or None if failed
        """
        try:
            # Prepare date strings for caching
            if start_date and end_date:
                start_str = str(start_date) if isinstance(start_date, str) else start_date.strftime('%Y-%m-%d')
                end_str = str(end_date) if isinstance(end_date, str) else end_date.strftime('%Y-%m-%d')
                cache_path = self._get_cache_path(symbol, start_str, end_str)
            else:
                cache_path = self._get_cache_path(symbol, period, "current")
            
            # Try to load from cache first
            if use_cache and self._is_cache_valid(cache_path):
                cached_data = self._load_from_cache(cache_path)
                if cached_data is not None:
                    return cached_data
            
            # Fetch data from Yahoo Finance
            ticker = yf.Ticker(symbol)
            
            if start_date and end_date:
                data = ticker.history(start=start_date, end=end_date)
            else:
                data = ticker.history(period=period)
            
            if data.empty:
                logger.warning(f"No data returned for symbol {symbol}")
                return None
            
            # Clean and validate data
            data = self._clean_data(data)
            
            # Save to cache
            if use_cache:
                self._save_to_cache(data, cache_path)
            
            logger.info(f"Successfully fetched data for {symbol}: {len(data)} rows")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def get_multiple_stocks(
        self,
        symbols: List[str],
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
        period: str = "1y",
        use_cache: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Get stock data for multiple symbols.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date for data retrieval
            end_date: End date for data retrieval
            period: Period for data if dates not specified
            use_cache: Whether to use cached data
            
        Returns:
            Dictionary mapping symbols to their data DataFrames
        """
        results = {}
        
        for symbol in symbols:
            logger.info(f"Fetching data for {symbol}")
            data = self.get_stock_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                period=period,
                use_cache=use_cache
            )
            
            if data is not None:
                results[symbol] = data
            else:
                logger.warning(f"Failed to fetch data for {symbol}")
        
        return results
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """
        Get current price for a symbol.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Current price or None if failed
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Try different price fields
            price_fields = ['currentPrice', 'regularMarketPrice', 'previousClose']
            
            for field in price_fields:
                if field in info and info[field] is not None:
                    return float(info[field])
            
            # Fallback to recent history
            hist = ticker.history(period="1d")
            if not hist.empty:
                return float(hist['Close'].iloc[-1])
            
            logger.warning(f"Could not get current price for {symbol}")
            return None
            
        except Exception as e:
            logger.error(f"Error getting current price for {symbol}: {e}")
            return None
    
    def get_stock_info(self, symbol: str) -> Optional[Dict]:
        """
        Get stock information and metadata.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with stock information or None if failed
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Extract key information
            stock_info = {
                'symbol': symbol,
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'current_price': info.get('currentPrice', 0),
                'previous_close': info.get('previousClose', 0),
                'volume': info.get('volume', 0),
                'avg_volume': info.get('averageVolume', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'forward_pe': info.get('forwardPE', 0),
                'dividend_yield': info.get('dividendYield', 0),
                'beta': info.get('beta', 0),
                '52_week_high': info.get('fiftyTwoWeekHigh', 0),
                '52_week_low': info.get('fiftyTwoWeekLow', 0),
            }
            
            return stock_info
            
        except Exception as e:
            logger.error(f"Error getting stock info for {symbol}: {e}")
            return None
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate stock data.
        
        Args:
            data: Raw stock data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove any rows with all NaN values
        data = data.dropna(how='all')
        
        # Forward fill missing values
        data = data.fillna(method='ffill')
        
        # Ensure we have the required columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in data.columns:
                logger.warning(f"Missing required column: {col}")
        
        # Add Adj Close if not present
        if 'Adj Close' not in data.columns:
            data['Adj Close'] = data['Close']
        
        # Validate data integrity
        if len(data) == 0:
            logger.warning("Data is empty after cleaning")
        
        return data
    
    def calculate_returns(self, data: pd.DataFrame, column: str = 'Adj Close') -> pd.Series:
        """Calculate returns for a given price series."""
        if column not in data.columns:
            logger.error(f"Column {column} not found in data")
            return pd.Series()
        
        returns = data[column].pct_change().dropna()
        return returns
    
    def calculate_volatility(self, data: pd.DataFrame, column: str = 'Adj Close', window: int = 30) -> float:
        """Calculate rolling volatility for a given price series."""
        returns = self.calculate_returns(data, column)
        if len(returns) < window:
            logger.warning(f"Insufficient data for volatility calculation (need {window}, got {len(returns)})")
            return 0.0
        
        volatility = returns.rolling(window=window).std().iloc[-1]
        # Annualize volatility (assuming daily data)
        annualized_volatility = volatility * np.sqrt(252)
        
        return annualized_volatility
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        try:
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            logger.info("Cache cleared successfully")
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")


# Global instance for easy access
yfinance_provider = YFinanceDataProvider()


def get_stock_data(symbol: str, **kwargs) -> Optional[pd.DataFrame]:
    """Convenience function to get stock data."""
    return yfinance_provider.get_stock_data(symbol, **kwargs)


def get_current_price(symbol: str) -> Optional[float]:
    """Convenience function to get current price."""
    return yfinance_provider.get_current_price(symbol)


def get_stock_info(symbol: str) -> Optional[Dict]:
    """Convenience function to get stock info."""
    return yfinance_provider.get_stock_info(symbol)

