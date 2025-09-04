"""Backtesting utilities for the microcap trading system."""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from .yfinance_util import YFinanceDataProvider

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Backtesting engine for trading strategies."""
    
    def __init__(self, initial_capital: float = 10000, commission: float = 0.0):
        """
        Initialize backtesting engine.
        
        Args:
            initial_capital: Starting capital
            commission: Commission per trade
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.data_provider = YFinanceDataProvider()
        
        # Results storage
        self.portfolio_history = []
        self.trade_history = []
        self.positions = {}
        self.cash = initial_capital
        
    def run_backtest(
        self,
        portfolio_csv: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Dict:
        """
        Run backtest using portfolio CSV data.
        
        Args:
            portfolio_csv: Path to portfolio CSV file
            start_date: Start date for backtest
            end_date: End date for backtest
            
        Returns:
            Dictionary with backtest results
        """
        try:
            # Load portfolio data
            portfolio_df = pd.read_csv(portfolio_csv)
            portfolio_df['Date'] = pd.to_datetime(portfolio_df['Date'])
            
            # Filter by date range if specified
            if start_date:
                portfolio_df = portfolio_df[portfolio_df['Date'] >= start_date]
            if end_date:
                portfolio_df = portfolio_df[portfolio_df['Date'] <= end_date]
            
            if portfolio_df.empty:
                logger.warning("No data in specified date range")
                return {}
            
            # Get unique dates and symbols
            dates = sorted(portfolio_df['Date'].unique())
            symbols = portfolio_df[portfolio_df['Ticker'] != 'TOTAL']['Ticker'].unique()
            
            logger.info(f"Running backtest from {dates[0]} to {dates[-1]}")
            logger.info(f"Symbols: {list(symbols)}")
            
            # Initialize tracking
            self.portfolio_history = []
            self.trade_history = []
            self.positions = {}
            self.cash = self.initial_capital
            
            # Process each date
            for date in dates:
                date_data = portfolio_df[portfolio_df['Date'] == date]
                self._process_date(date, date_data)
            
            # Calculate performance metrics
            results = self._calculate_performance_metrics()
            results['portfolio_history'] = pd.DataFrame(self.portfolio_history)
            results['trade_history'] = pd.DataFrame(self.trade_history)
            
            logger.info(f"Backtest completed. Final value: ${results.get('final_value', 0):,.2f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error running backtest: {e}")
            return {}
    
    def _process_date(self, date: datetime, date_data: pd.DataFrame):
        """Process portfolio data for a specific date."""
        try:
            # Get total row for this date
            total_row = date_data[date_data['Ticker'] == 'TOTAL']
            if total_row.empty:
                return
            
            total_equity = float(total_row.iloc[0]['Total Equity'])
            
            # Get individual positions
            position_rows = date_data[date_data['Ticker'] != 'TOTAL']
            
            current_positions = {}
            for _, row in position_rows.iterrows():
                symbol = row['Ticker']
                shares = float(row['Shares'])
                if shares > 0:
                    current_positions[symbol] = {
                        'shares': shares,
                        'buy_price': float(row['Buy Price']),
                        'current_value': float(row['Total Value'])
                    }
            
            # Record portfolio state
            self.portfolio_history.append({
                'date': date,
                'total_equity': total_equity,
                'cash': self.cash,
                'positions_value': total_equity - self.cash,
                'num_positions': len(current_positions)
            })
            
            # Update positions (simplified - just track the state)
            self.positions = current_positions
            
        except Exception as e:
            logger.error(f"Error processing date {date}: {e}")
    
    def _calculate_performance_metrics(self) -> Dict:
        """Calculate performance metrics from backtest results."""
        if not self.portfolio_history:
            return {}
        
        df = pd.DataFrame(self.portfolio_history)
        df.set_index('date', inplace=True)
        
        # Basic metrics
        initial_value = df['total_equity'].iloc[0]
        final_value = df['total_equity'].iloc[-1]
        total_return = (final_value / initial_value) - 1
        
        # Calculate daily returns
        df['daily_return'] = df['total_equity'].pct_change()
        daily_returns = df['daily_return'].dropna()
        
        # Risk metrics
        volatility = daily_returns.std() * np.sqrt(252)  # Annualized
        sharpe_ratio = (daily_returns.mean() * 252) / volatility if volatility > 0 else 0
        
        # Maximum drawdown
        rolling_max = df['total_equity'].expanding().max()
        drawdown = (df['total_equity'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Win rate (simplified)
        winning_days = (daily_returns > 0).sum()
        total_days = len(daily_returns)
        win_rate = winning_days / total_days if total_days > 0 else 0
        
        return {
            'initial_value': initial_value,
            'final_value': final_value,
            'total_return': total_return,
            'annualized_return': (1 + total_return) ** (252 / len(df)) - 1,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_days': total_days,
            'winning_days': winning_days
        }
    
    def create_performance_chart(
        self,
        results: Dict,
        output_path: str = "data/backtest_performance.png",
        benchmark_symbol: str = "SPY"
    ):
        """
        Create performance visualization chart.
        
        Args:
            results: Backtest results dictionary
            output_path: Path to save the chart
            benchmark_symbol: Benchmark symbol for comparison
        """
        try:
            if 'portfolio_history' not in results:
                logger.error("No portfolio history in results")
                return
            
            df = results['portfolio_history'].copy()
            df.set_index('date', inplace=True)
            
            # Get benchmark data
            start_date = df.index[0]
            end_date = df.index[-1]
            
            benchmark_data = self.data_provider.get_stock_data(
                benchmark_symbol,
                start_date=start_date,
                end_date=end_date
            )
            
            # Create figure with subplots
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Microcap Trading System - Backtest Results', fontsize=16, fontweight='bold')
            
            # 1. Portfolio Value Over Time
            ax1.plot(df.index, df['total_equity'], label='Portfolio', linewidth=2, color='blue')
            
            if benchmark_data is not None and not benchmark_data.empty:
                # Normalize benchmark to same starting value
                benchmark_normalized = benchmark_data['Close'] / benchmark_data['Close'].iloc[0] * df['total_equity'].iloc[0]
                ax1.plot(benchmark_data.index, benchmark_normalized, label=f'{benchmark_symbol} (normalized)', 
                        linewidth=2, color='red', alpha=0.7)
            
            ax1.set_title('Portfolio Value Over Time')
            ax1.set_ylabel('Portfolio Value ($)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            
            # 2. Daily Returns Distribution
            daily_returns = df['total_equity'].pct_change().dropna()
            ax2.hist(daily_returns * 100, bins=30, alpha=0.7, color='blue', edgecolor='black')
            ax2.axvline(daily_returns.mean() * 100, color='red', linestyle='--', label=f'Mean: {daily_returns.mean()*100:.2f}%')
            ax2.set_title('Daily Returns Distribution')
            ax2.set_xlabel('Daily Return (%)')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Drawdown Chart
            rolling_max = df['total_equity'].expanding().max()
            drawdown = (df['total_equity'] - rolling_max) / rolling_max * 100
            ax3.fill_between(df.index, drawdown, 0, alpha=0.3, color='red')
            ax3.plot(df.index, drawdown, color='red', linewidth=1)
            ax3.set_title('Drawdown Over Time')
            ax3.set_ylabel('Drawdown (%)')
            ax3.grid(True, alpha=0.3)
            ax3.tick_params(axis='x', rotation=45)
            
            # 4. Performance Metrics Table
            ax4.axis('off')
            metrics_data = [
                ['Total Return', f"{results.get('total_return', 0)*100:.2f}%"],
                ['Annualized Return', f"{results.get('annualized_return', 0)*100:.2f}%"],
                ['Volatility', f"{results.get('volatility', 0)*100:.2f}%"],
                ['Sharpe Ratio', f"{results.get('sharpe_ratio', 0):.2f}"],
                ['Max Drawdown', f"{results.get('max_drawdown', 0)*100:.2f}%"],
                ['Win Rate', f"{results.get('win_rate', 0)*100:.2f}%"],
                ['Total Days', f"{results.get('total_days', 0)}"],
                ['Final Value', f"${results.get('final_value', 0):,.2f}"]
            ]
            
            table = ax4.table(cellText=metrics_data, 
                             colLabels=['Metric', 'Value'],
                             cellLoc='center',
                             loc='center',
                             colWidths=[0.6, 0.4])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
            ax4.set_title('Performance Metrics', pad=20)
            
            plt.tight_layout()
            
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Performance chart saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error creating performance chart: {e}")
    
    def create_comparison_chart(
        self,
        results: Dict,
        benchmark_symbols: List[str] = ["SPY", "IWM", "XBI"],
        output_path: str = "data/benchmark_comparison.png"
    ):
        """
        Create benchmark comparison chart.
        
        Args:
            results: Backtest results dictionary
            benchmark_symbols: List of benchmark symbols
            output_path: Path to save the chart
        """
        try:
            if 'portfolio_history' not in results:
                logger.error("No portfolio history in results")
                return
            
            df = results['portfolio_history'].copy()
            df.set_index('date', inplace=True)
            
            start_date = df.index[0]
            end_date = df.index[-1]
            
            # Create figure
            plt.figure(figsize=(12, 8))
            
            # Plot portfolio performance (normalized to 100)
            portfolio_normalized = (df['total_equity'] / df['total_equity'].iloc[0]) * 100
            plt.plot(df.index, portfolio_normalized, label='Microcap Portfolio', 
                    linewidth=3, color='blue')
            
            # Plot benchmarks
            colors = ['red', 'green', 'orange', 'purple', 'brown']
            for i, symbol in enumerate(benchmark_symbols):
                try:
                    benchmark_data = self.data_provider.get_stock_data(
                        symbol,
                        start_date=start_date,
                        end_date=end_date
                    )
                    
                    if benchmark_data is not None and not benchmark_data.empty:
                        benchmark_normalized = (benchmark_data['Close'] / benchmark_data['Close'].iloc[0]) * 100
                        plt.plot(benchmark_data.index, benchmark_normalized, 
                               label=symbol, linewidth=2, color=colors[i % len(colors)], alpha=0.8)
                
                except Exception as e:
                    logger.warning(f"Could not load benchmark data for {symbol}: {e}")
            
            plt.title('Portfolio Performance vs Benchmarks', fontsize=16, fontweight='bold')
            plt.xlabel('Date')
            plt.ylabel('Normalized Performance (Starting Value = 100)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            
            # Add performance statistics as text
            total_return = results.get('total_return', 0) * 100
            sharpe_ratio = results.get('sharpe_ratio', 0)
            max_drawdown = results.get('max_drawdown', 0) * 100
            
            stats_text = f'Total Return: {total_return:.1f}%\nSharpe Ratio: {sharpe_ratio:.2f}\nMax Drawdown: {max_drawdown:.1f}%'
            plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            plt.tight_layout()
            
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Comparison chart saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error creating comparison chart: {e}")


def run_backtest_analysis(portfolio_csv: str, output_dir: str = "data") -> Dict:
    """
    Run complete backtest analysis and generate visualizations.
    
    Args:
        portfolio_csv: Path to portfolio CSV file
        output_dir: Directory to save output files
        
    Returns:
        Dictionary with backtest results
    """
    try:
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize backtest engine
        engine = BacktestEngine(initial_capital=100.0)  # Starting with $100 as per original
        
        # Run backtest
        logger.info(f"Running backtest analysis on {portfolio_csv}")
        results = engine.run_backtest(portfolio_csv)
        
        if not results:
            logger.error("Backtest failed to produce results")
            return {}
        
        # Create visualizations
        performance_chart_path = f"{output_dir}/backtest_performance.png"
        comparison_chart_path = f"{output_dir}/benchmark_comparison.png"
        
        engine.create_performance_chart(results, performance_chart_path)
        engine.create_comparison_chart(results, output_path=comparison_chart_path)
        
        # Save results to CSV
        if 'portfolio_history' in results:
            results_csv_path = f"{output_dir}/backtest_results.csv"
            results['portfolio_history'].to_csv(results_csv_path, index=False)
            logger.info(f"Results saved to {results_csv_path}")
        
        # Print summary
        logger.info("=== BACKTEST SUMMARY ===")
        logger.info(f"Initial Value: ${results.get('initial_value', 0):,.2f}")
        logger.info(f"Final Value: ${results.get('final_value', 0):,.2f}")
        logger.info(f"Total Return: {results.get('total_return', 0)*100:.2f}%")
        logger.info(f"Annualized Return: {results.get('annualized_return', 0)*100:.2f}%")
        logger.info(f"Volatility: {results.get('volatility', 0)*100:.2f}%")
        logger.info(f"Sharpe Ratio: {results.get('sharpe_ratio', 0):.2f}")
        logger.info(f"Max Drawdown: {results.get('max_drawdown', 0)*100:.2f}%")
        logger.info(f"Win Rate: {results.get('win_rate', 0)*100:.2f}%")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in backtest analysis: {e}")
        return {}

