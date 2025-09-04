#!/usr/bin/env python3
"""Script to run backtesting analysis and generate visualizations."""

import sys
import logging
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.backtesting import run_backtest_analysis

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def main():
    """Main function to run backtest analysis."""
    # Portfolio CSV file path
    portfolio_csv = "Scripts and CSV Files/chatgpt_portfolio_update.csv"
    
    if not Path(portfolio_csv).exists():
        print(f"Portfolio CSV file not found: {portfolio_csv}")
        return
    
    print("Starting backtest analysis...")
    print(f"Using portfolio data: {portfolio_csv}")
    
    # Run backtest analysis
    results = run_backtest_analysis(portfolio_csv, output_dir="data")
    
    if results:
        print("\n=== BACKTEST COMPLETED SUCCESSFULLY ===")
        print(f"Charts saved to: data/")
        print(f"- Performance chart: data/backtest_performance.png")
        print(f"- Benchmark comparison: data/benchmark_comparison.png")
        print(f"- Results CSV: data/backtest_results.csv")
    else:
        print("Backtest analysis failed!")

if __name__ == "__main__":
    main()

