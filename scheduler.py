"""Scheduler for continuous microcap trading operations."""

import argparse
import signal
import sys
import time
import logging
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional
import schedule
import threading
from pathlib import Path
import subprocess
import os

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/scheduler.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TradingScheduler:
    """Main scheduler for trading operations."""
    
    def __init__(self):
        """Initialize the trading scheduler."""
        self.running = False
        self.jobs = {}
        self.threads = []
        
        # Ensure logs directory exists
        Path('logs').mkdir(exist_ok=True)
        
        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info("Trading scheduler initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.stop()
        sys.exit(0)
    
    def add_job(self, name: str, func: Callable, schedule_str: str, *args, **kwargs):
        """
        Add a scheduled job.
        
        Args:
            name: Job name
            func: Function to execute
            schedule_str: Schedule string (e.g., "09:30" for daily at 9:30 AM)
            *args: Arguments to pass to function
            **kwargs: Keyword arguments to pass to function
        """
        try:
            # Parse schedule string and create job
            if ":" in schedule_str:
                # Time-based schedule (e.g., "09:30")
                job = schedule.every().day.at(schedule_str).do(func, *args, **kwargs)
            elif schedule_str.startswith("every"):
                # Interval-based schedule (e.g., "every 1 hour")
                parts = schedule_str.split()
                if len(parts) >= 3:
                    interval = int(parts[1])
                    unit = parts[2].lower()
                    
                    if unit.startswith("minute"):
                        job = schedule.every(interval).minutes.do(func, *args, **kwargs)
                    elif unit.startswith("hour"):
                        job = schedule.every(interval).hours.do(func, *args, **kwargs)
                    elif unit.startswith("day"):
                        job = schedule.every(interval).days.do(func, *args, **kwargs)
                    else:
                        raise ValueError(f"Unsupported time unit: {unit}")
                else:
                    raise ValueError(f"Invalid schedule format: {schedule_str}")
            else:
                raise ValueError(f"Unsupported schedule format: {schedule_str}")
            
            self.jobs[name] = job
            logger.info(f"Added job '{name}' with schedule '{schedule_str}'")
            
        except Exception as e:
            logger.error(f"Error adding job '{name}': {e}")
    
    def remove_job(self, name: str):
        """Remove a scheduled job."""
        if name in self.jobs:
            schedule.cancel_job(self.jobs[name])
            del self.jobs[name]
            logger.info(f"Removed job '{name}'")
        else:
            logger.warning(f"Job '{name}' not found")
    
    def list_jobs(self) -> List[str]:
        """List all scheduled jobs."""
        return list(self.jobs.keys())
    
    def start(self):
        """Start the scheduler."""
        self.running = True
        logger.info("Starting trading scheduler...")
        
        while self.running:
            try:
                schedule.run_pending()
                time.sleep(1)
            except Exception as e:
                logger.error(f"Error in scheduler loop: {e}")
                time.sleep(5)  # Wait before retrying
    
    def stop(self):
        """Stop the scheduler."""
        self.running = False
        logger.info("Stopping trading scheduler...")
        
        # Wait for threads to complete
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=30)
        
        logger.info("Trading scheduler stopped")
    
    def run_job_async(self, func: Callable, *args, **kwargs):
        """Run a job in a separate thread."""
        def wrapper():
            try:
                logger.info(f"Starting job: {func.__name__}")
                func(*args, **kwargs)
                logger.info(f"Completed job: {func.__name__}")
            except Exception as e:
                logger.error(f"Error in job {func.__name__}: {e}")
        
        thread = threading.Thread(target=wrapper)
        thread.daemon = True
        thread.start()
        self.threads.append(thread)


class TradingJobs:
    """Collection of trading job functions."""
    
    @staticmethod
    def run_trading_script():
        """Run the main trading script."""
        logger.info("Running trading script")
        
        try:
            # Check if market is open (basic check - weekdays only)
            now = datetime.now()
            if now.weekday() >= 5:  # Saturday = 5, Sunday = 6
                logger.info("Market is closed (weekend), skipping trading script")
                return
            
            # Run the trading script
            result = subprocess.run([
                sys.executable, 'trading_script.py'
            ], capture_output=True, text=True, cwd=Path(__file__).parent)
            
            if result.returncode == 0:
                logger.info("Trading script completed successfully")
                logger.debug(f"Output: {result.stdout}")
            else:
                logger.error(f"Trading script failed with return code {result.returncode}")
                logger.error(f"Error output: {result.stderr}")
            
        except Exception as e:
            logger.error(f"Error running trading script: {e}")
    
    @staticmethod
    def update_portfolio_data():
        """Update portfolio data and generate daily results."""
        logger.info("Updating portfolio data")
        
        try:
            # This would run the daily portfolio update
            TradingJobs.run_trading_script()
            
        except Exception as e:
            logger.error(f"Error updating portfolio data: {e}")
    
    @staticmethod
    def backup_data():
        """Backup important data files."""
        logger.info("Backing up data files")
        
        try:
            backup_dir = Path('backups') / datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_dir.mkdir(parents=True, exist_ok=True)
            
            # Files to backup
            files_to_backup = [
                'chatgpt_portfolio_update.csv',
                'chatgpt_trade_log.csv'
            ]
            
            for file_name in files_to_backup:
                file_path = Path(file_name)
                if file_path.exists():
                    import shutil
                    shutil.copy2(file_path, backup_dir / file_name)
                    logger.info(f"Backed up {file_name}")
            
            logger.info(f"Backup completed to {backup_dir}")
            
        except Exception as e:
            logger.error(f"Error backing up data: {e}")
    
    @staticmethod
    def health_check():
        """Perform system health check."""
        logger.info("Performing health check")
        
        try:
            # Check if required files exist
            required_files = [
                'trading_script.py',
                'chatgpt_portfolio_update.csv'
            ]
            
            for file_name in required_files:
                if not Path(file_name).exists():
                    logger.warning(f"Required file missing: {file_name}")
                else:
                    logger.debug(f"Required file exists: {file_name}")
            
            # Check disk space
            import shutil
            total, used, free = shutil.disk_usage('.')
            free_gb = free // (1024**3)
            
            if free_gb < 1:  # Less than 1GB free
                logger.warning(f"Low disk space: {free_gb}GB free")
            else:
                logger.info(f"Disk space OK: {free_gb}GB free")
            
            # Test import of key modules
            try:
                import pandas as pd
                import yfinance as yf
                logger.debug("Key modules import successfully")
            except ImportError as e:
                logger.error(f"Module import error: {e}")
            
            logger.info("Health check completed")
            
        except Exception as e:
            logger.error(f"Error in health check: {e}")
    
    @staticmethod
    def test_alpaca_connection():
        """Test Alpaca API connection."""
        logger.info("Testing Alpaca connection")
        
        try:
            from utils.alpaca_utils import alpaca_client
            
            if alpaca_client is None:
                logger.warning("Alpaca client not available")
                return
            
            account_info = alpaca_client.get_account_info()
            if account_info:
                logger.info(f"Alpaca connection OK - Account: {account_info.get('account_id', 'Unknown')}")
                logger.info(f"Portfolio value: ${account_info.get('portfolio_value', 0):,.2f}")
            else:
                logger.error("Failed to get Alpaca account info")
            
        except Exception as e:
            logger.error(f"Error testing Alpaca connection: {e}")


def create_default_schedule(scheduler: TradingScheduler):
    """Create default trading schedule."""
    
    # Daily trading script at 9:35 AM (5 minutes after market open)
    scheduler.add_job(
        "daily_trading",
        scheduler.run_job_async,
        "09:35",
        TradingJobs.update_portfolio_data
    )
    
    # Health check every 4 hours
    scheduler.add_job(
        "health_check",
        scheduler.run_job_async,
        "every 4 hours",
        TradingJobs.health_check
    )
    
    # Daily backup at 6 PM
    scheduler.add_job(
        "daily_backup",
        scheduler.run_job_async,
        "18:00",
        TradingJobs.backup_data
    )
    
    # Test Alpaca connection daily at 9 AM
    scheduler.add_job(
        "alpaca_test",
        scheduler.run_job_async,
        "09:00",
        TradingJobs.test_alpaca_connection
    )


def main():
    """Main entry point for the scheduler."""
    parser = argparse.ArgumentParser(description="Microcap Trading Scheduler")
    parser.add_argument(
        "--mode",
        choices=["start", "test", "list-jobs"],
        default="start",
        help="Scheduler mode"
    )
    parser.add_argument(
        "--job",
        help="Run a specific job (for test mode)"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    # Create scheduler
    scheduler = TradingScheduler()
    
    if args.mode == "start":
        # Create default schedule
        create_default_schedule(scheduler)
        
        logger.info("Starting microcap trading scheduler...")
        logger.info(f"Scheduled jobs: {scheduler.list_jobs()}")
        
        try:
            scheduler.start()
        except KeyboardInterrupt:
            logger.info("Received interrupt signal")
        finally:
            scheduler.stop()
    
    elif args.mode == "test":
        if args.job:
            # Run specific job
            job_functions = {
                "trading_script": TradingJobs.run_trading_script,
                "update_portfolio": TradingJobs.update_portfolio_data,
                "backup": TradingJobs.backup_data,
                "health_check": TradingJobs.health_check,
                "alpaca_test": TradingJobs.test_alpaca_connection
            }
            
            if args.job in job_functions:
                logger.info(f"Running test job: {args.job}")
                job_functions[args.job]()
            else:
                logger.error(f"Unknown job: {args.job}")
                logger.info(f"Available jobs: {list(job_functions.keys())}")
        else:
            # Run health check as default test
            logger.info("Running health check test")
            TradingJobs.health_check()
    
    elif args.mode == "list-jobs":
        create_default_schedule(scheduler)
        jobs = scheduler.list_jobs()
        print("Scheduled jobs:")
        for job in jobs:
            print(f"  - {job}")


if __name__ == "__main__":
    main()

