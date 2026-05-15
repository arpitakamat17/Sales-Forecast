import yfinance as yf
import pandas as pd
import logging
from typing import Optional


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DataIngester:
    """
    Handles connection and data ingestion from the yfinance public API.
    Designed to fetch daily trading volume for a given ticker, acting as a proxy for sales volume.
    """
    
    def __init__(self, ticker: str = "WMT"):
        """
        Initializes the DataIngester.
        
        Args:
            ticker (str): The stock ticker symbol. Default is "WMT" (Walmart).
        """
        self.ticker = ticker
        
    def fetch_historical_data(self, period: str = "5y", start: str = None, end: str = None) -> Optional[pd.DataFrame]:
        """
        Downloads historical time series data.
        
        Args:
            period (str): The period to download (e.g., '1y', '5y', 'max').
            start (str, optional): Start date (YYYY-MM-DD).
            end (str, optional): End date (YYYY-MM-DD).
            
        Returns:
            pd.DataFrame: DataFrame containing the 'Volume' column indexed by Date. Returns None if failed.
        """
        logging.info(f"Attempting to fetch data for {self.ticker}...")
        try:
            stock = yf.Ticker(self.ticker)
            
            if start and end:
                df = stock.history(start=start, end=end)
            else:
                df = stock.history(period=period)
                
            if df is None or df.empty:
                logging.error(f"No data returned for ticker {self.ticker}. Check symbol or network.")
                return None
                
            
            df = df[['Volume']].copy()
            
            
            df.index = pd.to_datetime(df.index).tz_localize(None)
            
            logging.info(f"Successfully fetched {len(df)} records for {self.ticker}.")
            return df
            
        except Exception as e:
            
            logging.error(f"An error occurred while fetching data from yfinance: {e}")
            return None
