"""
Data Collection Script for GARCH Model Study - FIXED VERSION
Replicates data from: Applying a GARCH Model to an Index and a Stock (2016)

This script downloads daily price data for:
- S&P 500 Index (^GSPC)
- Morgan Stanley Stock (MS)
- Period: January 4, 2001 to January 1, 2016
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

# Define tickers and date range from the report
tickers = {
    'SP500': '^GSPC',  # S&P 500 index
    'MS': 'MS'          # Morgan Stanley stock
}

start_date = '2001-01-04'
end_date = '2016-01-01'

print("="*70)
print("DOWNLOADING DATA FROM YAHOO FINANCE")
print("="*70)
print(f"Period: {start_date} to {end_date}")
print(f"Tickers: S&P 500 (^GSPC) and Morgan Stanley (MS)\n")

# Download the data - FIX: Set auto_adjust=False to get Adj Close column
data = {}
for name, ticker in tickers.items():
    print(f"Fetching {name} ({ticker})...")
    df = yf.download(ticker, start=start_date, end=end_date, 
                    progress=False, auto_adjust=False)
    data[name] = df
    print(f"  ✓ Downloaded {len(df)} observations")

# Extract adjusted close prices - FIX: Handle both single and multi-level columns
try:
    # For single ticker, columns are simple
    sp500_prices = data['SP500']['Adj Close']
    ms_prices = data['MS']['Adj Close']
except KeyError:
    # If that fails, try without multi-level index
    sp500_prices = data['SP500']['Close']
    ms_prices = data['MS']['Close']
    print("\nNote: Using 'Close' instead of 'Adj Close'")

# Create combined dataframe with prices
prices_df = pd.DataFrame({
    'SP500_Price': sp500_prices,
    'MS_Price': ms_prices
})

# Remove any rows where either series has NaN
prices_df = prices_df.dropna()

# Calculate log returns as specified in report: r_t = ln(P_t) - ln(P_t-1)
prices_df['SP500_Return'] = np.log(prices_df['SP500_Price']) - np.log(prices_df['SP500_Price'].shift(1))
prices_df['MS_Return'] = np.log(prices_df['MS_Price']) - np.log(prices_df['MS_Price'].shift(1))

# Remove first row with NaN returns
prices_df = prices_df.dropna()

print(f"\n{'='*70}")
print("DATA COLLECTION SUMMARY")
print("="*70)
print(f"Final dataset shape: {prices_df.shape}")
print(f"Date range: {prices_df.index[0].date()} to {prices_df.index[-1].date()}")
print(f"Number of observations: {len(prices_df)}")

# Display sample data
print(f"\n{'='*70}")
print("SAMPLE DATA (First 5 rows)")
print("="*70)
print(prices_df.head())

print(f"\n{'='*70}")
print("SAMPLE DATA (Last 5 rows)")
print("="*70)
print(prices_df.tail())

# Calculate summary statistics to verify against report
# Report values:
# S&P 500: Mean=0.00000, Var=0.00020, SD=0.01380, Skew=-0.17, Kurt=7.61
# MS Stock: Mean=-0.00050, Var=0.00130, SD=0.03650, Skew=1.41, Kurt=42.58

print(f"\n{'='*70}")
print("SUMMARY STATISTICS (verify against report Table 4.1)")
print("="*70)

for col in ['SP500_Return', 'MS_Return']:
    returns = prices_df[col]
    print(f"\n{col}:")
    print(f"  Mean:     {returns.mean():.8f} (Report: {'0.00000' if 'SP500' in col else '-0.00050'})")
    print(f"  Variance: {returns.var():.8f} (Report: {'0.00020' if 'SP500' in col else '0.00130'})")
    print(f"  Std Dev:  {returns.std():.8f} (Report: {'0.01380' if 'SP500' in col else '0.03650'})")
    print(f"  Skewness: {returns.skew():.2f} (Report: {'-0.17' if 'SP500' in col else '1.41'})")
    print(f"  Kurtosis: {returns.kurtosis():.2f} (Report: {'7.61' if 'SP500' in col else '42.58'})")

# Split data into estimation and forecasting windows
# Estimation window: 2001-01-04 to 2014-01-07
# Forecasting window: ~1000 observations for backtesting

estimation_end = '2014-01-07'
estimation_df = prices_df.loc[:estimation_end]
forecasting_df = prices_df.loc[estimation_end:]

print(f"\n{'='*70}")
print("DATA SPLIT (as per report methodology)")
print("="*70)
print(f"Estimation window: {len(estimation_df)} observations ({estimation_df.index[0].date()} to {estimation_df.index[-1].date()})")
print(f"Forecasting window: {len(forecasting_df)} observations ({forecasting_df.index[0].date()} to {forecasting_df.index[-1].date()})")

# Save to CSV files
output_file_full = 'sp500_ms_data_2001_2016_full.csv'
output_file_estimation = 'sp500_ms_data_estimation.csv'
output_file_forecasting = 'sp500_ms_data_forecasting.csv'

prices_df.to_csv(output_file_full)
estimation_df.to_csv(output_file_estimation)
forecasting_df.to_csv(output_file_forecasting)

print(f"\n{'='*70}")
print("FILES SAVED")
print("="*70)
print(f"✓ Full dataset: '{output_file_full}'")
print(f"✓ Estimation window: '{output_file_estimation}'")
print(f"✓ Forecasting window: '{output_file_forecasting}'")
print("\nData collection complete!")
