"""
Data Collection Script for GARCH Model Study - BULLETPROOF VERSION
Handles all yfinance output formats and edge cases
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

# Define tickers and date range from the report
tickers = {
    'BTC': 'BTC-USD',  
    'ETH': 'ETH-USD'   
}

start_date = '2001-01-01'
end_date = '2016-01-01'

print("="*70)
print("DOWNLOADING DATA FROM YAHOO FINANCE")
print("="*70)
print(f"Period: {start_date} to {end_date}")
#print(f"Tickers: S&P 500 (^GSPC) and Morgan Stanley (MS)\n")

# Download the data with robust handling
data = {}
for name, ticker in tickers.items():
    print(f"Fetching {name} ({ticker})...")
    df = yf.download(ticker, start=start_date, end=end_date, 
                    progress=False, auto_adjust=False)

    # Debug: print structure
    print(f"  Downloaded {len(df)} observations")
    print(f"  Columns: {df.columns.tolist()}")

    data[name] = df

# Extract adjusted close prices - handle all possible column structures
def get_adjusted_close(df, name):
    """Extract adjusted close price handling different yfinance formats."""

    # Case 1: Multi-level columns (ticker, field)
    if isinstance(df.columns, pd.MultiIndex):
        if 'Adj Close' in df.columns.get_level_values(0):
            return df['Adj Close'].iloc[:, 0]  # Get first column
        elif 'Close' in df.columns.get_level_values(0):
            return df['Close'].iloc[:, 0]

    # Case 2: Simple columns
    elif 'Adj Close' in df.columns:
        return df['Adj Close']
    elif 'Close' in df.columns:
        return df['Close']

    # Case 3: Already a Series (shouldn't happen but handle it)
    elif isinstance(df, pd.Series):
        return df

    else:
        raise ValueError(f"{name}: Cannot find price column. Available columns: {df.columns.tolist()}")

print("\nExtracting price series...")
sp500_prices = get_adjusted_close(data['SP500'], 'SP500')
ms_prices = get_adjusted_close(data['MS'], 'MS')

print(f"  SP500 prices: {type(sp500_prices)}, length={len(sp500_prices)}")
print(f"  MS prices: {type(ms_prices)}, length={len(ms_prices)}")

# Ensure both are Series with datetime index
if not isinstance(sp500_prices, pd.Series):
    raise ValueError(f"SP500 prices is not a Series: {type(sp500_prices)}")
if not isinstance(ms_prices, pd.Series):
    raise ValueError(f"MS prices is not a Series: {type(ms_prices)}")

# Create combined dataframe with prices
prices_df = pd.DataFrame({
    'SP500_Price': sp500_prices,
    'MS_Price': ms_prices
})

# Remove any rows where either series has NaN
initial_length = len(prices_df)
prices_df = prices_df.dropna()
dropped = initial_length - len(prices_df)
if dropped > 0:
    print(f"\nDropped {dropped} rows with NaN values")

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
    expected_mean = '0.00000' if 'SP500' in col else '-0.00050'
    expected_var = '0.00020' if 'SP500' in col else '0.00130'
    expected_std = '0.01380' if 'SP500' in col else '0.03650'
    expected_skew = '-0.17' if 'SP500' in col else '1.41'
    expected_kurt = '7.61' if 'SP500' in col else '42.58'

    print(f"\n{col}:")
    print(f"  Mean:     {returns.mean():.8f} (Report: {expected_mean})")
    print(f"  Variance: {returns.var():.8f} (Report: {expected_var})")
    print(f"  Std Dev:  {returns.std():.8f} (Report: {expected_std})")
    print(f"  Skewness: {returns.skew():.2f} (Report: {expected_skew})")
    print(f"  Kurtosis: {returns.kurtosis():.2f} (Report: {expected_kurt})")

    # Check if values are close to expected
    mean_diff = abs(returns.mean() - float(expected_mean.replace('0.00000', '0')))
    var_diff = abs(returns.var() - float(expected_var))

    if mean_diff > 0.001:
        print(f"  ⚠️  WARNING: Mean differs from report by {mean_diff:.6f}")
    if var_diff > 0.0005:
        print(f"  ⚠️  WARNING: Variance differs from report by {var_diff:.6f}")

# Split data into estimation and forecasting windows
# Estimation window: 2001-01-04 to 2014-01-07
# Forecasting window: ~1000 observations for backtesting
forecasting_window_size = 1000
estimation_df = prices_df.iloc[:-forecasting_window_size]  # All except last 1000
forecasting_df = prices_df.iloc[-forecasting_window_size:]  # Last 1000 observations


print(f"\n{'='*70}")
print("DATA SPLIT (as per report methodology)")
print("="*70)
print(f"Estimation window: {len(estimation_df)} observations "
      f"({estimation_df.index[0].date()} to {estimation_df.index[-1].date()})")
print(f"Forecasting window: {len(forecasting_df)} observations "
      f"({forecasting_df.index[0].date()} to {forecasting_df.index[-1].date()})")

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
print("\nYou can now run the analysis script:")
print("  python garch_analysis_robust.py")
