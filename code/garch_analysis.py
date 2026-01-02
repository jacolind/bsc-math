"""GARCH Model Analysis - Thesis Replication Script.

This script replicates the analysis from "Applying a GARCH Model to an Index 
and a Stock" (Stockholm University, 2016). It performs:
- Exploratory Data Analysis (EDA)
- Statistical tests for stationarity, autocorrelation, and normality
- GARCH(1,1) model estimation with t-distributed innovations
- One-day-ahead VaR forecasting
- VaR backtesting (Kupiec and Christoffersen tests)

All outputs are saved as CSV/XLSX tables and JPG images.

Usage:
    python garch_analysis.py

Requirements:
    pip install pandas numpy scipy statsmodels arch pyriskmgmt openpyxl matplotlib seaborn

Author: Thesis Replication
Date: 2025-12-25
"""

file1 = 'sp500_ms_data_estimation.csv'
file2 = 'sp500_ms_data_forecasting.csv'
ASSET_NAMES = ['SP500', 'MS'] 


import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import t as t_dist
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot
from arch import arch_model
import os
from datetime import datetime


# ==============================================================================
# DESIGN CHOICE: Functions vs Objects
# ==============================================================================
# This script uses FUNCTIONS rather than OBJECTS because:
# 1. The analysis is sequential and linear (load -> EDA -> model -> test)
# 2. No complex state management is required
# 3. Statistical workflows are naturally functional
# 4. Easier to understand, modify, and split into separate files later
# 5. Each function has a clear input/output contract
# ==============================================================================


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Input/output settings
OUTPUT_DIR = 'thesis_outputs'

# Statistical test parameters
SIGNIFICANCE_LEVEL = 0.05
VAR_CONFIDENCE_LEVEL = 0.95
REESTIMATION_INTERVAL = 20  # Re-estimate GARCH every 20 days

# Plot settings
FIGURE_DPI = 300
FIGURE_FORMAT = 'jpg'
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = FIGURE_DPI


def create_output_directory():
    """Create output directory if it doesn't exist."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")


# ==============================================================================
# DATA LOADING AND PREPARATION
# ==============================================================================

def load_data(filepath):
    """Load price and return data from CSV file.

    Args:
        filepath: Path to CSV file with price and return data.

    Returns:
        DataFrame with datetime index and price/return columns.
    """
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    print(f"Loaded data: {len(df)} observations from {df.index[0].date()} to {df.index[-1].date()}")
    return df



# ==============================================================================
# EXPLORATORY DATA ANALYSIS
# ==============================================================================

def calculate_summary_statistics(df, return_cols):
    """Calculate summary statistics for return series (Table 4.1).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.

    Returns:
        DataFrame with summary statistics.
    """
    stats_dict = {}

    for col in return_cols:
        returns = df[col].dropna()
        stats_dict[col] = {
            'Mean': returns.mean(),
            'Variance': returns.var(),
            'Std Dev': returns.std(),
            'Skewness': returns.skew(),
            'Kurtosis': returns.kurtosis(),
            'Min': returns.min(),
            'Max': returns.max(),
            'N': len(returns)
        }

    stats_df = pd.DataFrame(stats_dict).T
    return stats_df


def test_stationarity(series, name):
    """Perform Augmented Dickey-Fuller test for stationarity.

    Args:
        series: Time series to test.
        name: Name of the series for output.

    Returns:
        Dict with test results.
    """
    result = adfuller(series.dropna(), regression='ct')

    output = {
        'Series': name,
        'ADF Statistic': result[0],
        'p-value': result[1],
        'Critical Value (5%)': result[4]['5%'],
        'Stationary': result[0] < result[4]['5%']
    }

    return output


def test_autocorrelation(series, name, lags=None):
    """Perform Ljung-Box test for autocorrelation.

    Args:
        series: Time series to test.
        name: Name of the series.
        lags: Number of lags (default: ln(T)).

    Returns:
        Dict with test results.
    """
    if lags is None:
        lags = int(np.log(len(series)))

    result = acorr_ljungbox(series.dropna(), lags=[lags], return_df=True)

    output = {
        'Series': name,
        'Lags': lags,
        'LB Statistic': result['lb_stat'].values[0],
        'p-value': result['lb_pvalue'].values[0],
        'Autocorrelation Detected': result['lb_pvalue'].values[0] < SIGNIFICANCE_LEVEL
    }

    return output


def plot_prices(df, price_cols, output_path):
    """Create price plots (Figure 4.1).

    Args:
        df: DataFrame with price data.
        price_cols: List of price column names.
        output_path: Path to save figure.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    for idx, col in enumerate(price_cols):
        axes[idx].plot(df.index, df[col], linewidth=0.8)
        axes[idx].set_title(col.replace('_', ' '), fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Date')
        axes[idx].set_ylabel('Price')
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_returns(df, return_cols, output_path):
    """Create return plots (Figure 4.2).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.
        output_path: Path to save figure.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    for idx, col in enumerate(return_cols):
        axes[idx].plot(df.index, df[col], linewidth=0.5, alpha=0.7)
        axes[idx].set_title(col.replace('_', ' '), fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Date')
        axes[idx].set_ylabel('Log Return')
        axes[idx].axhline(y=0, color='r', linestyle='--', linewidth=0.8, alpha=0.5)
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_acf_returns(df, return_cols, output_path, lags=40):
    """Create ACF plots for returns (Figure 4.3).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.
        output_path: Path to save figure.
        lags: Number of lags to plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    for idx, col in enumerate(return_cols):
        plot_acf(df[col].dropna(), lags=lags, ax=axes[idx], alpha=SIGNIFICANCE_LEVEL)
        axes[idx].set_title(f'ACF: {col.replace("_", " ")}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Lag')
        axes[idx].set_ylabel('ACF')

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_acf_squared_returns(df, return_cols, output_path, lags=40):
    """Create ACF plots for squared returns (Figure 4.4).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.
        output_path: Path to save figure.
        lags: Number of lags to plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    for idx, col in enumerate(return_cols):
        squared_returns = df[col].dropna() ** 2
        plot_acf(squared_returns, lags=lags, ax=axes[idx], alpha=SIGNIFICANCE_LEVEL)
        axes[idx].set_title(f'ACF Squared: {col.replace("_", " ")}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Lag')
        axes[idx].set_ylabel('ACF')

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_qq_normal(df, return_cols, output_path):
    """Create Q-Q plots against normal distribution (Figure 4.5).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.
        output_path: Path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, col in enumerate(return_cols):
        qqplot(df[col].dropna(), dist=stats.norm, line='45', ax=axes[idx])
        axes[idx].set_title(f'Q-Q Plot (Normal): {col.replace("_", " ")}', 
                           fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Theoretical Quantiles')
        axes[idx].set_ylabel('Sample Quantiles')
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_qq_t_distribution(df, return_cols, output_path, df_values):
    """Create Q-Q plots against t-distribution (Figure 4.6).

    Args:
        df: DataFrame with return data.
        return_cols: List of return column names.
        output_path: Path to save figure.
        df_values: Dict mapping column names to degrees of freedom.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, col in enumerate(return_cols):
        df_param = df_values.get(col, 10)  # Default to 10 if not specified
        qqplot(df[col].dropna(), dist=t_dist, distargs=(df_param,), line='45', ax=axes[idx])
        axes[idx].set_title(f'Q-Q Plot (t-dist, df={df_param:.1f}): {col.replace("_", " ")}', 
                           fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Theoretical Quantiles')
        axes[idx].set_ylabel('Sample Quantiles')
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format=FIGURE_FORMAT, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ==============================================================================
# GARCH MODEL ESTIMATION
# ==============================================================================

def estimate_garch_model(returns, model_name):
    """Estimate GARCH(1,1) model with t-distributed innovations.

    Args:
        returns: Return series (as percentage, multiply by 100).
        model_name: Name for identification.

    Returns:
        Fitted GARCH model result object.
    """
    # ARCH package expects percentage returns
    returns_pct = returns.dropna() * 100

    # Specify GARCH(1,1) with constant mean and t-distribution
    model = arch_model(returns_pct, vol='GARCH', p=1, q=1, 
                      mean='Constant', dist='t')

    # Fit model
    result = model.fit(disp='off', show_warning=False)

    n = len(returns)
    print(f"  [AIC BIC]:")
    print(f"  AIC/n: {result.aic/n:.6f}")
    print(f"  BIC/n: {result.bic/n:.6f}")

    return result


def extract_garch_parameters(result, model_name):
    """Extract GARCH parameters and calculate persistence metrics.

    Args:
        result: Fitted GARCH model result.
        model_name: Name for identification.

    Returns:
        Dict with parameter estimates and derived metrics.
    """
    params = result.params

    omega = params['omega']
    alpha = params['alpha[1]']
    beta = params['beta[1]']
    nu = params['nu']  # degrees of freedom for t-distribution

    persistence = alpha + beta
    half_life = np.log(0.5) / np.log(persistence) if persistence < 1 else np.inf

    output = {
        'Model': model_name,
        'omega': omega,
        'alpha[1]': alpha,
        'beta[1]': beta,
        'nu (df)': nu,
        'Persistence (α+β)': persistence,
        'Half-life (days)': half_life
    }

    return output


# ==============================================================================
# VAR FORECASTING AND BACKTESTING
# ==============================================================================

def forecast_var_rolling_window(estimation_data, forecasting_data, 
                                 confidence_level, reestimation_interval):
    """Forecast VaR using rolling window with periodic re-estimation.

    Args:
        estimation_data: Initial estimation window returns.
        forecasting_data: Forecasting window returns.
        confidence_level: VaR confidence level (e.g., 0.95).
        reestimation_interval: Days between parameter re-estimation.

    Returns:
        DataFrame with dates, actual returns, VaR forecasts, and violations.
    """
    var_forecasts = []
    dates = []
    actual_returns = []

    # Convert to percentage returns for ARCH package
    est_returns_pct = estimation_data * 100
    forecast_returns_pct = forecasting_data * 100

    # Initial model estimation
    model = arch_model(est_returns_pct, vol='GARCH', p=1, q=1, 
                      mean='Constant', dist='t')
    current_result = model.fit(disp='off', show_warning=False)

    days_since_reestimation = 0

    for i, (date, actual_return) in enumerate(forecast_returns_pct.items()):
        # Re-estimate if interval reached
        if days_since_reestimation >= reestimation_interval:
            # Expand estimation window
            est_returns_pct = pd.concat([est_returns_pct, 
                                         forecast_returns_pct.iloc[:i]])
            model = arch_model(est_returns_pct, vol='GARCH', p=1, q=1,
                              mean='Constant', dist='t')
            current_result = model.fit(disp='off', show_warning=False)
            days_since_reestimation = 0

        # Forecast 1-day ahead
        forecast = current_result.forecast(horizon=1, reindex=False)
        forecast_variance = forecast.variance.values[-1, 0]
        forecast_mean = forecast.mean.values[-1, 0]

        # Get t-distribution parameters
        nu = current_result.params['nu']
        t_quantile = t_dist.ppf(1 - confidence_level, nu)

        # Calculate VaR (negative, as loss is positive)
        var_forecast = -(forecast_mean + np.sqrt(forecast_variance) * t_quantile)

        var_forecasts.append(var_forecast)
        dates.append(date)
        actual_returns.append(actual_return)

        days_since_reestimation += 1

    results_df = pd.DataFrame({
        'Date': dates,
        'Actual_Return': actual_returns,
        'VaR_Forecast': var_forecasts
    })
    results_df['Violation'] = results_df['Actual_Return'] < -results_df['VaR_Forecast']

    return results_df


def kupiec_test(violations, total_observations, confidence_level):
    """Perform Kupiec unconditional coverage test.

    Manual implementation as pyriskmgmt may have different interface.

    Args:
        violations: Number of VaR violations.
        total_observations: Total number of forecasts.
        confidence_level: VaR confidence level.

    Returns:
        Dict with test results.
    """
    p = 1 - confidence_level
    violation_rate = violations / total_observations

    if violations == 0 or violations == total_observations:
        lr_stat = np.nan
        p_value = np.nan
    else:
        lr_stat = -2 * (
            (total_observations - violations) * np.log(1 - p) +
            violations * np.log(p) -
            (total_observations - violations) * np.log(1 - violation_rate) -
            violations * np.log(violation_rate)
        )
        p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    critical_value = stats.chi2.ppf(confidence_level, df=1)

    return {
        'Test': 'Kupiec (Unconditional Coverage)',
        'Violations': violations,
        'Total Obs': total_observations,
        'Violation Rate': violation_rate,
        'Expected Rate': p,
        'LR Statistic': lr_stat,
        'p-value': p_value,
        'Critical Value (95%)': critical_value,
        'Reject H0': lr_stat > critical_value if not np.isnan(lr_stat) else False
    }


def christoffersen_test(violations_series, confidence_level):
    """Perform Christoffersen conditional coverage test.

    Manual implementation.

    Args:
        violations_series: Boolean series of violations.
        confidence_level: VaR confidence level.

    Returns:
        Dict with test results.
    """
    p = 1 - confidence_level

    # Calculate transition matrix
    n00 = n01 = n10 = n11 = 0

    for i in range(len(violations_series) - 1):
        if not violations_series.iloc[i] and not violations_series.iloc[i + 1]:
            n00 += 1
        elif not violations_series.iloc[i] and violations_series.iloc[i + 1]:
            n01 += 1
        elif violations_series.iloc[i] and not violations_series.iloc[i + 1]:
            n10 += 1
        elif violations_series.iloc[i] and violations_series.iloc[i + 1]:
            n11 += 1

    # Transition probabilities
    pi_01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    pi_11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    # LR test statistic for independence
    if pi_01 == 0 or pi_11 == 0 or pi == 0 or pi_01 == 1 or pi_11 == 1 or pi == 1:
        lr_ind = 0
    else:
        lr_ind = -2 * (
            (n00 + n01) * np.log(1 - pi) + (n01 + n11) * np.log(pi) -
            n00 * np.log(1 - pi_01) - n01 * np.log(pi_01) -
            n10 * np.log(1 - pi_11) - n11 * np.log(pi_11)
        )

    # Kupiec LR statistic
    violations = violations_series.sum()
    total_obs = len(violations_series)
    violation_rate = violations / total_obs

    if violations == 0 or violations == total_obs:
        lr_uc = 0
    else:
        lr_uc = -2 * (
            (total_obs - violations) * np.log(1 - p) + violations * np.log(p) -
            (total_obs - violations) * np.log(1 - violation_rate) -
            violations * np.log(violation_rate)
        )

    # Combined test
    lr_cc = lr_uc + lr_ind
    p_value = 1 - stats.chi2.cdf(lr_cc, df=2)
    critical_value = stats.chi2.ppf(confidence_level, df=2)

    return {
        'Test': 'Christoffersen (Conditional Coverage)',
        'LR_UC': lr_uc,
        'LR_IND': lr_ind,
        'LR_CC': lr_cc,
        'p-value': p_value,
        'Critical Value (95%)': critical_value,
        'Reject H0': lr_cc > critical_value,
        'pi_01': pi_01,
        'pi_11': pi_11
    }


# ==============================================================================
# OUTPUT GENERATION
# ==============================================================================

def save_table(df, filename, sheet_name='Sheet1'):
    """Save DataFrame as both CSV and Excel.

    Args:
        df: DataFrame to save.
        filename: Base filename (without extension).
        sheet_name: Excel sheet name.
    """
    csv_path = os.path.join(OUTPUT_DIR, f"{filename}.csv")
    xlsx_path = os.path.join(OUTPUT_DIR, f"{filename}.xlsx")

    df.to_csv(csv_path)
    df.to_excel(xlsx_path, sheet_name=sheet_name)

    print(f"Saved: {csv_path} and {xlsx_path}")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def generate_summary_report(garch_params_df, var_results, backtest_df, 
                              estimation_df, forecasting_df, return_cols):
    """Generate succinct statistical summary for advanced readers.

    Args:
        garch_params_df: GARCH parameter estimates
        var_results: VaR forecast results by asset
        backtest_df: Backtest results (Kupiec/Christoffersen)
        estimation_df: Estimation period data
        forecasting_df: Forecasting period data
        return_cols: List of return column names

    Returns:
        String with formatted summary
    """
    lines = []
    lines.append("=" * 80)
    lines.append("GARCH(1,1)-t MODEL SUMMARY REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Data summary
    lines.append("DATA PERIODS")
    lines.append("-" * 80)
    lines.append(f"Estimation:  {estimation_df.index[0].date()} to {estimation_df.index[-1].date()} (n={len(estimation_df)})")
    lines.append(f"Forecasting: {forecasting_df.index[0].date()} to {forecasting_df.index[-1].date()} (n={len(forecasting_df)})")
    lines.append("")

    # GARCH parameter estimates
    lines.append("GARCH(1,1) PARAMETER ESTIMATES")
    lines.append("-" * 80)
    for _, row in garch_params_df.iterrows():
        lines.append(f"{row['Model']}:")
        lines.append(f"  ω={row['omega']:.6f}  α={row['alpha[1]']:.4f}  β={row['beta[1]']:.4f}  ν={row['nu (df)']:.2f}")
        lines.append(f"  Persistence: {row['Persistence (α+β)']:.4f}  Half-life: {row['Half-life (days)']:.1f} days")
    lines.append("")

    # VaR backtest results
    lines.append("VAR BACKTEST RESULTS (95% Confidence)")
    lines.append("-" * 80)

    for col in return_cols:
        var_df = var_results[col]
        violations = var_df['Violation'].sum()
        total = len(var_df)
        viol_rate = violations / total

        # Get Kupiec and Christoffersen results
        kupiec = backtest_df[(backtest_df['Series'] == col) & 
                             (backtest_df['Test'] == 'Kupiec (Unconditional Coverage)')]
        chris = backtest_df[(backtest_df['Series'] == col) & 
                            (backtest_df['Test'] == 'Christoffersen (Conditional Coverage)')]

        lines.append(f"{col}:")
        lines.append(f"  Violations: {violations}/{total} ({viol_rate:.2%}) [Expected: 5.0%]")

        if not kupiec.empty:
            k_stat = kupiec['LR Statistic'].values[0]
            k_pval = kupiec['p-value'].values[0]
            k_result = "PASS" if k_pval > 0.05 else "FAIL"
            lines.append(f"  Kupiec Test:        LR={k_stat:6.3f}  p={k_pval:.4f}  [{k_result}]")

        if not chris.empty:
            c_stat = chris['LR_CC'].values[0]
            c_pval = chris['p-value'].values[0]
            c_result = "PASS" if c_pval > 0.05 else "FAIL"
            lines.append(f"  Christoffersen Test: LR={c_stat:6.3f}  p={c_pval:.4f}  [{c_result}]")

        lines.append("")

    # Model adequacy interpretation
    lines.append("INTERPRETATION")
    lines.append("-" * 80)
    for col in return_cols:
        kupiec = backtest_df[(backtest_df['Series'] == col) & 
                             (backtest_df['Test'] == 'Kupiec (Unconditional Coverage)')]
        chris = backtest_df[(backtest_df['Series'] == col) & 
                            (backtest_df['Test'] == 'Christoffersen (Conditional Coverage)')]

        if not kupiec.empty and not chris.empty:
            k_pass = kupiec['p-value'].values[0] > 0.05
            c_pass = chris['p-value'].values[0] > 0.05

            if k_pass and c_pass:
                verdict = "ADEQUATE: Model passes both unconditional and conditional coverage."
            elif k_pass and not c_pass:
                verdict = "INADEQUATE: Violation clustering detected (fails independence)."
            elif not k_pass and c_pass:
                verdict = "INADEQUATE: Incorrect violation frequency (fails UC test)."
            else:
                verdict = "INADEQUATE: Model fails both coverage tests."

            lines.append(f"{col}: {verdict}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("Notes:")
    lines.append("- Kupiec tests if VaR violations occur at expected frequency")
    lines.append("- Christoffersen tests if violations are independent (no clustering)")
    lines.append("- PASS requires p-value > 0.05 (fail to reject H0)")
    lines.append("=" * 80)

    return "\n".join(lines)


def main():
    """Main execution function."""
    print("="*80)
    print("GARCH MODEL ANALYSIS - THESIS REPLICATION")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Setup
    create_output_directory()

    # Load data
    print("\n" + "="*80)
    print("1. LOADING DATA")
    print("="*80)

    # Read without parsing dates first
    estimation_df = pd.read_csv(file1, index_col=0)
    forecasting_df = pd.read_csv(file2, index_col=0)

    # Manually convert index to datetime
    estimation_df.index = pd.to_datetime(estimation_df.index, errors='coerce')
    forecasting_df.index = pd.to_datetime(forecasting_df.index, errors='coerce')

    # Drop any rows with NaT (Not a Time) in the index
    estimation_df = estimation_df[estimation_df.index.notna()]
    forecasting_df = forecasting_df[forecasting_df.index.notna()]

    print(f"Loaded pre-split data:")
    print(f"  Estimation: {len(estimation_df)} obs ({estimation_df.index[0]} to {estimation_df.index[-1]})")
    print(f"  Forecasting: {len(forecasting_df)} obs ({forecasting_df.index[0]} to {forecasting_df.index[-1]})")

    # Define column names
    price_cols = ['SP500_Price', 'MS_Price']
    return_cols = ['SP500_Return', 'MS_Return']

    # EDA - Summary Statistics
    print("\n" + "="*80)
    print("2. EXPLORATORY DATA ANALYSIS")
    print("="*80)

    print("\nCalculating summary statistics...")
    summary_stats = calculate_summary_statistics(estimation_df, return_cols)
    print(summary_stats)
    save_table(summary_stats, 'table_4_1_summary_statistics')

    # Statistical Tests
    print("\n" + "="*80)
    print("3. STATISTICAL TESTS")
    print("="*80)

    # Stationarity tests
    print("\nAugmented Dickey-Fuller Tests:")
    adf_results = []
    for col in return_cols:
        result = test_stationarity(estimation_df[col], col)
        adf_results.append(result)
        print(f"  {col}: ADF={result['ADF Statistic']:.4f}, p-value={result['p-value']:.4f}, Stationary={result['Stationary']}")

    adf_df = pd.DataFrame(adf_results)
    save_table(adf_df, 'adf_stationarity_tests')

    # Autocorrelation tests
    print("\nLjung-Box Tests (Returns):")
    lb_results = []
    for col in return_cols:
        result = test_autocorrelation(estimation_df[col], col)
        lb_results.append(result)
        print(f"  {col}: LB={result['LB Statistic']:.4f}, p-value={result['p-value']:.4f}")

    print("\nLjung-Box Tests (Squared Returns):")
    for col in return_cols:
        squared_returns = estimation_df[col] ** 2
        result = test_autocorrelation(squared_returns, f"{col}_Squared")
        lb_results.append(result)
        print(f"  {col}^2: LB={result['LB Statistic']:.4f}, p-value={result['p-value']:.4f}")

    lb_df = pd.DataFrame(lb_results)
    save_table(lb_df, 'ljungbox_autocorrelation_tests')

    # Generate plots
    print("\n" + "="*80)
    print("4. GENERATING PLOTS")
    print("="*80)

    plot_prices(estimation_df, price_cols, 
                os.path.join(OUTPUT_DIR, 'figure_4_1_prices.jpg'))

    plot_returns(estimation_df, return_cols,
                os.path.join(OUTPUT_DIR, 'figure_4_2_returns.jpg'))

    plot_acf_returns(estimation_df, return_cols,
                    os.path.join(OUTPUT_DIR, 'figure_4_3_acf_returns.jpg'))

    plot_acf_squared_returns(estimation_df, return_cols,
                            os.path.join(OUTPUT_DIR, 'figure_4_4_acf_squared.jpg'))




    # Estimate models to get degrees of freedom for t-distribution Q-Q plots
    print("\n" + "="*80)
    print("5. GARCH MODEL ESTIMATION")
    print("="*80)

    garch_results = {}
    garch_params = []
    df_values = {}

    for col in return_cols:
        print(f"\nEstimating GARCH(1,1) for {col}...")
        result = estimate_garch_model(estimation_df[col], col)
        garch_results[col] = result

        params = extract_garch_parameters(result, col)
        garch_params.append(params)
        df_values[col] = params['nu (df)']

        print(f"  ω (omega): {params['omega']:.6f}")
        print(f"  α (alpha): {params['alpha[1]']:.6f}")
        print(f"  β (beta): {params['beta[1]']:.6f}")
        print(f"  ν (nu/df): {params['nu (df)']:.2f}")
        print(f"  Persistence: {params['Persistence (α+β)']:.4f}")
        print(f"  Half-life: {params['Half-life (days)']:.1f} days")

    garch_params_df = pd.DataFrame(garch_params)
    save_table(garch_params_df, 'table_4_2_garch_parameters')

    # Extract standardized residuals for Q-Q plots
    print("\nExtracting standardized residuals for Q-Q plots...")
    std_resid_df = pd.DataFrame(index=estimation_df.index)
    for col in return_cols:
        std_resid_df[col] = garch_results[col].std_resid
        print(f"  {col}: range=[{std_resid_df[col].min():.2f}, {std_resid_df[col].max():.2f}]")

    # Generate Q-Q plots with standardized residuals (not raw returns!)
    plot_qq_normal(std_resid_df, return_cols,
                  os.path.join(OUTPUT_DIR, 'figure_4_5_qq_normal.jpg'))

    plot_qq_t_distribution(std_resid_df, return_cols,
                          os.path.join(OUTPUT_DIR, 'figure_4_6_qq_t_dist.jpg'),
                          df_values)





    # VaR Forecasting
    print("\n" + "="*80)
    print("6. VAR FORECASTING (Rolling Window)")
    print("="*80)

    var_results = {}

    for col in return_cols:
        print(f"\nForecasting VaR for {col}...")
        print(f"  Re-estimation interval: {REESTIMATION_INTERVAL} days")
        print(f"  Confidence level: {VAR_CONFIDENCE_LEVEL*100}%")

        var_forecast_df = forecast_var_rolling_window(
            estimation_df[col],
            forecasting_df[col],
            VAR_CONFIDENCE_LEVEL,
            REESTIMATION_INTERVAL
        )

        var_results[col] = var_forecast_df

        violations = var_forecast_df['Violation'].sum()
        total_obs = len(var_forecast_df)
        violation_rate = violations / total_obs

        print(f"  Total forecasts: {total_obs}")
        print(f"  Violations: {violations}")
        print(f"  Violation rate: {violation_rate:.4f}")

        # Save VaR forecasts
        save_table(var_forecast_df, f'var_forecasts_{col.lower()}')

    # VaR Backtesting
    print("\n" + "="*80)
    print("7. VAR BACKTESTING")
    print("="*80)

    backtest_results = []

    for col in return_cols:
        print(f"\nBacktesting VaR for {col}...")

        var_df = var_results[col]
        violations = var_df['Violation'].sum()
        total_obs = len(var_df)

        # Kupiec test
        kupiec_result = kupiec_test(violations, total_obs, VAR_CONFIDENCE_LEVEL)
        print(f"\n  Kupiec Test:")
        print(f"    LR Statistic: {kupiec_result['LR Statistic']:.4f}")
        print(f"    p-value: {kupiec_result['p-value']:.4f}")
        print(f"    Reject H0: {kupiec_result['Reject H0']}")

        kupiec_result['Series'] = col
        backtest_results.append(kupiec_result)

        # Christoffersen test
        chris_result = christoffersen_test(var_df['Violation'], VAR_CONFIDENCE_LEVEL)
        print(f"\n  Christoffersen Test:")
        print(f"    LR_CC Statistic: {chris_result['LR_CC']:.4f}")
        print(f"    p-value: {chris_result['p-value']:.4f}")
        print(f"    Reject H0: {chris_result['Reject H0']}")

        chris_result['Series'] = col
        backtest_results.append(chris_result)

    backtest_df = pd.DataFrame(backtest_results)
    save_table(backtest_df, 'var_backtest_results')

    # Generate summary report
    print("\n" + "="*80)
    print("8. GENERATING SUMMARY REPORT")
    print("="*80)
    summary_text = generate_summary_report(
        garch_params_df, var_results, backtest_df,
        estimation_df, forecasting_df, return_cols
    )

    summary_path = os.path.join(OUTPUT_DIR, 'model_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    print(f"Saved: {summary_path}")

    # Print to console
    print("\n" + summary_text)

    # Summary
    print("\n" + "="*80)
    print("9. ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated files:")
    print("  Tables (CSV + XLSX):")
    print("    - table_4_1_summary_statistics")
    print("    - table_4_2_garch_parameters")
    print("    - adf_stationarity_tests")
    print("    - ljungbox_autocorrelation_tests")
    print("    - var_forecasts_sp500_return")
    print("    - var_forecasts_ms_return")
    print("    - var_backtest_results")
    print("\n  Figures (JPG):")
    print("    - figure_4_1_prices.jpg")
    print("    - figure_4_2_returns.jpg")
    print("    - figure_4_3_acf_returns.jpg")
    print("    - figure_4_4_acf_squared.jpg")
    print("    - figure_4_5_qq_normal.jpg")
    print("    - figure_4_6_qq_t_dist.jpg")

    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)


if __name__ == '__main__':
    main()
