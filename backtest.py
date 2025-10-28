import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# Parameters
selected_symbol_count = 10
roc_short_period = 6 * 21
roc_long_period = 12 * 21
volatility_lookback = 21 * 3
max_volatility = 1.0
start_cash = 100000
data_folder = 'data'
risk_off_mode = True  # Enable risk-off mode
transaction_cost_rate = 0.001  # 0.1% round-trip (0.05% buy + 0.05% sell)

# Tickers
tickers = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "BHARTIARTL.NS", "BAJFINANCE.NS", "HINDUNILVR.NS", "ITC.NS",
    "LT.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SUNPHARMA.NS", "HCLTECH.NS",
    "MARUTI.NS", "ULTRACEMCO.NS", "M&M.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "ADANIPORTS.NS", "NESTLEIND.NS", "HEROMOTOCO.NS", "JSWSTEEL.NS",
    "ASIANPAINT.NS", "WIPRO.NS", "DIVISLAB.NS", "DRREDDY.NS", "TITAN.NS",
    "TECHM.NS", "COALINDIA.NS", "BPCL.NS", "BRITANNIA.NS", "BAJAJFINSV.NS",
    "IOC.NS", "HINDALCO.NS", "CIPLA.NS", "DABUR.NS", "VEDL.NS",
    "UPL.NS", "SHREECEM.NS", "GRASIM.NS", "AMBUJACEM.NS", "ADANIGREEN.NS",
    "ADANITRANS.NS", "BAJAJHLDNG.NS", "SBILIFE.NS", "ICICIPRULI.NS", "ICICIGI.NS",
    "HDFCLIFE.NS", "APOLLOHOSP.NS", "PEL.NS", "LUPIN.NS", "MUTHOOTFIN.NS",
    "MFSL.NS", "CHOLAFIN.NS", "AUROPHARMA.NS", "SRF.NS", "TORNTPHARM.NS",
    "PIIND.NS", "ALKEM.NS", "ZYDUSLIFE.NS", "GLAND.NS", "AARTIIND.NS",
    "NAVINFLUOR.NS", "IPCALAB.NS", "METROPOLIS.NS", "FORTIS.NS", "LALPATHLAB.NS",
    "ASTRAL.NS", "CROMPTON.NS", "KEI.NS", "POLYCAB.NS", "VGUARD.NS",
    "PGHH.NS", "GODREJCP.NS", "COLPAL.NS", "MARICO.NS", "UBL.NS",
    "PVRINOX.NS", "INDIGO.NS", "IRCTC.NS", "CONCOR.NS", "GAIL.NS",
    "BEL.NS", "BHEL.NS", "IRFC.NS", "NHPC.NS", "NALCO.NS",
    "TRENT.NS", "TATAELXSI.NS", "BOSCHLTD.NS", "ABB.NS", "SCHAEFFLER.NS",
    "SKFINDIA.NS", "THERMAX.NS", "VOLTAS.NS", "CUMMINSIND.NS", "TIMKEN.NS"]

# Load price data
symbol_data = {}
for ticker in tickers:
    file_path = os.path.join(data_folder, f"{ticker}.csv")
    if not os.path.exists(file_path):
        continue
    df = pd.read_csv(file_path, skiprows=[1])
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    if 'Close' not in df.columns:
        continue
    close_df = df[['Close']].copy()
    close_df.columns = [ticker]
    symbol_data[ticker] = close_df

# Merge price data
prices = pd.concat(symbol_data.values(), axis=1).sort_index()
prices.index = pd.to_datetime(prices.index)

# Filter prices to between 2010 and 2025
prices = prices.loc[(prices.index >= "2010-01-01") & (prices.index <= "2025-07-01")]

# Compute indicators
roc6 = prices.pct_change(roc_short_period, fill_method=None)
roc12 = prices.pct_change(roc_long_period, fill_method=None)
volatility = prices.pct_change(fill_method=None).rolling(volatility_lookback).std()

roc6.dropna(how='all', inplace=True)
roc12.dropna(how='all', inplace=True)
volatility.dropna(how='all', inplace=True)

# Benchmark
benchmark_symbol = tickers[0]
benchmark_ma = prices[benchmark_symbol].rolling(200).mean()

# Helper
def ensure_timestamp(date):
    if isinstance(date, pd.Timestamp):
        return date
    try:
        return pd.Timestamp(date)
    except Exception:
        return pd.to_datetime(str(date))

# Performance metrics functions
def calculate_drawdown(portfolio_values):
    """Calculate maximum drawdown"""
    peak = portfolio_values.expanding().max()
    drawdown = (portfolio_values - peak) / peak
    return drawdown.min()

def calculate_cagr(portfolio_values):
    """Calculate Compound Annual Growth Rate"""
    total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
    years = (portfolio_values.index[-1] - portfolio_values.index[0]).days / 365.25
    return (1 + total_return) ** (1 / years) - 1

def calculate_sharpe_ratio(portfolio_values, risk_free_rate=0.05):
    """Calculate Sharpe ratio"""
    returns = portfolio_values.pct_change().dropna()
    excess_returns = returns - risk_free_rate/252  # Daily risk-free rate
    return excess_returns.mean() / excess_returns.std() * np.sqrt(252)

def calculate_win_rate(portfolio_values):
    """Calculate win rate (percentage of positive monthly returns)"""
    monthly_returns = portfolio_values.resample('M').last().pct_change().dropna()
    return (monthly_returns > 0).mean()

# Initialize state
portfolio = {s: 0 for s in prices.columns}
cash = start_cash
portfolio_value = []
monthly_allocations = []
last_month = -1
first_rebalance = True

# Backtest loop
for date, row in prices.iterrows():
    date = ensure_timestamp(date)
    ma_val = benchmark_ma.get(date, np.nan)

    if pd.isna(ma_val):
        portfolio_value.append((date, cash))
        continue

    month = date.month
    if last_month != month:
        last_month = month

        candidates = []
        for sym in prices.columns:
            try:
                v = volatility.at[date, sym]
                r6 = roc6.at[date, sym]
                r12 = roc12.at[date, sym]
            except KeyError:
                continue
            if np.isnan(v) or np.isnan(r6) or np.isnan(r12):
                continue
            avg_roc = (r6 + r12) / 2
            risk_adjusted = avg_roc / v if v != 0 else 0
            if risk_adjusted > 0:
                candidates.append((sym, risk_adjusted))

        if len(candidates) < selected_symbol_count:
            print(f"[{date.date()}] Not enough candidates ({len(candidates)}). Holding cash: ₹{cash:.2f}")
            monthly_allocations.append((date, {'CASH': cash}))
            # Don't liquidate when not rebalancing - preserve current portfolio
        else:
            # Only liquidate when we're actually going to rebalance
            transaction_cost = 0
            if not first_rebalance:
                print(f"DEBUG: Liquidating portfolio on {date.date()}")
                print(f"DEBUG: Portfolio before liquidation: {[(s, portfolio[s]) for s in prices.columns if portfolio[s] > 0]}")
                liquidation_value = sum([
                    portfolio[s] * row[s]
                    if not np.isnan(row[s]) else 0
                    for s in prices.columns
                ])
                # Transaction cost for selling
                transaction_cost += liquidation_value * (transaction_cost_rate / 2)
                cash = liquidation_value - (liquidation_value * (transaction_cost_rate / 2))
                print(f"DEBUG: Cash after liquidation: ₹{cash:.2f} (after sell cost: ₹{liquidation_value * (transaction_cost_rate / 2):.2f})")
            portfolio = {s: 0 for s in prices.columns}
            
            top = sorted(candidates, key=lambda x: x[1], reverse=True)[:selected_symbol_count]
            total_score = sum(score for _, score in top)
            if total_score <= 0:
                print(f"[{date.date()}] All scores non-positive. Holding cash: ₹{cash:.2f}")
                monthly_allocations.append((date, {'CASH': cash}))
                # Don't reset cash to 0 when holding cash
            else:
                total_value = cash
                print(f"[{date.date()}] Rebalancing with ₹{total_value:.2f}")
                
                # Risk-off mode: allocate more to top performers
                if risk_off_mode:
                    # Use exponential weighting for top performers
                    weights = np.exp([score for _, score in top])
                    weights = weights / weights.sum()
                else:
                    # Equal weighting
                    weights = np.ones(len(top)) / len(top)
                
                current_allocations = {}
                buy_cost = 0
                for i, (sym, score) in enumerate(top):
                    alloc = total_value * weights[i]
                    if not np.isnan(row[sym]):
                        portfolio[sym] = alloc / row[sym]
                        current_allocations[sym] = alloc
                        # Transaction cost for buying
                        buy_cost += alloc * (transaction_cost_rate / 2)
                        print(f"  → Allocated ₹{alloc:.2f} to {sym} at ₹{row[sym]:.2f} = {portfolio[sym]:.3f} shares")
                # Deduct buy transaction cost from cash
                cash = -buy_cost
                transaction_cost += buy_cost
                print(f"  → Transaction cost (buy): ₹{buy_cost:.2f}")
                monthly_allocations.append((date, current_allocations))
                first_rebalance = False
                print(f"  → Total transaction cost this rebalance: ₹{transaction_cost:.2f}")

    # Portfolio value update
    value = cash + sum([
        portfolio[s] * row[s]
        if not np.isnan(row[s]) else 0
        for s in prices.columns
    ])
    portfolio_value.append((date, value))
    
    # Debug: Print portfolio value every 100 days
    if len(portfolio_value) % 100 == 0:
        print(f"Debug - Date: {date.date()}, Cash: ₹{cash:.2f}, Portfolio Value: ₹{value:.2f}")
        if value > 0:
            print(f"  Holdings: {[(s, portfolio[s]) for s in prices.columns if portfolio[s] > 0]}")

# Save and plot
portfolio_value_df = pd.DataFrame(portfolio_value)
portfolio_value_df.columns = ["Date", "PortfolioValue"]
portfolio_value_df.set_index("Date", inplace=True)
print(portfolio_value_df.tail())

# Calculate performance metrics
print("\n" + "="*50)
print("PERFORMANCE METRICS")
print("="*50)

# Basic metrics
initial_value = portfolio_value_df.iloc[0]['PortfolioValue']
final_value = portfolio_value_df.iloc[-1]['PortfolioValue']
total_return = (final_value / initial_value - 1) * 100

print(f"Initial Value: ₹{initial_value:,.2f}")
print(f"Final Value: ₹{final_value:,.2f}")
print(f"Total Return: {total_return:.2f}%")

# Advanced metrics
max_drawdown = calculate_drawdown(portfolio_value_df['PortfolioValue'])
cagr = calculate_cagr(portfolio_value_df['PortfolioValue'])
sharpe = calculate_sharpe_ratio(portfolio_value_df['PortfolioValue'])
win_rate = calculate_win_rate(portfolio_value_df['PortfolioValue'])

print(f"Maximum Drawdown: {max_drawdown:.2%}")
print(f"CAGR: {cagr:.2%}")
print(f"Sharpe Ratio: {sharpe:.2f}")
print(f"Win Rate: {win_rate:.2%}")

# --- PLOTTING FUNCTIONS ---
PLOT_DIR = 'plots'
os.makedirs(PLOT_DIR, exist_ok=True)

# 1. Portfolio Value Over Time
portfolio_series = portfolio_value_df['PortfolioValue']
plt.figure(figsize=(12,6))
plt.plot(portfolio_series.index, portfolio_series, color='#0072B2', linewidth=2, label='Portfolio Value')
plt.fill_between(portfolio_series.index, portfolio_series, color='#0072B2', alpha=0.1)
plt.title('Portfolio Value Over Time', fontsize=16, color='#0072B2')
plt.ylabel('Value (₹)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'portfolio_value.png'))
plt.close()

# 2. Drawdown Over Time
peak = portfolio_series.expanding().max()
drawdown = (portfolio_series - peak) / peak * 100
plt.figure(figsize=(12,6))
plt.fill_between(portfolio_series.index, drawdown, 0, alpha=0.4, color='#CC6677')
plt.plot(portfolio_series.index, drawdown, color='#CC6677', linewidth=1.5)
plt.title('Drawdown Over Time', fontsize=16, color='#CC6677')
plt.ylabel('Drawdown (%)')
plt.grid(True, alpha=0.3)
max_dd_idx = drawdown.idxmin()
plt.scatter([max_dd_idx], [drawdown.min()], color='black', s=60, zorder=5, label='Max Drawdown')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'drawdown.png'))
plt.close()

# 3. Pie Chart of Latest Allocation
if monthly_allocations:
    last_date, last_alloc = monthly_allocations[-1]
    alloc_series = pd.Series(last_alloc)
    alloc_series = alloc_series[alloc_series > 0]
    if not isinstance(alloc_series, pd.Series):
        alloc_series = pd.Series(alloc_series)
    plt.figure(figsize=(8,8))
    labels = [str(x) for x in alloc_series.index.tolist()]
    color_map = plt.get_cmap('tab20')
    colors = [color_map(i / max(1, len(alloc_series)-1)) for i in range(len(alloc_series))]
    plt.pie(alloc_series.to_numpy(), labels=labels, autopct='%1.1f%%', colors=colors, startangle=140)
    plt.title(f'Portfolio Allocation Pie Chart ({last_date.date()})', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'allocation_pie.png'))
    plt.close()

# 4. Allocation Heatmap
if monthly_allocations:
    allocation_data = [alloc for _, alloc in monthly_allocations]
    allocation_dates = [date for date, _ in monthly_allocations]
    allocation_df = pd.DataFrame(allocation_data)
    allocation_df.index = allocation_dates
    allocation_df = allocation_df.fillna(0)
    allocation_pct = allocation_df.div(allocation_df.sum(axis=1), axis=0) * 100
    plt.figure(figsize=(16,8))
    sns.heatmap(allocation_pct.T, cmap=plt.get_cmap('plasma'), cbar_kws={'label': 'Allocation %'})
    plt.title('Monthly Allocation Heatmap', fontsize=16, color='#D55E00')
    plt.ylabel('Assets')
    plt.xlabel('Months')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'allocation_heatmap.png'))
    plt.close()

# 5. Monthly Returns Histogram
monthly_returns = portfolio_value_df['PortfolioValue'].resample('M').last().pct_change().dropna() * 100
plt.figure(figsize=(10,6))
n, bins, patches = plt.hist(monthly_returns, bins=20, alpha=0.8, color='gray', edgecolor='black')
n = np.array(n)
norm = mcolors.Normalize(vmin=float(min(monthly_returns)), vmax=float(max(monthly_returns)))
cmap = plt.get_cmap('coolwarm')
if isinstance(patches, list):
    for c, p in zip(bins[:-1], patches):
        plt.setp(p, 'facecolor', cmap(norm(float(c))))
plt.axvline(monthly_returns.mean(), color='green', linestyle='--', label=f'Mean: {monthly_returns.mean():.2f}%')
plt.axvline(monthly_returns.median(), color='blue', linestyle=':', label=f'Median: {monthly_returns.median():.2f}%')
plt.axvline(monthly_returns.std(), color='purple', linestyle='-.', label=f'Std: {monthly_returns.std():.2f}%')
plt.title('Monthly Returns Distribution', fontsize=16, color='#009E73')
plt.xlabel('Monthly Return (%)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)
best_month = monthly_returns.idxmax()
worst_month = monthly_returns.idxmin()
max_n = float(max(n)) if len(n) > 0 else 1.0
plt.annotate(f'Best: {monthly_returns.max():.2f}%', xy=(float(monthly_returns.max()), max_n),
    xytext=(float(monthly_returns.max()), max_n*0.8), arrowprops=dict(facecolor='green', shrink=0.05), color='green', fontsize=10)
plt.annotate(f'Worst: {monthly_returns.min():.2f}%', xy=(float(monthly_returns.min()), max_n),
    xytext=(float(monthly_returns.min()), max_n*0.6), arrowprops=dict(facecolor='red', shrink=0.05), color='red', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'monthly_returns_hist.png'))
plt.close()

# 6. Rolling Sharpe Ratio (12-month window)
rolling_sharpe = monthly_returns.rolling(12).mean() / monthly_returns.rolling(12).std()
plt.figure(figsize=(12,6))
plt.plot(rolling_sharpe.index, rolling_sharpe, color='#E69F00', linewidth=2)
plt.title('Rolling 12-Month Sharpe Ratio', fontsize=16, color='#E69F00')
plt.ylabel('Sharpe Ratio')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'rolling_sharpe.png'))
plt.close()

# 7. Rolling Volatility (12-month window)
rolling_vol = monthly_returns.rolling(12).std()
plt.figure(figsize=(12,6))
plt.plot(rolling_vol.index, rolling_vol, color='#56B4E9', linewidth=2)
plt.title('Rolling 12-Month Volatility', fontsize=16, color='#56B4E9')
plt.ylabel('Volatility (%)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'rolling_volatility.png'))
plt.close()

# 8. Regression Plot: Returns vs. Volatility
returns_vol = pd.DataFrame({'returns': monthly_returns, 'volatility': monthly_returns.rolling(12).std()})
returns_vol = returns_vol.dropna()
plt.figure(figsize=(10,6))
sns.regplot(x='volatility', y='returns', data=returns_vol, scatter_kws={'color':'#0072B2'}, line_kws={'color':'#D55E00'})
plt.title('Regression: Returns vs. Volatility', fontsize=16, color='#D55E00')
plt.xlabel('12M Rolling Volatility (%)')
plt.ylabel('Monthly Return (%)')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'regression_returns_volatility.png'))
plt.close()

# 9. Correlation Heatmap (last 2 years)
if len(prices) > 0:
    corr_window = prices.last('730D').corr()
    plt.figure(figsize=(16,12))
    sns.heatmap(corr_window, cmap=plt.get_cmap('coolwarm'), center=0, annot=False, fmt='.2f', cbar_kws={'label': 'Correlation'})
    plt.title('Asset Correlation Heatmap (Last 2 Years)', fontsize=16, color='#009E73')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'correlation_heatmap.png'))
    plt.close()
