import yfinance as yf
import pandas as pd
import os

# List of Indian NSE companies
tickers = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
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
    "SKFINDIA.NS", "THERMAX.NS", "VOLTAS.NS", "CUMMINSIND.NS", "TIMKEN.NS"
]
# Set your data range
start_date = "2005-01-01"
end_date = "2025-07-01"

# Create folder to store data
data_folder = "data"
os.makedirs(data_folder, exist_ok=True)

# Download data for each ticker
for ticker in tickers:
    print(f"Downloading data for {ticker}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        if not data.empty:
            data.reset_index(inplace=True)  # Keep Date as column instead of index
            data.to_csv(os.path.join(data_folder, f"{ticker}.csv"), index=False)
            print(f"Saved {ticker}.csv ✅")
        else:
            print(f"No data found for {ticker} ❌")
    except Exception as e:
        print(f"Failed to download {ticker}: {e}")

print("\nAll data downloaded successfully ✅✅")
