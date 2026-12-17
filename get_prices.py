# Downloads daily adjusted closes for ~100 long-history S&P 500 stocks, 2005 to today.
import yfinance as yf

TICKERS = """AAPL MSFT AMZN NVDA GOOGL JPM JNJ XOM PG HD CVX MRK PFE KO PEP WMT BAC CSCO ORCL INTC
ADBE CRM ABT TMO DHR MCD NKE COST UNH LLY AMGN BMY MDT HON UNP UPS CAT DE MMM GE
IBM TXN QCOM AMD MU AMAT LRCX ADI KLAC T VZ CMCSA DIS NFLX SBUX LOW TGT BKNG GS MS
C WFC AXP USB PNC SCHW BLK SPGI MMC AON CB TRV AIG MET PRU ALL COP EOG SLB OXY
HAL DVN NEE DUK SO D AEP EXC ED XEL LIN APD SHW ECL NEM CL KMB GIS HSY MO
ADP PAYX EMR ETN ITW PH GD LMT NOC BA""".split()

px = yf.download(TICKERS, start="2005-01-01", auto_adjust=True, progress=True)["Close"]
px = px.dropna(axis=1, thresh=int(0.95 * len(px)))  # drop tickers missing much history
px.to_csv("data/stock_prices.csv")
print(px.shape, "-> data/stock_prices.csv")
