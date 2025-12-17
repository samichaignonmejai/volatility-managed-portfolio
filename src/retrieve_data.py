import pandas as pd
import yfinance as yf

def load_monthly_data(ticker, start, end):
    prices = yf.download(
        ticker, start=start, end=end, progress=False, auto_adjust=False
    )['Adj Close'].squeeze()

    daily_returns = prices.pct_change().dropna()
    daily_df = pd.DataFrame({'daily_return': daily_returns})

    monthly = pd.DataFrame(index=daily_df.resample('ME').mean().index)

    monthly['realized_variance'] = daily_df['daily_return'].resample('ME').apply(
        lambda x: (x ** 2).sum()
    )

    monthly['monthly_return'] = daily_df['daily_return'].resample('ME').apply(
        lambda x: (1 + x).prod() - 1
    )

    monthly['target_next_variance'] = monthly['realized_variance'].shift(-1)
    monthly['lag_variance_1'] = monthly['realized_variance']
    monthly['lag_variance_3'] = monthly['realized_variance'].rolling(3).mean()
    monthly['lag_return_1'] = monthly['monthly_return']

    return monthly.dropna()
