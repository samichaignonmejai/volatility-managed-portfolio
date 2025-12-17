from src.processing import forecast_variance, compute_asset_returns, aggregate_equal_weight
from src.retrieve_data import load_monthly_data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


if __name__ == "__main__":

    tickers = ['GE', 'KO', 'JNJ', 'PG', 'DIS', 'PEP', 'BA', 'CAT', 'CVX']
    start_date = '2000-01-01'
    end_date = '2025-10-31'

    asset_returns = {}

    for ticker in tickers:
        monthly_data = load_monthly_data(ticker, start_date, end_date)
        predicted_variance = forecast_variance(monthly_data)
        asset_returns[ticker] = compute_asset_returns(monthly_data, predicted_variance)

    portfolio_returns = aggregate_equal_weight(asset_returns)

    performance = pd.DataFrame(index=['Annual Return', 'Annual Volatility', 'Sharpe'])

    for column in portfolio_returns:
        annual_return = portfolio_returns[column].mean() * 12
        annual_volatility = portfolio_returns[column].std() * np.sqrt(12)
        performance[column] = [annual_return, annual_volatility, annual_return / annual_volatility]

    print(performance.T)

    (1 + portfolio_returns).cumprod().plot(figsize=(10, 6), grid=True)
    plt.title("Volatility-Managed Portfolio Comparison")
    plt.ylabel("Cumulative Return")
    plt.savefig('empirical_evidence.pdf', format="pdf")
    plt.show()
    
