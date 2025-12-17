import xgboost as xgb
import pandas as pd

def forecast_variance(data, min_training_window=60):
    features = ['lag_variance_1', 'lag_variance_3', 'lag_return_1']
    target = 'target_next_variance'

    X = data[features]
    y = data[target]

    predictions = pd.Series(index=data.index[min_training_window:], dtype=float)

    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        objective='reg:squarederror',
        n_jobs=-1,
        random_state=42
    )

    for t in range(min_training_window, len(data)):
        model.fit(X.iloc[:t], y.iloc[:t])
        predictions.iloc[t - min_training_window] = max(
            model.predict(X.iloc[t:t+1])[0], 1e-6
        )

    return predictions

def compute_asset_returns(data, predicted_variance):
    df = data.loc[predicted_variance.index].copy()
    df['predicted_variance'] = predicted_variance

    df['raw_weight_ml'] = 1.0 / df['predicted_variance']
    df['raw_weight_paper'] = 1.0 / df['lag_variance_1']

    df['next_return'] = df['monthly_return'].shift(-1)
    df = df.dropna()

    df['ml_unscaled_return'] = df['raw_weight_ml'] * df['next_return']
    df['paper_unscaled_return'] = df['raw_weight_paper'] * df['next_return']

    ml_volatility = df['ml_unscaled_return'].expanding().std()
    paper_volatility = df['paper_unscaled_return'].expanding().std()
    buy_hold_volatility = df['next_return'].expanding().std()

    scaling_ml = (buy_hold_volatility / ml_volatility).shift(1)
    scaling_paper = (buy_hold_volatility / paper_volatility).shift(1)

    returns = pd.DataFrame(index=df.index)
    returns['ml'] = scaling_ml * df['ml_unscaled_return']
    returns['paper'] = scaling_paper * df['paper_unscaled_return']
    returns['buy_hold'] = df['next_return']

    return returns.dropna()


def aggregate_equal_weight(asset_returns):
    combined = pd.concat(asset_returns.values(), axis=1, keys=asset_returns.keys())

    aggregated = pd.DataFrame(index=combined.index)
    aggregated['Equally-Weighted'] = combined.xs('buy_hold', level=1, axis=1).mean(axis=1)
    aggregated['Moreira-Muir'] = combined.xs('paper', level=1, axis=1).mean(axis=1)
    aggregated['ML-Vol-Managed'] = combined.xs('ml', level=1, axis=1).mean(axis=1)

    return aggregated.dropna()
