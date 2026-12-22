"""
Stock Price Prediction App (Streamlit + scikit-learn + yfinance + Plotly)

Run locally:
    pip install streamlit yfinance pandas numpy scikit-learn plotly
    streamlit run stock_price_predictor.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price Prediction Model")
st.caption(
    "Fetch historical market data, engineer technical indicators, backtest a "
    "time-series-safe ML model, and generate an iterative multi-day forecast."
)
st.info(
    "**Educational Use Only:** Stock markets are noisy and influenced by news, "
    "macro events, and sentiment not captured in price history. Do not use "
    "model outputs as financial advice.",
    icon="ℹ️",
)


# ---------------------------------------------------------------------------
# Data loading & feature engineering
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_data(ticker: str, period: str) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance and normalize columns."""
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty:
        return df

    # Handle MultiIndex columns returned by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create leak-free technical indicators to predict next-day percentage return.
    Predicting returns (rather than raw prices) allows tree and linear models
    to generalize even when a stock hits new all-time highs or lows.
    """
    feat = df.copy()
    close = feat["Close"]

    # Returns & lagged returns
    feat["return_1d"] = close.pct_change(1)
    feat["return_3d"] = close.pct_change(3)
    feat["return_5d"] = close.pct_change(5)
    feat["return_10d"] = close.pct_change(10)

    # Moving averages & relative distance from price
    for w in (5, 10, 20, 50):
        sma = close.rolling(w).mean()
        feat[f"sma_{w}"] = sma
        feat[f"close_to_sma_{w}"] = (close / sma) - 1.0

    # Volatility & intraday range
    feat["volatility_10d"] = feat["return_1d"].rolling(10).std()
    feat["volatility_20d"] = feat["return_1d"].rolling(20).std()
    feat["hl_range"] = (feat["High"] - feat["Low"]) / close
    feat["oc_change"] = (feat["Close"] - feat["Open"]) / feat["Open"]

    # Momentum indicators: RSI & MACD
    feat["rsi_14"] = compute_rsi(close, 14)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    feat["macd"] = (ema_12 - ema_26) / close
    feat["macd_signal"] = feat["macd"].ewm(span=9, adjust=False).mean()

    # Volume ratio
    vol_ma = feat["Volume"].rolling(20).mean().replace(0, np.nan)
    feat["volume_ratio_20d"] = feat["Volume"] / vol_ma

    # Calendar features
    feat["day_of_week"] = feat.index.dayofweek

    # Target: next trading day's percentage return
    feat["target_next_return"] = close.pct_change(1).shift(-1)

    feature_cols = [
        "return_1d",
        "return_3d",
        "return_5d",
        "return_10d",
        "close_to_sma_5",
        "close_to_sma_10",
        "close_to_sma_20",
        "close_to_sma_50",
        "volatility_10d",
        "volatility_20d",
        "hl_range",
        "oc_change",
        "rsi_14",
        "macd",
        "macd_signal",
        "volume_ratio_20d",
        "day_of_week",
    ]
    return feat, feature_cols


def build_model(model_name: str, random_state: int = 42):
    """Return a configured scikit-learn estimator or pipeline."""
    if model_name == "Ridge Regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        )
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=-1,
        )
    return GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=random_state,
    )


def iterative_forecast(
    model,
    history_df: pd.DataFrame,
    feature_cols: list[str],
    horizon_days: int,
    residual_std: float,
) -> pd.DataFrame:
    """
    Generate a multi-step business-day forecast by iteratively predicting the
    next-day return, appending the synthetic OHLCV row, and recomputing features.
    """
    sim_df = history_df.copy()
    future_dates = pd.bdate_range(
        start=sim_df.index[-1] + pd.offsets.BDay(1),
        periods=horizon_days,
    )

    records = []
    avg_vol = float(sim_df["Volume"].tail(20).mean())

    for step, next_date in enumerate(future_dates, start=1):
        feat_df, _ = build_features(sim_df)
        latest_features = feat_df[feature_cols].iloc[[-1]].ffill().bfill()
        pred_return = float(model.predict(latest_features)[0])
        # Clip extreme single-day simulated moves for numerical stability
        pred_return = float(np.clip(pred_return, -0.15, 0.15))

        prev_close = float(sim_df["Close"].iloc[-1])
        pred_close = prev_close * (1.0 + pred_return)

        # Uncertainty band widens with sqrt(step)
        band_pct = 1.96 * residual_std * np.sqrt(step)
        lower_bound = pred_close * max(0.0, 1.0 - band_pct)
        upper_bound = pred_close * (1.0 + band_pct)

        records.append(
            {
                "Date": next_date,
                "Predicted Close": pred_close,
                "Predicted Daily Change (%)": pred_return * 100.0,
                "Lower 95% Band": lower_bound,
                "Upper 95% Band": upper_bound,
            }
        )

        new_row = pd.DataFrame(
            {
                "Open": [prev_close],
                "High": [max(prev_close, pred_close)],
                "Low": [min(prev_close, pred_close)],
                "Close": [pred_close],
                "Volume": [avg_vol],
            },
            index=[next_date],
        )
        sim_df = pd.concat([sim_df, new_row])

    return pd.DataFrame(records).set_index("Date")


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")

    preset_tickers = [
        "AAPL",
        "MSFT",
        "NVDA",
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "Custom...",
    ]
    selected_preset = st.selectbox("Stock Ticker", preset_tickers, index=0)
    if selected_preset == "Custom...":
        ticker = st.text_input(
            "Enter Yahoo Finance Ticker",
            value="GOOGL",
            help="Use exchange suffixes for non-US stocks (e.g., HDFCBANK.NS, SBIN.NS, VOD.L).",
        ).strip().upper()
    else:
        ticker = selected_preset

    period = st.selectbox(
        "Historical Window",
        options=["1y", "2y", "5y", "10y"],
        index=2,
    )

    model_name = st.selectbox(
        "Model",
        options=["Ridge Regression", "Random Forest", "Gradient Boosting"],
        index=0,
    )

    train_ratio = st.slider(
        "Train / Test Split (%)",
        min_value=60,
        max_value=90,
        value=80,
        step=5,
    )

    forecast_days = st.slider(
        "Forecast Horizon (Trading Days)",
        min_value=1,
        max_value=30,
        value=10,
    )

    run_button = st.button("Train & Forecast", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
if not ticker:
    st.warning("Enter a valid ticker symbol in the sidebar to begin.")
    st.stop()

with st.spinner(f"Fetching {period} of market data for {ticker}..."):
    raw_df = load_stock_data(ticker, period)

if raw_df.empty or len(raw_df) < 100:
    st.error(
        f"Not enough historical data found for **{ticker}**. Check the ticker "
        "symbol (include `.NS` or `.BO` for Indian exchanges) or choose a longer window."
    )
    st.stop()

feat_df, feature_cols = build_features(raw_df)
model_df = feat_df.dropna(subset=feature_cols + ["target_next_return"]).copy()

split_idx = int(len(model_df) * (train_ratio / 100.0))
train_df = model_df.iloc[:split_idx]
test_df = model_df.iloc[split_idx:]

if len(train_df) < 50 or len(test_df) < 10:
    st.error("Insufficient rows for the selected train/test split. Try a longer period.")
    st.stop()

X_train, y_train = train_df[feature_cols], train_df["target_next_return"]
X_test, y_test = test_df[feature_cols], test_df["target_next_return"]

with st.spinner(f"Training {model_name} on {len(train_df):,} trading days..."):
    model = build_model(model_name)
    model.fit(X_train, y_train)

# Convert predicted next-day returns back into predicted next-day closing prices
pred_returns_test = model.predict(X_test)
actual_next_close = test_df["Close"] * (1.0 + y_test)
pred_next_close = test_df["Close"] * (1.0 + pred_returns_test)
naive_next_close = test_df["Close"]  # Baseline: tomorrow's price = today's price

rmse = float(np.sqrt(mean_squared_error(actual_next_close, pred_next_close)))
naive_rmse = float(np.sqrt(mean_squared_error(actual_next_close, naive_next_close)))
mae = float(mean_absolute_error(actual_next_close, pred_next_close))
mape = float(np.mean(np.abs((actual_next_close - pred_next_close) / actual_next_close)) * 100.0)
dir_acc = float(np.mean(np.sign(pred_returns_test) == np.sign(y_test)) * 100.0)
residual_std = float(np.std(y_test - pred_returns_test))

# Refit on all available labeled data before forecasting future days
full_model = build_model(model_name)
full_model.fit(model_df[feature_cols], model_df["target_next_return"])
forecast_df = iterative_forecast(
    model=full_model,
    history_df=raw_df,
    feature_cols=feature_cols,
    horizon_days=forecast_days,
    residual_std=residual_std,
)

# ---------------------------------------------------------------------------
# KPI summary row
# ---------------------------------------------------------------------------
latest_close = float(raw_df["Close"].iloc[-1])
final_pred = float(forecast_df["Predicted Close"].iloc[-1])
expected_move_pct = ((final_pred / latest_close) - 1.0) * 100.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Latest Close", f"{latest_close:,.2f}")
col2.metric(
    f"{forecast_days}d Forecast",
    f"{final_pred:,.2f}",
    f"{expected_move_pct:+.2f}%",
)
col3.metric(
    "Test RMSE",
    f"{rmse:,.2f}",
    delta=f"{rmse - naive_rmse:+.2f} vs naive",
    delta_color="inverse",
)
col4.metric("Test MAPE", f"{mape:.2f}%")
col5.metric("Directional Accuracy", f"{dir_acc:.1f}%")

# ---------------------------------------------------------------------------
# Main price & forecast chart
# ---------------------------------------------------------------------------
st.subheader(f"{ticker} Historical Price, Backtest & {forecast_days}-Day Forecast")

# Align next-day test predictions to the target date (next row's index)
test_plot_dates = test_df.index

fig = go.Figure()

# Historical close
fig.add_trace(
    go.Scatter(
        x=raw_df.index,
        y=raw_df["Close"],
        name="Actual Close",
        line=dict(color="#1f77b4", width=2),
    )
)

# Moving averages
fig.add_trace(
    go.Scatter(
        x=feat_df.index,
        y=feat_df["sma_20"],
        name="SMA 20",
        line=dict(color="#ff7f0e", width=1.2, dash="dot"),
        opacity=0.75,
    )
)
fig.add_trace(
    go.Scatter(
        x=feat_df.index,
        y=feat_df["sma_50"],
        name="SMA 50",
        line=dict(color="#9467bd", width=1.2, dash="dot"),
        opacity=0.75,
    )
)

# Test-set predicted prices
fig.add_trace(
    go.Scatter(
        x=test_plot_dates,
        y=pred_next_close,
        name="Backtest Prediction (1-Step Ahead)",
        line=dict(color="#2ca02c", width=1.8),
        opacity=0.85,
    )
)

# Forecast confidence band
fig.add_trace(
    go.Scatter(
        x=list(forecast_df.index) + list(forecast_df.index[::-1]),
        y=list(forecast_df["Upper 95% Band"]) + list(forecast_df["Lower 95% Band"][::-1]),
        fill="toself",
        fillcolor="rgba(214, 39, 40, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="95% Uncertainty Band",
    )
)

# Future forecast line
fig.add_trace(
    go.Scatter(
        x=forecast_df.index,
        y=forecast_df["Predicted Close"],
        name="Future Forecast",
        line=dict(color="#d62728", width=2.5, dash="dash"),
    )
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Price",
    hovermode="x unified",
    height=520,
    margin=dict(l=20, r=20, t=30, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Forecast table & feature importance
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.subheader("Forecast Table")
    display_forecast = forecast_df.copy()
    display_forecast.index = display_forecast.index.strftime("%Y-%m-%d")
    st.dataframe(
        display_forecast.style.format(
            {
                "Predicted Close": "{:,.2f}",
                "Predicted Daily Change (%)": "{:+.2f}%",
                "Lower 95% Band": "{:,.2f}",
                "Upper 95% Band": "{:,.2f}",
            }
        ),
        use_container_width=True,
    )

    csv_bytes = display_forecast.to_csv().encode("utf-8")
    st.download_button(
        label="Download Forecast CSV",
        data=csv_bytes,
        file_name=f"{ticker}_forecast_{forecast_days}d.csv",
        mime="text/csv",
    )

with right_col:
    st.subheader("Top Model Drivers")
    if model_name == "Ridge Regression":
        coefs = full_model.named_steps["model"].coef_
        imp_df = pd.DataFrame(
            {"Feature": feature_cols, "Importance": np.abs(coefs)}
        )
    else:
        imp_df = pd.DataFrame(
            {"Feature": feature_cols, "Importance": full_model.feature_importances_}
        )

    imp_df = imp_df.sort_values("Importance", ascending=True).tail(10)
    imp_fig = go.Figure(
        go.Bar(
            x=imp_df["Importance"],
            y=imp_df["Feature"],
            orientation="h",
            marker_color="#1f77b4",
        )
    )
    imp_fig.update_layout(
        xaxis_title="Relative Importance / |Coefficient|",
        yaxis_title="",
        height=380,
        margin=dict(l=10, r=10, t=10, b=20),
    )
    st.plotly_chart(imp_fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Raw data expander
# ---------------------------------------------------------------------------
with st.expander("View Recent Historical Data"):
    st.dataframe(raw_df.tail(25).sort_index(ascending=False), use_container_width=True)