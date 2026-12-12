"""Data loading and feature engineering for BTC/USDT time series."""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import StandardScaler

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

INTERVAL_DELTAS = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(weeks=1),
}

FEATURE_COLUMNS = [
    "log_ret_1",
    "log_ret_3",
    "log_ret_7",
    "ema_ratio_12",
    "ema_ratio_26",
    "volatility_14",
]


def fetch_btcusdt_klines(
    interval: str = "1d",
    total_candles: int = 1500,
    symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    """Fetch historical OHLCV klines from Binance public API with pagination."""
    if interval not in INTERVAL_DELTAS:
        raise ValueError(
            f"Unsupported interval '{interval}'. Choose from: {list(INTERVAL_DELTAS)}"
        )

    all_rows = []
    end_time = None
    remaining = total_candles

    while remaining > 0:
        limit = min(1000, remaining)
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if end_time is not None:
            params["endTime"] = end_time

        resp = None
        last_err = None
        for endpoint in BINANCE_ENDPOINTS:
            try:
                r = requests.get(endpoint, params=params, timeout=15)
                r.raise_for_status()
                resp = r.json()
                break
            except Exception as exc:
                last_err = exc

        if resp is None:
            raise RuntimeError(f"Failed to fetch {symbol} data from Binance: {last_err}")

        if not resp:
            break

        all_rows = resp + all_rows
        earliest_open_time = resp[0][0]
        end_time = earliest_open_time - 1
        remaining -= len(resp)

        if len(resp) < limit:
            break
        time.sleep(0.1)

    if not all_rows:
        raise RuntimeError(f"No kline data returned for {symbol} ({interval}).")

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
    return df.iloc[-total_candles:]


def compute_close_features(close_series: pd.Series) -> pd.DataFrame:
    """Compute stationary features derived solely from the close price series."""
    close = close_series.astype(float)
    log_close = np.log(close)

    feats = pd.DataFrame(index=close.index)
    feats["log_ret_1"] = log_close.diff(1)
    feats["log_ret_3"] = log_close.diff(3)
    feats["log_ret_7"] = log_close.diff(7)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    feats["ema_ratio_12"] = (close / ema12) - 1.0
    feats["ema_ratio_26"] = (close / ema26) - 1.0
    feats["volatility_14"] = feats["log_ret_1"].rolling(window=14).std()
    return feats


def build_sequences(
    close_series: pd.Series,
    seq_len: int = 30,
    train_ratio: float = 0.85,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DatetimeIndex,
    np.ndarray,
    StandardScaler,
    StandardScaler,
    pd.DataFrame,
]:
    """Create scaled sliding-window sequences without train/test leakage.

    Target at index i is the next-step log return: log(close[i+1] / close[i]).
    """
    feats = compute_close_features(close_series)
    next_log_ret = np.log(close_series).diff(1).shift(-1)

    valid_mask = feats.notna().all(axis=1) & next_log_ret.notna()
    feats_valid = feats.loc[valid_mask, FEATURE_COLUMNS]
    targets_valid = next_log_ret.loc[valid_mask]
    closes_valid = close_series.loc[valid_mask]

    n_samples = len(feats_valid) - seq_len + 1
    if n_samples < 50:
        raise ValueError(
            f"Not enough valid samples ({n_samples}) for seq_len={seq_len}. "
            "Increase total_candles or decrease seq_len."
        )

    split_idx = int(n_samples * train_ratio)
    feature_end_train = split_idx + seq_len - 1

    x_scaler = StandardScaler()
    x_scaler.fit(feats_valid.iloc[:feature_end_train].values)

    y_scaler = StandardScaler()
    y_scaler.fit(targets_valid.iloc[seq_len - 1 : split_idx + seq_len - 1].values.reshape(-1, 1))

    x_scaled = x_scaler.transform(feats_valid.values)
    y_scaled = y_scaler.transform(targets_valid.values.reshape(-1, 1)).ravel()

    X, y = [], []
    pred_timestamps = []
    base_closes = []

    idx_list = feats_valid.index
    close_vals = closes_valid.values
    # Timestamp of the predicted target is the next candle's timestamp
    all_idx = close_series.index
    ts_to_pos = {ts: pos for pos, ts in enumerate(all_idx)}

    for i in range(n_samples):
        end_i = i + seq_len - 1
        X.append(x_scaled[i : end_i + 1])
        y.append(y_scaled[end_i])
        base_closes.append(close_vals[end_i])

        pos = ts_to_pos[idx_list[end_i]]
        pred_timestamps.append(all_idx[pos + 1])

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    base_closes_arr = np.array(base_closes, dtype=np.float64)
    ts_index = pd.DatetimeIndex(pred_timestamps)

    return (
        X_arr[:split_idx],
        y_arr[:split_idx],
        X_arr[split_idx:],
        y_arr[split_idx:],
        ts_index,
        base_closes_arr,
        x_scaler,
        y_scaler,
        feats_valid,
    )
