"""PyTorch Recurrent Neural Network (LSTM / GRU / RNN) for BTC/USDT forecasting."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from data_loader import FEATURE_COLUMNS, INTERVAL_DELTAS, compute_close_features


class BTCRNN(nn.Module):
    """Multi-layer Recurrent Neural Network for next-step log-return prediction."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
    ) -> None:
        super().__init__()
        rnn_type = rnn_type.lower()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}.get(rnn_type)
        if rnn_cls is None:
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'. Use lstm, gru, or rnn.")

        eff_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


@torch.no_grad()
def predict_historical_prices(
    model: BTCRNN,
    X_all: np.ndarray,
    base_closes: np.ndarray,
    timestamps: pd.DatetimeIndex,
    y_scaler: StandardScaler,
    device: torch.device,
) -> pd.Series:
    """Predict 1-step-ahead BTC/USDT prices across all available windows."""
    model.eval()
    x_tensor = torch.tensor(X_all, dtype=torch.float32, device=device)
    pred_scaled = model(x_tensor).cpu().numpy().reshape(-1, 1)
    pred_log_ret = y_scaler.inverse_transform(pred_scaled).ravel()
    pred_prices = base_closes * np.exp(pred_log_ret)
    return pd.Series(pred_prices, index=timestamps, name="predicted_close")


@torch.no_grad()
def forecast_future(
    model: BTCRNN,
    close_history: pd.Series,
    seq_len: int,
    future_steps: int,
    interval: str,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    residual_std: float,
    device: torch.device,
    max_step_log_ret: float = 0.15,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Autoregressively forecast future BTC/USDT prices and ±1σ uncertainty bands."""
    model.eval()
    delta = INTERVAL_DELTAS[interval]

    # Keep enough recent history to compute all rolling/EMA features cleanly
    working_close = close_history.iloc[-max(seq_len + 60, 120) :].copy()
    last_ts = working_close.index[-1]

    future_timestamps = []
    future_prices = []
    upper_band = []
    lower_band = []

    cumulative_log_var = 0.0

    for step in range(1, future_steps + 1):
        feats = compute_close_features(working_close)[FEATURE_COLUMNS].dropna()
        if len(feats) < seq_len:
            raise ValueError("Insufficient history to compute future forecast features.")

        window = feats.iloc[-seq_len:].values
        window_scaled = x_scaler.transform(window)
        x_tensor = torch.tensor(window_scaled, dtype=torch.float32, device=device).unsqueeze(0)

        pred_scaled = model(x_tensor).cpu().numpy().reshape(-1, 1)
        pred_log_ret = float(y_scaler.inverse_transform(pred_scaled)[0, 0])
        pred_log_ret = float(np.clip(pred_log_ret, -max_step_log_ret, max_step_log_ret))

        next_price = float(working_close.iloc[-1] * np.exp(pred_log_ret))
        next_ts = last_ts + step * delta

        working_close.loc[next_ts] = next_price

        cumulative_log_var += residual_std**2
        sigma = float(np.sqrt(cumulative_log_var))

        future_timestamps.append(next_ts)
        future_prices.append(next_price)
        upper_band.append(next_price * np.exp(sigma))
        lower_band.append(next_price * np.exp(-sigma))

    idx = pd.DatetimeIndex(future_timestamps)
    return (
        pd.Series(future_prices, index=idx, name="future_close"),
        pd.Series(lower_band, index=idx, name="future_lower"),
        pd.Series(upper_band, index=idx, name="future_upper"),
    )


def compute_top3_scenarios(
    future_pred: pd.Series,
    last_price: float,
    residual_std: float,
    n_simulations: int = 1200,
    seed: int = 42,
) -> list[dict]:
    """Simulate future paths around the RNN forecast and return the top 3 most likely scenarios."""
    steps = len(future_pred)
    if steps == 0:
        return []

    rng = np.random.default_rng(seed)
    base_prices = future_pred.values.astype(float)
    base_with_anchor = np.concatenate([[last_price], base_prices])
    base_log_rets = np.log(base_with_anchor[1:] / base_with_anchor[:-1])

    # Simulate realistic log-return shocks scaled by empirical test residual std
    shocks = rng.normal(loc=0.0, scale=residual_std, size=(n_simulations, steps))
    sim_log_rets = base_log_rets[None, :] + shocks
    sim_paths = last_price * np.exp(np.cumsum(sim_log_rets, axis=1))
    end_prices = sim_paths[:, -1]

    # Partition simulated end prices into 7 equal-width bins around the empirical distribution
    # (filtering extreme 1% tails so bins focus on the realistic mass)
    lo_q, hi_q = np.quantile(end_prices, [0.02, 0.98])
    if hi_q <= lo_q:
        hi_q = lo_q * 1.05
    edges = np.linspace(lo_q, hi_q, 8)
    edges[0] = min(edges[0], float(np.min(end_prices))) - 1e-6
    edges[-1] = max(edges[-1], float(np.max(end_prices))) + 1e-6

    bin_idx = np.digitize(end_prices, edges) - 1
    bin_idx = np.clip(bin_idx, 0, len(edges) - 2)

    scenarios = []
    timestamps = [t.strftime("%Y-%m-%d %H:%M") for t in future_pred.index]

    for b in range(len(edges) - 1):
        mask = bin_idx == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        prob_pct = round((count / n_simulations) * 100.0, 1)
        cluster_paths = sim_paths[mask]
        median_path = np.median(cluster_paths, axis=0)
        target_price = float(median_path[-1])
        change_pct = ((target_price / last_price) - 1.0) * 100.0
        scenarios.append(
            {
                "probability_pct": prob_pct,
                "target_price": round(target_price, 2),
                "change_pct": round(change_pct, 2),
                "range_low": round(float(np.min(end_prices[mask])), 2),
                "range_high": round(float(np.max(end_prices[mask])), 2),
                "timestamps": timestamps,
                "path": [round(float(v), 2) for v in median_path],
            }
        )

    scenarios.sort(key=lambda s: s["probability_pct"], reverse=True)
    top3 = scenarios[:3]
    for rank, s in enumerate(top3, start=1):
        s["rank"] = rank
        if s["change_pct"] >= 3.0:
            s["label"] = "Bullishes Szenario"
        elif s["change_pct"] <= -3.0:
            s["label"] = "Bearishes Szenario"
        else:
            s["label"] = "Seitwärts / Basis-Szenario"
    return top3
