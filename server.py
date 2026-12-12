"""Lightweight local web server (Starlette + Uvicorn) serving the HTML/JS UI and RNN forecast API."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import torch
import uvicorn

from data_loader import FEATURE_COLUMNS, INTERVAL_DELTAS, compute_close_features, fetch_btcusdt_klines
from elliott import project_elliott_waves
from model import BTCRNN, compute_top3_scenarios, forecast_future, predict_historical_prices
from train_and_predict import compute_metrics

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "btc_rnn_model.pt"
WEB_DIR = BASE_DIR / "web"

_BUNDLE: dict | None = None
_MARKET_CACHE: dict = {"df": None, "fetched_at": 0.0}
CACHE_TTL_SECONDS = 300


def _dict_to_scaler(data: dict) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.array(data["mean_"], dtype=np.float64)
    scaler.scale_ = np.array(data["scale_"], dtype=np.float64)
    scaler.var_ = np.array(data["var_"], dtype=np.float64)
    scaler.n_samples_seen_ = int(data["n_samples_seen_"])
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


def get_bundle() -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Kein Modell gefunden unter {MODEL_PATH}. "
                "Bitte zuerst 'python train_best_model.py' ausführen."
            )
        raw = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
        model = BTCRNN(
            input_size=len(FEATURE_COLUMNS),
            hidden_size=raw["hidden_size"],
            num_layers=raw["num_layers"],
            dropout=raw.get("dropout", 0.2),
            rnn_type=raw["rnn_type"],
        )
        model.load_state_dict(raw["model_state_dict"])
        model.eval()
        _BUNDLE = {
            "model": model,
            "x_scaler": _dict_to_scaler(raw["x_scaler"]),
            "y_scaler": _dict_to_scaler(raw["y_scaler"]),
            "rnn_type": raw["rnn_type"],
            "hidden_size": raw["hidden_size"],
            "num_layers": raw["num_layers"],
            "seq_len": raw["seq_len"],
            "interval": raw["interval"],
            "candles": raw.get("candles", 1500),
            "residual_std": raw["residual_std"],
            "saved_metrics": raw["metrics"],
            "test_start_ts": pd.Timestamp(raw["test_start_ts"]),
            "trained_until": raw.get("trained_until", "-"),
            "n_train": raw.get("n_train", 0),
            "n_test": raw.get("n_test", 0),
            "train_history": raw.get("train_history", []),
            "val_history": raw.get("val_history", []),
        }
    return _BUNDLE


def get_market_data(interval: str, candles: int, force_refresh: bool = False) -> pd.DataFrame:
    now = time.time()
    if (
        force_refresh
        or _MARKET_CACHE["df"] is None
        or (now - _MARKET_CACHE["fetched_at"]) > CACHE_TTL_SECONDS
    ):
        _MARKET_CACHE["df"] = fetch_btcusdt_klines(interval=interval, total_candles=candles)
        _MARKET_CACHE["fetched_at"] = now
    return _MARKET_CACHE["df"]


@torch.no_grad()
def compute_payload(
    future_steps: int,
    start_date: str | None,
    end_date: str | None,
    plot_days: int | None,
    force_refresh: bool,
) -> dict:
    bundle = get_bundle()
    df = get_market_data(bundle["interval"], bundle["candles"], force_refresh=force_refresh)
    close_series = df["close"]
    seq_len = bundle["seq_len"]

    feats = compute_close_features(close_series)[FEATURE_COLUMNS].dropna()
    x_scaled = bundle["x_scaler"].transform(feats.values)

    all_idx = close_series.index
    ts_to_pos = {ts: pos for pos, ts in enumerate(all_idx)}
    idx_list = feats.index
    close_vals = close_series.loc[idx_list].values

    n_windows = len(feats) - seq_len
    X_all, base_closes, pred_timestamps = [], [], []
    for i in range(n_windows):
        end_i = i + seq_len - 1
        pos = ts_to_pos[idx_list[end_i]]
        if pos + 1 >= len(all_idx):
            continue
        X_all.append(x_scaled[i : end_i + 1])
        base_closes.append(close_vals[end_i])
        pred_timestamps.append(all_idx[pos + 1])

    device = torch.device("cpu")
    hist_pred = predict_historical_prices(
        model=bundle["model"],
        X_all=np.array(X_all, dtype=np.float32),
        base_closes=np.array(base_closes, dtype=np.float64),
        timestamps=pd.DatetimeIndex(pred_timestamps),
        y_scaler=bundle["y_scaler"],
        device=device,
    )

    future_pred, future_lower, future_upper = forecast_future(
        model=bundle["model"],
        close_history=close_series,
        seq_len=seq_len,
        future_steps=future_steps,
        interval=bundle["interval"],
        x_scaler=bundle["x_scaler"],
        y_scaler=bundle["y_scaler"],
        residual_std=bundle["residual_std"],
        device=device,
    )

    test_start_ts = bundle["test_start_ts"]
    eval_ts = hist_pred.index[hist_pred.index >= test_start_ts]
    metrics = (
        compute_metrics(close_series.loc[eval_ts], hist_pred.loc[eval_ts])
        if len(eval_ts) > 5
        else bundle["saved_metrics"]
    )

    last_real_ts = df.index[-1]
    end_ts = pd.to_datetime(end_date) + pd.Timedelta(hours=23, minutes=59) if end_date else last_real_ts
    if end_ts > last_real_ts:
        end_ts = last_real_ts

    if start_date:
        start_ts = pd.to_datetime(start_date)
    elif plot_days is not None:
        start_ts = end_ts - pd.Timedelta(days=plot_days)
    else:
        start_ts = end_ts - pd.Timedelta(days=90)

    real_df = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
    pred_win = hist_pred.loc[(hist_pred.index >= start_ts) & (hist_pred.index <= end_ts)]

    ema12 = close_series.ewm(span=12, adjust=False).mean().reindex(real_df.index)
    ema26 = close_series.ewm(span=26, adjust=False).mean().reindex(real_df.index)

    # Derive Future OHLC candles from predicted close + recent typical wick ratios
    recent = df.iloc[-30:]
    body_top = np.maximum(recent["open"].values, recent["close"].values)
    body_bot = np.minimum(recent["open"].values, recent["close"].values)
    avg_upper_wick = float(np.median((recent["high"].values - body_top) / recent["close"].values))
    avg_lower_wick = float(np.median((body_bot - recent["low"].values) / recent["close"].values))
    avg_upper_wick = float(np.clip(avg_upper_wick, 0.003, 0.03))
    avg_lower_wick = float(np.clip(avg_lower_wick, 0.003, 0.03))

    fut_open, fut_high, fut_low, fut_close = [], [], [], []
    prev_c = float(close_series.iloc[-1])
    for c in future_pred.values:
        c_val = float(c)
        o_val = prev_c
        hi_val = max(o_val, c_val) * (1.0 + avg_upper_wick)
        lo_val = min(o_val, c_val) * (1.0 - avg_lower_wick)
        fut_open.append(round(o_val, 2))
        fut_high.append(round(hi_val, 2))
        fut_low.append(round(lo_val, 2))
        fut_close.append(round(c_val, 2))
        prev_c = c_val

    elliott = project_elliott_waves(
        close_series=close_series,
        future_steps=future_steps,
        interval=bundle["interval"],
    )

    top3_scenarios = compute_top3_scenarios(
        future_pred=future_pred,
        last_price=float(close_series.iloc[-1]),
        residual_std=bundle["residual_std"],
    )

    return {
        "model": {
            "rnn_type": bundle["rnn_type"].upper(),
            "interval": bundle["interval"],
            "seq_len": bundle["seq_len"],
            "hidden_size": bundle["hidden_size"],
            "num_layers": bundle["num_layers"],
            "trained_until": str(bundle["trained_until"])[:10],
            "n_train": bundle["n_train"],
            "n_test": bundle["n_test"],
            "test_start": test_start_ts.strftime("%Y-%m-%d %H:%M"),
            "train_history": bundle["train_history"],
            "val_history": bundle["val_history"],
        },
        "bounds": {
            "min_date": df.index[0].strftime("%Y-%m-%d"),
            "max_date": df.index[-1].strftime("%Y-%m-%d"),
            "selected_start": real_df.index[0].strftime("%Y-%m-%d") if not real_df.empty else df.index[0].strftime("%Y-%m-%d"),
            "selected_end": real_df.index[-1].strftime("%Y-%m-%d") if not real_df.empty else df.index[-1].strftime("%Y-%m-%d"),
        },
        "metrics": metrics,
        "last_price": float(close_series.iloc[-1]),
        "prev_price": float(close_series.iloc[-2]),
        "last_ts": last_real_ts.strftime("%Y-%m-%d %H:%M"),
        "historical": {
            "timestamps": [t.strftime("%Y-%m-%d %H:%M") for t in real_df.index],
            "open": real_df["open"].round(2).tolist(),
            "high": real_df["high"].round(2).tolist(),
            "low": real_df["low"].round(2).tolist(),
            "close": real_df["close"].round(2).tolist(),
            "volume": real_df["volume"].round(4).tolist(),
            "ema12": ema12.round(2).tolist(),
            "ema26": ema26.round(2).tolist(),
        },
        "hist_pred": {
            "timestamps": [t.strftime("%Y-%m-%d %H:%M") for t in pred_win.index],
            "values": pred_win.round(2).tolist(),
        },
        "future": {
            "timestamps": [t.strftime("%Y-%m-%d %H:%M") for t in future_pred.index],
            "values": future_pred.round(2).tolist(),
            "lower": future_lower.round(2).tolist(),
            "upper": future_upper.round(2).tolist(),
            "open": fut_open,
            "high": fut_high,
            "low": fut_low,
            "close": fut_close,
        },
        "elliott": elliott,
        "top3_scenarios": top3_scenarios,
    }


async def api_forecast(request) -> JSONResponse:
    params = request.query_params
    try:
        future_steps = int(params.get("future_steps", 30))
        future_steps = max(1, min(365, future_steps))
        plot_days_raw = params.get("plot_days")
        plot_days = int(plot_days_raw) if plot_days_raw else None
        start_date = params.get("start_date") or None
        end_date = params.get("end_date") or None
        force_refresh = params.get("refresh", "0") == "1"

        payload = compute_payload(
            future_steps=future_steps,
            start_date=start_date,
            end_date=end_date,
            plot_days=plot_days,
            force_refresh=force_refresh,
        )
        return JSONResponse(payload)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


app = Starlette(
    routes=[
        Route("/api/forecast", api_forecast, methods=["GET"]),
        Mount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="static"),
    ]
)


if __name__ == "__main__":
    get_bundle()
    print("Server läuft auf http://127.0.0.1:8000 (Modell vorgeladen, kein Training beim Öffnen)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
