"""Train a PyTorch RNN on BTC/USDT and plot historical predictions + future forecast."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_loader import build_sequences, fetch_btcusdt_klines
from model import BTCRNN, forecast_future, predict_historical_prices


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an RNN (LSTM/GRU/RNN) on BTC/USDT and plot real chart, "
        "historical prediction, and future forecast."
    )
    parser.add_argument("--interval", type=str, default="1d", help="Candle interval (e.g. 1h, 4h, 1d)")
    parser.add_argument("--candles", type=int, default=1500, help="Total historical candles to fetch")
    parser.add_argument("--seq-len", type=int, default=30, help="Lookback sequence length")
    parser.add_argument("--train-ratio", type=float, default=0.85, help="Train split ratio")
    parser.add_argument("--rnn-type", type=str, default="lstm", choices=["lstm", "gru", "rnn"])
    parser.add_argument("--hidden-size", type=int, default=64, help="Hidden state size")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of stacked RNN layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--future-steps", type=int, default=14, help="Number of future steps to predict")
    parser.add_argument(
        "--plot-days",
        type=int,
        default=90,
        help="Show the last N days in the chart (ignored if --start-date is set)",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Plot start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Plot end date (YYYY-MM-DD)")
    parser.add_argument(
        "--output-plot",
        type=str,
        default="btc_rnn_forecast.png",
        help="Output path for the generated chart image",
    )
    parser.add_argument(
        "--save-model",
        type=str,
        default="btc_rnn_model.pt",
        help="Path to save the trained model checkpoint",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window")
    return parser.parse_args()


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    rnn_type: str,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> BTCRNN:
    model = BTCRNN(
        input_size=X_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        rnn_type=rnn_type,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6
    )

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = float(criterion(val_preds, y_val_t).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            avg_train = float(np.mean(train_losses))
            print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_train:.5f} | Val Loss: {val_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    aligned = pd.concat([actual.rename("actual"), predicted.rename("pred")], axis=1).dropna()
    diff = aligned["pred"] - aligned["actual"]
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    mape = float(np.mean(np.abs(diff / aligned["actual"])) * 100.0)

    actual_dir = np.sign(aligned["actual"].diff().dropna())
    pred_dir = np.sign(aligned["pred"].diff().dropna())
    dir_acc = float((actual_dir == pred_dir).mean() * 100.0) if len(actual_dir) > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "mape": mape, "dir_acc": dir_acc}


def plot_forecast(
    actual_close: pd.Series,
    hist_pred: pd.Series,
    future_pred: pd.Series,
    future_lower: pd.Series,
    future_upper: pd.Series,
    test_start_ts: pd.Timestamp,
    metrics: dict,
    rnn_type: str,
    interval: str,
    start_date: str | None,
    end_date: str | None,
    plot_days: int,
    output_path: str,
    show_plot: bool,
) -> None:
    if not show_plot or not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    last_real_ts = actual_close.index[-1]
    end_ts = pd.to_datetime(end_date) if end_date else last_real_ts
    if start_date:
        start_ts = pd.to_datetime(start_date)
    else:
        start_ts = end_ts - pd.Timedelta(days=plot_days)

    real_window = actual_close.loc[(actual_close.index >= start_ts) & (actual_close.index <= end_ts)]
    pred_window = hist_pred.loc[(hist_pred.index >= start_ts) & (hist_pred.index <= end_ts)]

    if real_window.empty:
        raise ValueError(
            f"No real data in selected timeframe [{start_ts.date()} .. {end_ts.date()}]. "
            f"Available range: {actual_close.index[0].date()} .. {actual_close.index[-1].date()}"
        )

    # Connect future forecast seamlessly from the last real candle
    anchor = pd.Series([actual_close.iloc[-1]], index=[last_real_ts])
    future_line = pd.concat([anchor, future_pred])
    lower_line = pd.concat([anchor, future_lower])
    upper_line = pd.concat([anchor, future_upper])

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(14, 7), dpi=150)

    # Shade test region if visible in the selected timeframe
    if test_start_ts <= end_ts:
        shade_start = max(test_start_ts, real_window.index[0])
        ax.axvspan(shade_start, end_ts, color="#3b82f6", alpha=0.07, label="Test-Zeitraum (unseen)")

    ax.plot(
        real_window.index,
        real_window.values,
        color="#38bdf8",
        linewidth=2.2,
        label="Echter BTC/USDT Chart",
    )
    if not pred_window.empty:
        ax.plot(
            pred_window.index,
            pred_window.values,
            color="#f59e0b",
            linewidth=1.8,
            linestyle="--",
            label="RNN Prediction (historisch)",
        )

    ax.plot(
        future_line.index,
        future_line.values,
        color="#22c55e",
        linewidth=2.4,
        marker="o",
        markersize=4,
        label=f"Predicted Zukunft (+{len(future_pred)} Schritte)",
    )
    ax.fill_between(
        future_line.index,
        lower_line.values,
        upper_line.values,
        color="#22c55e",
        alpha=0.18,
        label="±1σ Prognoseband",
    )

    ax.axvline(last_real_ts, color="#e5e7eb", linestyle=":", linewidth=1.3)
    ax.text(
        last_real_ts,
        ax.get_ylim()[1],
        "  Letzter Kurs",
        color="#e5e7eb",
        fontsize=9,
        va="top",
        ha="left",
    )

    fig.suptitle(
        f"BTC/USDT {rnn_type.upper()} Forecast ({interval}) | "
        f"Zeitraum: {real_window.index[0].strftime('%Y-%m-%d')} bis "
        f"{future_pred.index[-1].strftime('%Y-%m-%d')}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    info_text = (
        f"Test RMSE: ${metrics['rmse']:,.0f} | MAE: ${metrics['mae']:,.0f} | "
        f"MAPE: {metrics['mape']:.2f}% | Richtungs-Genauigkeit: {metrics['dir_acc']:.1f}%   •   "
        f"Aktuell: ${actual_close.iloc[-1]:,.2f} → Ziel ({future_pred.index[-1].strftime('%Y-%m-%d')}): "
        f"${future_pred.iloc[-1]:,.2f}"
    )
    ax.set_title(info_text, fontsize=9.8, color="#cbd5e1", pad=10, parse_math=False)
    ax.set_ylabel("Preis (USDT)", fontsize=11)
    ax.set_xlabel("Datum (UTC)", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30)
    ax.grid(True, linestyle="--", alpha=0.22)

    ax.legend(loc="lower left", framealpha=0.88, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nChart gespeichert unter: {Path(output_path).resolve()}")

    if show_plot and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Lade {args.candles} BTCUSDT-Kerzen ({args.interval}) von Binance...")
    df = fetch_btcusdt_klines(interval=args.interval, total_candles=args.candles)
    close_series = df["close"]
    print(
        f"Geladen: {len(df)} Kerzen von {df.index[0]} bis {df.index[-1]} "
        f"(letzter Kurs: ${close_series.iloc[-1]:,.2f})"
    )

    (
        X_train,
        y_train,
        X_test,
        y_test,
        ts_index,
        base_closes,
        x_scaler,
        y_scaler,
        _,
    ) = build_sequences(close_series, seq_len=args.seq_len, train_ratio=args.train_ratio)

    print(f"Train-Sequenzen: {len(X_train)} | Test-Sequenzen: {len(X_test)} | Device: {device}")
    model = train_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,
        y_val=y_test,
        rnn_type=args.rnn_type,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )

    X_all = np.concatenate([X_train, X_test], axis=0)
    hist_pred = predict_historical_prices(
        model=model,
        X_all=X_all,
        base_closes=base_closes,
        timestamps=ts_index,
        y_scaler=y_scaler,
        device=device,
    )

    test_ts = ts_index[len(X_train) :]
    test_start_ts = test_ts[0]
    metrics = compute_metrics(close_series.loc[test_ts], hist_pred.loc[test_ts])
    print(
        f"\nTest-Metriken ({test_ts[0].date()} bis {test_ts[-1].date()}): "
        f"RMSE=${metrics['rmse']:,.2f}, MAE=${metrics['mae']:,.2f}, "
        f"MAPE={metrics['mape']:.2f}%, Richtung={metrics['dir_acc']:.1f}%"
    )

    # Estimate 1-step log-return residual std on test set for future confidence band
    actual_test_ret = np.log(close_series.loc[test_ts].values / base_closes[len(X_train) :])
    pred_test_ret = np.log(hist_pred.loc[test_ts].values / base_closes[len(X_train) :])
    residual_std = float(np.std(actual_test_ret - pred_test_ret))

    future_pred, future_lower, future_upper = forecast_future(
        model=model,
        close_history=close_series,
        seq_len=args.seq_len,
        future_steps=args.future_steps,
        interval=args.interval,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        residual_std=residual_std,
        device=device,
    )

    print(f"\nZukunfts-Prognose ({args.future_steps} Schritte):")
    for ts, p, lo, hi in zip(future_pred.index, future_pred, future_lower, future_upper):
        print(f"  {ts.strftime('%Y-%m-%d %H:%M')} | ${p:,.2f}  (±1σ: ${lo:,.2f} .. ${hi:,.2f})")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "rnn_type": args.rnn_type,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "seq_len": args.seq_len,
            "interval": args.interval,
        },
        args.save_model,
    )

    plot_forecast(
        actual_close=close_series,
        hist_pred=hist_pred,
        future_pred=future_pred,
        future_lower=future_lower,
        future_upper=future_upper,
        test_start_ts=test_start_ts,
        metrics=metrics,
        rnn_type=args.rnn_type,
        interval=args.interval,
        start_date=args.start_date,
        end_date=args.end_date,
        plot_days=args.plot_days,
        output_path=args.output_plot,
        show_plot=not args.no_show,
    )


if __name__ == "__main__":
    main()
