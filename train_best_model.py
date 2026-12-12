"""Train multiple RNN candidates on BTC/USDT and save the best checkpoint for the web app."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data_loader import build_sequences, fetch_btcusdt_klines
from model import BTCRNN, predict_historical_prices
from train_and_predict import compute_metrics, set_seed


def train_candidate(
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
) -> tuple[BTCRNN, float, list[float], list[float]]:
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
    train_history = []
    val_history = []

    for _ in range(epochs):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).item())

        train_history.append(float(np.mean(batch_losses)))
        val_history.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_loss, train_history, val_history


def scaler_to_dict(scaler: StandardScaler) -> dict:
    return {
        "mean_": scaler.mean_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "var_": scaler.var_.tolist(),
        "n_samples_seen_": int(scaler.n_samples_seen_),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and save the best BTC/USDT RNN model.")
    parser.add_argument("--interval", type=str, default="1d")
    parser.add_argument("--candles", type=int, default=1500)
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent / "btc_rnn_model.pt"),
    )
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Lade {args.candles} BTCUSDT-Kerzen ({args.interval}) von Binance...")
    df = fetch_btcusdt_klines(interval=args.interval, total_candles=args.candles)
    close_series = df["close"]
    print(f"Geladen: {len(df)} Kerzen ({df.index[0].date()} bis {df.index[-1].date()})")

    candidates = [
        {"rnn_type": "lstm", "seq_len": 21, "hidden_size": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3},
        {"rnn_type": "lstm", "seq_len": 30, "hidden_size": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3},
        {"rnn_type": "lstm", "seq_len": 30, "hidden_size": 128, "num_layers": 2, "dropout": 0.25, "lr": 8e-4},
        {"rnn_type": "gru", "seq_len": 21, "hidden_size": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3},
        {"rnn_type": "gru", "seq_len": 30, "hidden_size": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3},
        {"rnn_type": "gru", "seq_len": 45, "hidden_size": 96, "num_layers": 2, "dropout": 0.25, "lr": 8e-4},
    ]

    best_bundle = None
    best_score = float("inf")

    for idx, cfg in enumerate(candidates, start=1):
        set_seed(42)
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
        ) = build_sequences(close_series, seq_len=cfg["seq_len"], train_ratio=args.train_ratio)

        model, val_loss, train_hist, val_hist = train_candidate(
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            rnn_type=cfg["rnn_type"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            epochs=args.epochs,
            batch_size=32,
            lr=cfg["lr"],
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
        metrics = compute_metrics(close_series.loc[test_ts], hist_pred.loc[test_ts])

        actual_test_ret = np.log(close_series.loc[test_ts].values / base_closes[len(X_train) :])
        pred_test_ret = np.log(hist_pred.loc[test_ts].values / base_closes[len(X_train) :])
        residual_std = float(np.std(actual_test_ret - pred_test_ret))

        print(
            f"[{idx}/{len(candidates)}] {cfg['rnn_type'].upper()} "
            f"(seq={cfg['seq_len']}, hidden={cfg['hidden_size']}) -> "
            f"ValLoss={val_loss:.5f} | RMSE=${metrics['rmse']:,.2f} | "
            f"MAPE={metrics['mape']:.2f}% | Richtung={metrics['dir_acc']:.1f}%"
        )

        if val_loss < best_score:
            best_score = val_loss
            best_bundle = {
                "model_state_dict": model.state_dict(),
                "rnn_type": cfg["rnn_type"],
                "hidden_size": cfg["hidden_size"],
                "num_layers": cfg["num_layers"],
                "dropout": cfg["dropout"],
                "seq_len": cfg["seq_len"],
                "interval": args.interval,
                "candles": args.candles,
                "train_ratio": args.train_ratio,
                "epochs": args.epochs,
                "x_scaler": scaler_to_dict(x_scaler),
                "y_scaler": scaler_to_dict(y_scaler),
                "residual_std": residual_std,
                "metrics": metrics,
                "test_start_ts": str(test_ts[0]),
                "trained_until": str(df.index[-1]),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "best_val_loss": val_loss,
                "train_history": train_hist,
                "val_history": val_hist,
            }

    assert best_bundle is not None
    torch.save(best_bundle, args.output)
    m = best_bundle["metrics"]
    print(
        f"\nBestes Modell gespeichert unter: {args.output}\n"
        f"-> {best_bundle['rnn_type'].upper()} (seq={best_bundle['seq_len']}, "
        f"hidden={best_bundle['hidden_size']}, ValLoss={best_bundle['best_val_loss']:.5f}, "
        f"RMSE=${m['rmse']:,.2f}, MAPE={m['mape']:.2f}%, Richtung={m['dir_acc']:.1f}%)"
    )


if __name__ == "__main__":
    main()
