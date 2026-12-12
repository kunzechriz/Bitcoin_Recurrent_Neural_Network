"""Interactive Streamlit dashboard using the pre-trained best BTC/USDT RNN model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
import streamlit as st
import torch

from data_loader import FEATURE_COLUMNS, INTERVAL_DELTAS, compute_close_features, fetch_btcusdt_klines
from model import BTCRNN, forecast_future, predict_historical_prices
from train_and_predict import compute_metrics

MODEL_PATH = Path(__file__).resolve().parent / "btc_rnn_model.pt"

st.set_page_config(
    page_title="BTC/USDT RNN Forecast",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)


def dict_to_scaler(data: dict) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.array(data["mean_"], dtype=np.float64)
    scaler.scale_ = np.array(data["scale_"], dtype=np.float64)
    scaler.var_ = np.array(data["var_"], dtype=np.float64)
    scaler.n_samples_seen_ = int(data["n_samples_seen_"])
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler


@st.cache_resource(show_spinner="Lade gespeichertes RNN-Modell...")
def load_trained_bundle(model_path_str: str) -> dict:
    bundle = torch.load(model_path_str, map_location="cpu", weights_only=False)
    model = BTCRNN(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=bundle["hidden_size"],
        num_layers=bundle["num_layers"],
        dropout=bundle.get("dropout", 0.2),
        rnn_type=bundle["rnn_type"],
    )
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()
    return {
        "model": model,
        "x_scaler": dict_to_scaler(bundle["x_scaler"]),
        "y_scaler": dict_to_scaler(bundle["y_scaler"]),
        "rnn_type": bundle["rnn_type"],
        "hidden_size": bundle["hidden_size"],
        "num_layers": bundle["num_layers"],
        "seq_len": bundle["seq_len"],
        "interval": bundle["interval"],
        "candles": bundle.get("candles", 1500),
        "residual_std": bundle["residual_std"],
        "saved_metrics": bundle["metrics"],
        "test_start_ts": pd.Timestamp(bundle["test_start_ts"]),
        "trained_until": bundle.get("trained_until", "-"),
        "n_train": bundle.get("n_train", 0),
        "n_test": bundle.get("n_test", 0),
        "train_history": bundle.get("train_history", []),
        "val_history": bundle.get("val_history", []),
    }


@st.cache_data(ttl=300, show_spinner="Lade aktuelle BTC/USDT-Daten von Binance...")
def load_market_data(interval: str, candles: int) -> pd.DataFrame:
    return fetch_btcusdt_klines(interval=interval, total_candles=candles)


@torch.no_grad()
def run_inference_on_market_data(df: pd.DataFrame, bundle: dict, future_steps: int) -> dict:
    close_series = df["close"]
    seq_len = bundle["seq_len"]
    x_scaler: StandardScaler = bundle["x_scaler"]
    y_scaler: StandardScaler = bundle["y_scaler"]
    model: BTCRNN = bundle["model"]
    device = torch.device("cpu")

    feats = compute_close_features(close_series)[FEATURE_COLUMNS].dropna()
    x_scaled = x_scaler.transform(feats.values)

    all_idx = close_series.index
    ts_to_pos = {ts: pos for pos, ts in enumerate(all_idx)}
    idx_list = feats.index
    close_vals = close_series.loc[idx_list].values

    # Predict 1-step ahead for every valid window where the next real candle exists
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

    hist_pred = predict_historical_prices(
        model=model,
        X_all=np.array(X_all, dtype=np.float32),
        base_closes=np.array(base_closes, dtype=np.float64),
        timestamps=pd.DatetimeIndex(pred_timestamps),
        y_scaler=y_scaler,
        device=device,
    )

    future_pred, future_lower, future_upper = forecast_future(
        model=model,
        close_history=close_series,
        seq_len=seq_len,
        future_steps=future_steps,
        interval=bundle["interval"],
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        residual_std=bundle["residual_std"],
        device=device,
    )

    test_start_ts = bundle["test_start_ts"]
    eval_ts = hist_pred.index[hist_pred.index >= test_start_ts]
    if len(eval_ts) > 5:
        live_metrics = compute_metrics(close_series.loc[eval_ts], hist_pred.loc[eval_ts])
    else:
        live_metrics = bundle["saved_metrics"]

    return {
        "hist_pred": hist_pred,
        "future_pred": future_pred,
        "future_lower": future_lower,
        "future_upper": future_upper,
        "metrics": live_metrics,
    }


def build_plotly_chart(
    df: pd.DataFrame,
    hist_pred: pd.Series,
    future_pred: pd.Series,
    future_lower: pd.Series,
    future_upper: pd.Series,
    test_start_ts: pd.Timestamp,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    chart_style: str,
    show_band: bool,
    show_emas: bool,
    show_test_region: bool,
    sub_panel: str,
    rnn_type: str,
    interval: str,
) -> go.Figure:
    real_df = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
    pred_win = hist_pred.loc[(hist_pred.index >= start_ts) & (hist_pred.index <= end_ts)]

    last_real_ts = df.index[-1]
    last_real_price = float(df["close"].iloc[-1])

    anchor = pd.Series([last_real_price], index=[last_real_ts])
    fut_line = pd.concat([anchor, future_pred])
    fut_low = pd.concat([anchor, future_lower])
    fut_high = pd.concat([anchor, future_upper])

    has_sub = sub_panel != "Keine"
    fig = make_subplots(
        rows=2 if has_sub else 1,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26] if has_sub else [1.0],
    )

    if show_test_region and test_start_ts <= end_ts and not real_df.empty:
        shade_start = max(test_start_ts, real_df.index[0])
        fig.add_vrect(
            x0=shade_start,
            x1=end_ts,
            fillcolor="rgba(59, 130, 246, 0.08)",
            layer="below",
            line_width=0,
            annotation_text="Test-Zeitraum",
            annotation_position="top left",
            row=1,
            col=1,
        )

    if chart_style == "Candlesticks (OHLC)":
        fig.add_trace(
            go.Candlestick(
                x=real_df.index,
                open=real_df["open"],
                high=real_df["high"],
                low=real_df["low"],
                close=real_df["close"],
                name="Echter BTC/USDT (OHLC)",
                increasing_line_color="#38bdf8",
                decreasing_line_color="#ef4444",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=real_df.index,
                y=real_df["close"],
                mode="lines",
                name="Echter BTC/USDT Chart",
                line=dict(color="#38bdf8", width=2.4),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Echt: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_emas and not real_df.empty:
        ema12 = df["close"].ewm(span=12, adjust=False).mean().reindex(real_df.index)
        ema26 = df["close"].ewm(span=26, adjust=False).mean().reindex(real_df.index)
        fig.add_trace(
            go.Scatter(
                x=ema12.index,
                y=ema12.values,
                mode="lines",
                name="EMA 12",
                line=dict(color="#a855f7", width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ema26.index,
                y=ema26.values,
                mode="lines",
                name="EMA 26",
                line=dict(color="#ec4899", width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if not pred_win.empty:
        fig.add_trace(
            go.Scatter(
                x=pred_win.index,
                y=pred_win.values,
                mode="lines",
                name="RNN Prediction (historisch)",
                line=dict(color="#f59e0b", width=2.0, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Prediction: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_band:
        fig.add_trace(
            go.Scatter(
                x=list(fut_high.index) + list(fut_low.index[::-1]),
                y=list(fut_high.values) + list(fut_low.values[::-1]),
                fill="toself",
                fillcolor="rgba(34, 197, 94, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="±1σ Prognoseband",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=fut_line.index,
            y=fut_line.values,
            mode="lines+markers",
            name=f"Predicted Zukunft (+{len(future_pred)})",
            line=dict(color="#22c55e", width=2.8),
            marker=dict(size=5, color="#22c55e"),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Zukunft: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_vline(
        x=last_real_ts,
        line_width=1.4,
        line_dash="dot",
        line_color="#e5e7eb",
    )

    if sub_panel == "Volumen" and not real_df.empty:
        fig.add_trace(
            go.Bar(
                x=real_df.index,
                y=real_df["volume"],
                name="Volumen (BTC)",
                marker_color="rgba(56, 189, 248, 0.45)",
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="Volumen", row=2, col=1)
    elif sub_panel == "Abweichung (USDT)" and not pred_win.empty:
        aligned = pd.concat(
            [real_df["close"].rename("actual"), pred_win.rename("pred")], axis=1
        ).dropna()
        diff = aligned["pred"] - aligned["actual"]
        colors = ["#22c55e" if v >= 0 else "#ef4444" for v in diff.values]
        fig.add_trace(
            go.Bar(
                x=diff.index,
                y=diff.values,
                name="Abweichung (Pred - Echt)",
                marker_color=colors,
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="Fehler ($)", tickprefix="$", row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=640 if has_sub else 560,
        title=f"BTC/USDT {rnn_type.upper()} Forecast ({interval})",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=70, b=20),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(title_text="Preis (USDT)", tickprefix="$", tickformat=",.0f", row=1, col=1)
    return fig


def main() -> None:
    st.title("₿ BTC/USDT Recurrent Neural Network Dashboard")
    st.caption(
        "Lädt das vortrainierte beste RNN-Modell direkt – kein erneutes Training beim Öffnen."
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Kein gespeichertes Modell gefunden unter `{MODEL_PATH}`.\n\n"
            "Bitte trainiere zuerst das beste Modell im Terminal:\n"
            "```bash\npython train_best_model.py\n```"
        )
        st.stop()

    bundle = load_trained_bundle(str(MODEL_PATH))

    with st.sidebar:
        st.header("1. Zeitraum & Prognose")
        if st.button("🔄 Live-Kurse aktualisieren", width="stretch"):
            load_market_data.clear()

        df = load_market_data(bundle["interval"], bundle["candles"])
        min_date = df.index[0].date()
        max_date = df.index[-1].date()

        timeframe_mode = st.radio(
            "Vergangenheits-Zeitraum wählen",
            ["Letzte N Tage", "Exaktes Datum"],
            horizontal=True,
        )
        if timeframe_mode == "Letzte N Tage":
            max_days = max(7, int((df.index[-1] - df.index[0]).days))
            plot_days = st.slider(
                "Angezeigte Vergangenheit (Tage)",
                min_value=7,
                max_value=min(max_days, 730),
                value=min(90, max_days),
            )
            end_ts = df.index[-1]
            start_ts = end_ts - pd.Timedelta(days=plot_days)
        else:
            date_range = st.date_input(
                "Zeitraum (Von – Bis)",
                value=(max(min_date, (df.index[-1] - pd.Timedelta(days=90)).date()), max_date),
                min_value=min_date,
                max_value=max_date,
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_ts = pd.Timestamp(date_range[0])
                end_ts = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23, minutes=59)
            else:
                start_ts = pd.Timestamp(min_date)
                end_ts = df.index[-1]

        future_steps = st.slider(
            f"Zukunftsprognose (Schritte à {bundle['interval']})",
            min_value=1,
            max_value=60,
            value=14,
        )
        horizon_delta = INTERVAL_DELTAS[bundle["interval"]] * future_steps
        st.caption(f"Prognose-Horizont: **+{horizon_delta}**")

        st.divider()
        st.header("2. Chart-Optionen")
        chart_style = st.radio("Kurs-Darstellung", ["Linienchart", "Candlesticks (OHLC)"])
        show_band = st.checkbox("±1σ Prognoseband anzeigen", value=True)
        show_emas = st.checkbox("EMA 12 & EMA 26 einblenden", value=False)
        show_test_region = st.checkbox("Test-Zeitraum hervorheben", value=True)
        sub_panel = st.selectbox("Unterchart", ["Abweichung (USDT)", "Volumen", "Keine"], index=0)

        st.divider()
        st.header("3. Geladenes Modell")
        st.markdown(
            f"- **Architektur:** `{bundle['rnn_type'].upper()}`\n"
            f"- **Intervall:** `{bundle['interval']}`\n"
            f"- **Lookback:** `{bundle['seq_len']}` Kerzen\n"
            f"- **Hidden / Layer:** `{bundle['hidden_size']}` / `{bundle['num_layers']}`\n"
            f"- **Trainiert bis:** `{bundle['trained_until'][:10]}`"
        )
        if st.button("♻️ Modell-Checkpoint neu laden", width="stretch"):
            load_trained_bundle.clear()
            st.rerun()

    result = run_inference_on_market_data(df, bundle, future_steps=future_steps)

    last_price = float(df["close"].iloc[-1])
    prev_price = float(df["close"].iloc[-2])
    last_delta_pct = (last_price / prev_price - 1.0) * 100.0

    target_price = float(result["future_pred"].iloc[-1])
    target_delta_pct = (target_price / last_price - 1.0) * 100.0
    metrics = result["metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Aktueller BTC/USDT Kurs",
        f"${last_price:,.2f}",
        f"{last_delta_pct:+.2f}% (letzte Kerze)",
    )
    c2.metric(
        f"Prognose ({result['future_pred'].index[-1].strftime('%Y-%m-%d %H:%M')})",
        f"${target_price:,.2f}",
        f"{target_delta_pct:+.2f}%",
    )
    c3.metric(
        "Test-Fehler (RMSE / MAPE)",
        f"${metrics['rmse']:,.0f}",
        f"MAPE: {metrics['mape']:.2f}% | MAE: ${metrics['mae']:,.0f}",
    )
    c4.metric(
        "Richtungs-Genauigkeit (Test)",
        f"{metrics['dir_acc']:.1f}%",
        f"Train: {bundle['n_train']} | Test: {bundle['n_test']} Seq.",
    )

    fig = build_plotly_chart(
        df=df,
        hist_pred=result["hist_pred"],
        future_pred=result["future_pred"],
        future_lower=result["future_lower"],
        future_upper=result["future_upper"],
        test_start_ts=bundle["test_start_ts"],
        start_ts=start_ts,
        end_ts=end_ts,
        chart_style=chart_style,
        show_band=show_band,
        show_emas=show_emas,
        show_test_region=show_test_region,
        sub_panel=sub_panel,
        rnn_type=bundle["rnn_type"],
        interval=bundle["interval"],
    )
    st.plotly_chart(fig, width="stretch")

    tab1, tab2, tab3 = st.tabs(
        ["📈 Zukunftsprognose-Tabelle", "🧠 Trainingsverlauf (gespeichert)", "🔍 Backtest-Vergleich"]
    )

    with tab1:
        fut_df = pd.DataFrame(
            {
                "Zeitpunkt (UTC)": result["future_pred"].index.strftime("%Y-%m-%d %H:%M"),
                "Prognose (USDT)": result["future_pred"].values,
                "Änderung vs. Aktuell (%)": (result["future_pred"].values / last_price - 1.0) * 100.0,
                "Untere Grenze (-1σ)": result["future_lower"].values,
                "Obere Grenze (+1σ)": result["future_upper"].values,
            }
        )
        st.dataframe(
            fut_df.style.format(
                {
                    "Prognose (USDT)": "${:,.2f}",
                    "Änderung vs. Aktuell (%)": "{:+.2f}%",
                    "Untere Grenze (-1σ)": "${:,.2f}",
                    "Obere Grenze (+1σ)": "${:,.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        csv_bytes = fut_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Prognose als CSV herunterladen",
            data=csv_bytes,
            file_name=f"btc_rnn_forecast_{bundle['interval']}_{future_steps}steps.csv",
            mime="text/csv",
        )

    with tab2:
        if bundle["train_history"]:
            loss_fig = go.Figure()
            loss_fig.add_trace(
                go.Scatter(
                    y=bundle["train_history"],
                    mode="lines",
                    name="Train Loss (Huber)",
                    line=dict(color="#38bdf8", width=2),
                )
            )
            loss_fig.add_trace(
                go.Scatter(
                    y=bundle["val_history"],
                    mode="lines",
                    name="Validation Loss (Huber)",
                    line=dict(color="#f59e0b", width=2),
                )
            )
            loss_fig.update_layout(
                template="plotly_dark",
                height=340,
                title="Lernkurve des gespeicherten Modells",
                xaxis_title="Epoche",
                yaxis_title="Huber Loss",
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(loss_fig, width="stretch")
        else:
            st.info("Keine Trainingshistorie im Checkpoint hinterlegt.")

    with tab3:
        backtest_df = pd.concat(
            [
                df["close"].rename("Echt (USDT)"),
                result["hist_pred"].rename("Prediction (USDT)"),
            ],
            axis=1,
        ).dropna()
        backtest_df = backtest_df.loc[
            (backtest_df.index >= start_ts) & (backtest_df.index <= end_ts)
        ]
        backtest_df["Abweichung (USDT)"] = (
            backtest_df["Prediction (USDT)"] - backtest_df["Echt (USDT)"]
        )
        backtest_df["Abweichung (%)"] = (
            backtest_df["Abweichung (USDT)"] / backtest_df["Echt (USDT)"]
        ) * 100.0
        st.dataframe(
            backtest_df.sort_index(ascending=False)
            .head(100)
            .style.format(
                {
                    "Echt (USDT)": "${:,.2f}",
                    "Prediction (USDT)": "${:,.2f}",
                    "Abweichung (USDT)": "${:+,.2f}",
                    "Abweichung (%)": "{:+.2f}%",
                }
            ),
            width="stretch",
        )


if __name__ == "__main__":
    main()
