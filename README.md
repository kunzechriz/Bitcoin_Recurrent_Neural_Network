# BTC/USDT Recurrent Neural Network (RNN) Forecast

Ein PyTorch-basiertes Recurrent Neural Network (`LSTM`, `GRU` oder klassisches `RNN`), das auf historischen **BTC/USDT**-Daten von Binance trainiert wird, die Modellgenauigkeit auf ungesehenen Testdaten misst und anschließend einen Chart ausgibt mit:

1. **Echtem BTC/USDT-Chart** im gewählten Zeitraum
2. **Historischer RNN-Prediction** im selben Zeitraum
3. **Predicted Zukunft** (autoregressive Mehr-Schritt-Prognose inkl. $\pm 1\sigma$-Band)

## Installation

```bash
git clone https://github.com/kunzechriz/Bitcoin_Recurrent_Neural_Network.git
cd Bitcoin_Recurrent_Neural_Network

python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

## Nutzung

### 1. Bestes Modell separat trainieren (einmalig oder bei Bedarf)

```bash
python train_best_model.py
```

### 2. Lokale HTML/JavaScript-Website starten (ohne erneutes Training)

```bash
python server.py
```

Danach im Browser öffnen: `http://127.0.0.1:8000`

Die Website lädt direkt das gespeicherte beste Modell (`btc_rnn_model.pt`) und bietet:
- Anpassbaren **Vergangenheits-Zeitraum** (`30T`, `90T`, `180T`, `1J`, `Alle` oder exaktes Start-/Enddatum)
- Anpassbare **Zukunftsprognose bis zu 1 Jahr (`1`–`365` Tage)**
- Umschaltung zwischen **Linienchart** und **Candlesticks (OHLC)**, **EMA 12/26**, **$\pm 1\sigma$-Prognoseband** und Unterchart (**Abweichung** oder **Volumen**)
- **Zukunftsprognose-Tabelle mit CSV-Export**, **Trainings-Loss-Kurve** und **Backtest-Vergleich**

### 3. Optional: Terminal-Lauf mit PNG-Export (letzte 90 Tage + 14 Tage Zukunft)

```bash
python train_and_predict.py
```

### Eigenen Zeitraum & Zukunftshorizont wählen

```bash
# Bestimmtes Start-/Enddatum anzeigen und 21 Tage in die Zukunft vorhersagen
python train_and_predict.py \
  --start-date 2026-08-01 \
  --end-date 2026-12-12 \
  --future-steps 21

# 4-Stunden-Kerzen mit GRU statt LSTM, letzte 30 Tage anzeigen, 48 Schritte (8 Tage) Zukunft
python train_and_predict.py \
  --interval 4h \
  --candles 2000 \
  --rnn-type gru \
  --plot-days 30 \
  --future-steps 48
```

## Wichtige Parameter

- `--interval`: Kerzenintervall (`1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w`)
- `--candles`: Anzahl historischer Kerzen für Training & Test (Standard: `1500`)
- `--rnn-type`: `lstm` (Standard), `gru` oder `rnn`
- `--seq-len`: Lookback-Fenster in Kerzen (Standard: `30`)
- `--epochs`: Trainings-Epochen (Standard: `60`)
- `--plot-days`: Angezeigter Zeitraum rückwärts ab dem letzten Kurs (Standard: `90`)
- `--start-date` / `--end-date`: Exakter Zeitraum im Format `YYYY-MM-DD`
- `--future-steps`: Anzahl vorhergesagter Zukunfts-Schritte (Standard: `14`)
- `--output-plot`: Pfad für das gespeicherte Chart-Bild (Standard: `btc_rnn_forecast.png`)

> **Hinweis:** Krypto-Märkte sind hochvolatil. Dieses Projekt dient zu Lern- und Analysezwecken und stellt keine Finanzberatung dar.
