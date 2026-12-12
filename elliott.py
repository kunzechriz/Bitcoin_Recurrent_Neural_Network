"""Elliott Wave pivot detection and Fibonacci-based wave projection for BTC/USDT."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from data_loader import INTERVAL_DELTAS


def detect_zigzag_pivots(
    close: pd.Series,
    threshold_pct: float = 0.05,
) -> List[Tuple[pd.Timestamp, float, str]]:
    """Detect alternating swing highs and lows using a percentage ZigZag filter."""
    if len(close) < 10:
        return []

    vals = close.values.astype(float)
    idx = close.index

    pivots: List[Tuple[int, float, str]] = []
    trend = 0  # 1 = searching for high, -1 = searching for low
    last_pivot_idx = 0
    last_pivot_val = vals[0]

    for i in range(1, len(vals)):
        change = (vals[i] - last_pivot_val) / last_pivot_val
        if trend == 0:
            if change >= threshold_pct:
                pivots.append((last_pivot_idx, last_pivot_val, "low"))
                trend = 1
                last_pivot_idx = i
                last_pivot_val = vals[i]
            elif change <= -threshold_pct:
                pivots.append((last_pivot_idx, last_pivot_val, "high"))
                trend = -1
                last_pivot_idx = i
                last_pivot_val = vals[i]
        elif trend == 1:
            if vals[i] >= last_pivot_val:
                last_pivot_idx = i
                last_pivot_val = vals[i]
            elif (vals[i] - last_pivot_val) / last_pivot_val <= -threshold_pct:
                pivots.append((last_pivot_idx, last_pivot_val, "high"))
                trend = -1
                last_pivot_idx = i
                last_pivot_val = vals[i]
        else:  # trend == -1
            if vals[i] <= last_pivot_val:
                last_pivot_idx = i
                last_pivot_val = vals[i]
            elif (vals[i] - last_pivot_val) / last_pivot_val >= threshold_pct:
                pivots.append((last_pivot_idx, last_pivot_val, "low"))
                trend = 1
                last_pivot_idx = i
                last_pivot_val = vals[i]

    pivots.append((last_pivot_idx, last_pivot_val, "high" if trend == 1 else "low"))
    return [(idx[i], float(v), kind) for i, v, kind in pivots]


def project_elliott_waves(
    close_series: pd.Series,
    future_steps: int,
    interval: str,
    lookback_bars: int = 180,
) -> dict:
    """Estimate current Elliott Wave structure and project future 5-3 wave targets."""
    window = close_series.iloc[-min(len(close_series), lookback_bars) :]
    pivots = detect_zigzag_pivots(window, threshold_pct=0.045)
    if len(pivots) < 3:
        pivots = detect_zigzag_pivots(window, threshold_pct=0.025)

    last_ts = close_series.index[-1]
    last_price = float(close_series.iloc[-1])
    delta = INTERVAL_DELTAS[interval]

    if len(pivots) < 2:
        return {
            "hist_timestamps": [last_ts.strftime("%Y-%m-%d %H:%M")],
            "hist_values": [round(last_price, 2)],
            "hist_labels": ["0"],
            "future_timestamps": [(last_ts + future_steps * delta).strftime("%Y-%m-%d %H:%M")],
            "future_values": [round(last_price, 2)],
            "future_labels": ["Flat"],
            "trend": "neutral",
        }

    # Recent swing amplitude (mean of last few swings, bounded sensibly)
    recent_pivots = pivots[-6:]
    swings = [
        abs(recent_pivots[i][1] - recent_pivots[i - 1][1]) / recent_pivots[i - 1][1]
        for i in range(1, len(recent_pivots))
    ]
    base_amp = float(np.clip(np.median(swings) if swings else 0.08, 0.04, 0.22))

    # Determine dominant impulse direction from the last completed pivot
    last_pivot_ts, last_pivot_val, last_pivot_kind = recent_pivots[-1]
    direction = 1.0 if last_price >= last_pivot_val or last_pivot_kind == "low" else -1.0

    # Build 5-wave impulse + 3-wave ABC correction targets using Fibonacci ratios:
    # W1: +1.0*amp, W2: -0.5*W1, W3: +1.618*W1, W4: -0.382*W3, W5: +1.0*W1
    # A: -0.618*W5_move, B: +0.5*A, C: -1.0*A
    w1_move = last_price * base_amp * direction
    p1 = last_price + w1_move
    p2 = p1 - 0.50 * w1_move
    w3_move = 1.618 * w1_move
    p3 = p2 + w3_move
    p4 = p3 - 0.382 * w3_move
    p5 = p4 + 1.00 * w1_move

    total_impulse = p5 - last_price
    pa = p5 - 0.382 * total_impulse
    pb = pa + 0.50 * (p5 - pa)
    pc = pb - 1.00 * (p5 - pa)

    wave_targets = [
        ("Start", last_price),
        ("W1", p1),
        ("W2", p2),
        ("W3", p3),
        ("W4", p4),
        ("W5", p5),
        ("A", pa),
        ("B", pb),
        ("C", pc),
    ]

    # Distribute the 8 wave segments across the requested future_steps
    # Relative durations (in wave units): W1(1), W2(0.8), W3(1.5), W4(0.9), W5(1.1), A(1.0), B(0.8), C(1.2)
    rel_durations = np.array([1.0, 0.8, 1.5, 0.9, 1.1, 1.0, 0.8, 1.2], dtype=float)
    cum_frac = np.concatenate([[0.0], np.cumsum(rel_durations) / np.sum(rel_durations)])

    # Scale wave span so short horizons (e.g. 14d) show the first waves clearly,
    # while longer horizons (e.g. 180-365d) unfold the full 5-3 cycle.
    active_waves = wave_targets
    if future_steps <= 21:
        active_waves = wave_targets[:5]  # Start -> W1 -> W2 -> W3 -> W4
        sub_dur = rel_durations[:4]
        cum_frac = np.concatenate([[0.0], np.cumsum(sub_dur) / np.sum(sub_dur)])
    elif future_steps <= 60:
        active_waves = wave_targets[:6]  # Start -> W1..W5
        sub_dur = rel_durations[:5]
        cum_frac = np.concatenate([[0.0], np.cumsum(sub_dur) / np.sum(sub_dur)])

    future_timestamps = []
    future_values = []
    future_labels = []

    for i, (lbl, price) in enumerate(active_waves):
        step = int(round(cum_frac[i] * future_steps))
        if i > 0 and step <= prev_step and future_steps >= len(active_waves):
            step = min(future_steps, prev_step + 1)
        prev_step = step
        ts = last_ts + step * delta
        future_timestamps.append(ts.strftime("%Y-%m-%d %H:%M"))
        future_values.append(round(max(100.0, float(price)), 2))
        future_labels.append(lbl)

    hist_labels = [f"P{i}" for i in range(len(recent_pivots))]
    return {
        "hist_timestamps": [p[0].strftime("%Y-%m-%d %H:%M") for p in recent_pivots],
        "hist_values": [round(p[1], 2) for p in recent_pivots],
        "hist_labels": hist_labels,
        "future_timestamps": future_timestamps,
        "future_values": future_values,
        "future_labels": future_labels,
        "trend": "bullish" if direction > 0 else "bearish",
    }
