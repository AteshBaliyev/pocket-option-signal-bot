"""Institutional Market Manipulation, Stop-Hunt (ICT AMD), Wyckoff & OB/FVG Reclaim Detector.

Every bullish and bearish pattern is formulated identically (mirror-symmetric) on closed
candles so zero directional CALL/PUT bias can exist.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.smc_structure import SMCSnapshot, detect_confirmed_swings


@dataclass(frozen=True, slots=True)
class ManipulationSnapshot:
    """Mirror-symmetric detection of Liquidity Sweeps, Wyckoff Spring/Upthrust, and Zone Reclaims."""

    liquidity_sweep: str | None  # "BULLISH_SWEEP" | "BEARISH_SWEEP" | None
    wyckoff_pattern: str | None  # "SPRING" | "UPTHRUST" | None
    bb_fakeout: str | None  # "BULL_FAKEOUT" | "BEAR_FAKEOUT" | None
    zone_reclaim: str | None  # "BULL_ZONE_RECLAIM" | "BEAR_ZONE_RECLAIM" | None

    sweep_score_bull: float  # 0.0 .. 1.0
    sweep_score_bear: float  # 0.0 .. 1.0
    fakeout_score_bull: float  # 0.0 .. 1.0
    fakeout_score_bear: float  # 0.0 .. 1.0
    reclaim_score_bull: float  # 0.0 .. 1.0
    reclaim_score_bear: float  # 0.0 .. 1.0

    bull_score: float  # 0.0 .. 1.0 aggregate manipulation/reversal score for CALL
    bear_score: float  # 0.0 .. 1.0 aggregate manipulation/reversal score for PUT

    primary_tag: str  # "SWEEP" | "SPRING" | "UPTHRUST" | "ZONE_RECLAIM" | "BOS" | "STRUCTURE"
    summary_text: str


def _candle_body_and_wicks(
    o_val: float, h_val: float, l_val: float, c_val: float
) -> tuple[float, float, float, float]:
    """Return `(candle_range, signed_body_ratio, lower_wick_ratio, upper_wick_ratio)`."""
    rng = max(h_val - l_val, 1e-12)
    signed_body = (c_val - o_val) / rng
    lower_wick = max(0.0, min(o_val, c_val) - l_val) / rng
    upper_wick = max(0.0, h_val - max(o_val, c_val)) / rng
    return rng, signed_body, lower_wick, upper_wick


def analyze_manipulation(
    closed_df: pd.DataFrame,
    smc: SMCSnapshot,
    *,
    live_close: float,
    atr: float,
) -> ManipulationSnapshot:
    """Detect Liquidity Sweeps, Wyckoff Spring/Upthrust BB fakeouts, and OB/FVG reclaims."""
    o = closed_df["open"].to_numpy(dtype=float)
    h = closed_df["high"].to_numpy(dtype=float)
    l = closed_df["low"].to_numpy(dtype=float)
    c = closed_df["close"].to_numpy(dtype=float)
    n = len(c)

    if n < 25:
        return ManipulationSnapshot(
            liquidity_sweep=smc.liquidity_sweep,
            wyckoff_pattern=None,
            bb_fakeout=None,
            zone_reclaim=None,
            sweep_score_bull=0.0,
            sweep_score_bear=0.0,
            fakeout_score_bull=0.0,
            fakeout_score_bear=0.0,
            reclaim_score_bull=0.0,
            reclaim_score_bear=0.0,
            bull_score=0.0,
            bear_score=0.0,
            primary_tag="STRUCTURE",
            summary_text=f"{smc.bias} Structure",
        )

    # 1. ICT AMD Liquidity Sweep / Stop Hunt across confirmed swings from last 15-30 bars
    win_start = max(0, n - 45)
    h_win, l_win = h[win_start:], l[win_start:]
    win_n = len(h_win)
    swing_highs, swing_lows = detect_confirmed_swings(h_win, l_win, left=2, right=2)

    sweep_score_bull = 0.0
    sweep_score_bear = 0.0
    bull_sweep_recency = -1
    bear_sweep_recency = -1

    # Inspect the last 3 closed candles against confirmed pivots formed 1..25 bars prior
    for recency_rank, bar_offset in enumerate((-3, -2, -1)):
        k = win_n + bar_offset
        if k < 5:
            continue
        decay = (0.65, 0.85, 1.0)[recency_rank]
        _rng, signed_body, lower_wick, upper_wick = _candle_body_and_wicks(
            float(o[win_start + k]),
            float(h_win[k]),
            float(l_win[k]),
            float(c[win_start + k]),
        )
        bar_close = float(c[win_start + k])

        prior_lows = [p for idx, p in swing_lows if (k - 25) <= idx < k]
        if prior_lows:
            key_low = min(prior_lows[-3:]) if len(prior_lows) >= 2 else prior_lows[-1]
            # Swept below swing low and closed back above it with >= 45% lower rejection wick
            if l_win[k] < key_low and bar_close > key_low and lower_wick >= 0.45:
                strength = min(1.0, decay * (0.75 + 0.50 * (lower_wick - 0.45)))
                if strength > sweep_score_bull:
                    sweep_score_bull = strength
                    bull_sweep_recency = recency_rank

        prior_highs = [p for idx, p in swing_highs if (k - 25) <= idx < k]
        if prior_highs:
            key_high = max(prior_highs[-3:]) if len(prior_highs) >= 2 else prior_highs[-1]
            # Swept above swing high and closed back below it with >= 45% upper rejection wick
            if h_win[k] > key_high and bar_close < key_high and upper_wick >= 0.45:
                strength = min(1.0, decay * (0.75 + 0.50 * (upper_wick - 0.45)))
                if strength > sweep_score_bear:
                    sweep_score_bear = strength
                    bear_sweep_recency = recency_rank

    liquidity_sweep: str | None = None
    if sweep_score_bull > 0.0 and sweep_score_bear > 0.0:
        if bull_sweep_recency > bear_sweep_recency:
            liquidity_sweep = "BULLISH_SWEEP"
        elif bear_sweep_recency > bull_sweep_recency:
            liquidity_sweep = "BEARISH_SWEEP"
        elif sweep_score_bull >= sweep_score_bear:
            liquidity_sweep = "BULLISH_SWEEP"
        else:
            liquidity_sweep = "BEARISH_SWEEP"
    elif sweep_score_bull > 0.0:
        liquidity_sweep = "BULLISH_SWEEP"
    elif sweep_score_bear > 0.0:
        liquidity_sweep = "BEARISH_SWEEP"
    elif smc.liquidity_sweep == "BULLISH_SWEEP":
        liquidity_sweep = "BULLISH_SWEEP"
        sweep_score_bull = max(sweep_score_bull, 0.70)
    elif smc.liquidity_sweep == "BEARISH_SWEEP":
        liquidity_sweep = "BEARISH_SWEEP"
        sweep_score_bear = max(sweep_score_bear, 0.70)

    # 2. Wyckoff Spring / Upthrust & Bollinger (20, 2) Fakeout (mirror-symmetric)
    c_series = pd.Series(c, dtype=float)
    bb_mid = c_series.rolling(window=20, min_periods=20).mean().to_numpy(dtype=float)
    bb_std = c_series.rolling(window=20, min_periods=20).std(ddof=0).to_numpy(dtype=float)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std

    fakeout_score_bull = 0.0
    fakeout_score_bear = 0.0
    wyckoff_pattern: str | None = None
    bb_fakeout: str | None = None

    _r_last, body_last, l_wick_last, u_wick_last = _candle_body_and_wicks(
        float(o[-1]), float(h[-1]), float(l[-1]), float(c[-1])
    )
    if not np.isnan(bb_lower[-1]) and not np.isnan(bb_upper[-1]):
        for prev_idx, decay in ((-2, 1.0), (-3, 0.80)):
            if abs(prev_idx) > n or np.isnan(bb_lower[prev_idx]) or np.isnan(bb_upper[prev_idx]):
                continue
            closed_outside_low = c[prev_idx] < bb_lower[prev_idx] or (
                l[prev_idx] < bb_lower[prev_idx] and c[prev_idx] < o[prev_idx]
            )
            snapped_in_bull = c[-1] > bb_lower[-1] and (body_last >= 0.30 or l_wick_last >= 0.45)
            if closed_outside_low and snapped_in_bull:
                fakeout_score_bull = max(fakeout_score_bull, min(1.0, decay * (0.75 + 0.35 * max(0.0, body_last))))

            closed_outside_high = c[prev_idx] > bb_upper[prev_idx] or (
                h[prev_idx] > bb_upper[prev_idx] and c[prev_idx] > o[prev_idx]
            )
            snapped_in_bear = c[-1] < bb_upper[-1] and (body_last <= -0.30 or u_wick_last >= 0.45)
            if closed_outside_high and snapped_in_bear:
                fakeout_score_bear = max(fakeout_score_bear, min(1.0, decay * (0.75 + 0.35 * max(0.0, -body_last))))

        # Also detect single-bar Wick Spring / Upthrust at support/resistance
        if fakeout_score_bull == 0.0 and l[-1] < bb_lower[-1] and c[-1] > bb_lower[-1] and l_wick_last >= 0.48:
            fakeout_score_bull = 0.72
        if fakeout_score_bear == 0.0 and h[-1] > bb_upper[-1] and c[-1] < bb_upper[-1] and u_wick_last >= 0.48:
            fakeout_score_bear = 0.72

    if fakeout_score_bull > fakeout_score_bear and fakeout_score_bull > 0.0:
        wyckoff_pattern = "SPRING"
        bb_fakeout = "BULL_FAKEOUT"
    elif fakeout_score_bear > fakeout_score_bull and fakeout_score_bear > 0.0:
        wyckoff_pattern = "UPTHRUST"
        bb_fakeout = "BEAR_FAKEOUT"

    # 3. Institutional Order Block / Fair Value Gap Reclaim (mirror-symmetric)
    reclaim_score_bull = 0.0
    reclaim_score_bear = 0.0
    zone_reclaim: str | None = None

    bull_zone = smc.near_bull_ob or smc.near_bull_fvg
    bear_zone = smc.near_bear_ob or smc.near_bear_fvg
    bull_rejection = c[-1] > o[-1] or l_wick_last >= 0.40 or live_close > float(c[-1]) + 0.05 * max(atr, 1e-9)
    bear_rejection = c[-1] < o[-1] or u_wick_last >= 0.40 or live_close < float(c[-1]) - 0.05 * max(atr, 1e-9)

    if bull_zone:
        reclaim_score_bull = 0.90 if (bull_rejection and (smc.near_bull_ob and smc.near_bull_fvg)) else (
            0.75 if bull_rejection else 0.35
        )
    if bear_zone:
        reclaim_score_bear = 0.90 if (bear_rejection and (smc.near_bear_ob and smc.near_bear_fvg)) else (
            0.75 if bear_rejection else 0.35
        )

    if reclaim_score_bull > reclaim_score_bear and reclaim_score_bull >= 0.65:
        zone_reclaim = "BULL_ZONE_RECLAIM"
    elif reclaim_score_bear > reclaim_score_bull and reclaim_score_bear >= 0.65:
        zone_reclaim = "BEAR_ZONE_RECLAIM"

    # Mirror-symmetric aggregate manipulation score [0..1]
    raw_bull = 0.42 * sweep_score_bull + 0.33 * fakeout_score_bull + 0.25 * reclaim_score_bull
    raw_bear = 0.42 * sweep_score_bear + 0.33 * fakeout_score_bear + 0.25 * reclaim_score_bear

    bull_hits = int(sweep_score_bull > 0) + int(fakeout_score_bull > 0) + int(reclaim_score_bull >= 0.65)
    bear_hits = int(sweep_score_bear > 0) + int(fakeout_score_bear > 0) + int(reclaim_score_bear >= 0.65)
    if bull_hits >= 2:
        raw_bull = min(1.0, raw_bull + 0.14)
    if bear_hits >= 2:
        raw_bear = min(1.0, raw_bear + 0.14)

    bull_score = round(min(1.0, raw_bull), 3)
    bear_score = round(min(1.0, raw_bear), 3)

    if liquidity_sweep:
        primary_tag = "SWEEP"
        summary = "Liquidity Sweep (Stop Hunt) +" if liquidity_sweep == "BULLISH_SWEEP" else "Liquidity Sweep (Stop Hunt) -"
    elif wyckoff_pattern:
        primary_tag = wyckoff_pattern
        summary = "Wyckoff Spring (BB Fakeout)" if wyckoff_pattern == "SPRING" else "Wyckoff Upthrust (BB Fakeout)"
    elif zone_reclaim:
        primary_tag = "ZONE_RECLAIM"
        summary = "Bull OB/FVG Reclaim" if zone_reclaim == "BULL_ZONE_RECLAIM" else "Bear OB/FVG Reclaim"
    elif smc.choch_type or smc.bos_type:
        primary_tag = "BOS"
        summary = (smc.choch_type or smc.bos_type or "BOS").replace("_", " ").title()
    else:
        primary_tag = "STRUCTURE"
        summary = f"{smc.bias.title()} Structure"

    return ManipulationSnapshot(
        liquidity_sweep=liquidity_sweep,
        wyckoff_pattern=wyckoff_pattern,
        bb_fakeout=bb_fakeout,
        zone_reclaim=zone_reclaim,
        sweep_score_bull=round(sweep_score_bull, 3),
        sweep_score_bear=round(sweep_score_bear, 3),
        fakeout_score_bull=round(fakeout_score_bull, 3),
        fakeout_score_bear=round(fakeout_score_bear, 3),
        reclaim_score_bull=round(reclaim_score_bull, 3),
        reclaim_score_bear=round(reclaim_score_bear, 3),
        bull_score=bull_score,
        bear_score=bear_score,
        primary_tag=primary_tag,
        summary_text=summary,
    )
