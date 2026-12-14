"""Smart Money Concepts (SMC) & Session Volume Profile analysis (anti-repainting, pure NumPy/Pandas)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class PriceZone:
    """Active Order Block or Fair Value Gap price zone."""

    kind: str  # "BULL_OB" | "BEAR_OB" | "BULL_FVG" | "BEAR_FVG"
    low: float
    high: float
    bar_index: int


@dataclass(slots=True)
class SMCSnapshot:
    """Institutional market structure, liquidity sweeps, OB/FVG proximity, and Volume Profile POC."""

    bias: str  # "BULLISH" | "BEARISH" | "RANGING"
    bos_type: str | None  # "BULLISH_BOS" | "BEARISH_BOS" | None
    choch_type: str | None  # "BULLISH_CHOCH" | "BEARISH_CHOCH" | None
    liquidity_sweep: str | None  # "BULLISH_SWEEP" | "BEARISH_SWEEP" | None

    swing_high: float
    swing_low: float
    swing_high_points: list[tuple[int, float]]
    swing_low_points: list[tuple[int, float]]
    has_overhead_resistance: bool
    has_underlying_support: bool

    near_bull_ob: bool
    near_bear_ob: bool
    near_bull_fvg: bool
    near_bear_fvg: bool

    poc_price: float
    poc_dist_atr: float
    poc_relation: str  # "BOUNCE_BULL" | "BOUNCE_BEAR" | "ABOVE_POC" | "BELOW_POC" | "OVEREXTENDED_HIGH" | "OVEREXTENDED_LOW"

    summary_text: str


def detect_confirmed_swings(
    high: np.ndarray,
    low: np.ndarray,
    left: int = 3,
    right: int = 3,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Detect confirmed fractal Swing Highs and Swing Lows strictly without lookahead."""
    n = len(high)
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    if n < left + right + 1:
        return highs, lows

    for i in range(left, n - right):
        win_h = high[i - left : i + right + 1]
        win_l = low[i - left : i + right + 1]
        if high[i] >= np.max(win_h) and int(np.sum(win_h == high[i])) == 1:
            highs.append((i, float(high[i])))
        if low[i] <= np.min(win_l) and int(np.sum(win_l == low[i])) == 1:
            lows.append((i, float(low[i])))
    return highs, lows


def compute_volume_profile_poc(
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    buckets: int = 24,
) -> float:
    """Compute Session Volume Profile Point of Control (POC) across the last 120 closed candles."""
    h = high[-120:]
    l = low[-120:]
    v = volume[-120:]
    if len(h) == 0:
        return 0.0

    p_min = float(np.min(l))
    p_max = float(np.max(h))
    if p_max - p_min <= 1e-12:
        return float((p_max + p_min) * 0.5)

    use_proxy = bool(np.all(v <= 0.0))
    weights = np.maximum(h - l, 1e-9) if use_proxy else np.maximum(v, 1e-9)

    edges = np.linspace(p_min, p_max, buckets + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    profile = np.zeros(buckets, dtype=float)

    for c_low, c_high, w in zip(l, h, weights):
        # Distribute each candle's volume across buckets touched by [c_low, c_high]
        low_idx = int(np.searchsorted(edges, c_low, side="right") - 1)
        high_idx = int(np.searchsorted(edges, c_high, side="left") - 1)
        low_idx = max(0, min(buckets - 1, low_idx))
        high_idx = max(low_idx, min(buckets - 1, high_idx))
        span = high_idx - low_idx + 1
        profile[low_idx : high_idx + 1] += float(w) / span

    poc_idx = int(np.argmax(profile))
    return float(mids[poc_idx])


def _detect_unmitigated_fvgs(
    high: np.ndarray, low: np.ndarray, atr: float, lookback: int = 60
) -> list[PriceZone]:
    """Find active unmitigated 3-candle Fair Value Gaps."""
    n = len(high)
    start = max(2, n - lookback)
    min_gap = max(atr * 0.12, 1e-9)
    zones: list[PriceZone] = []

    for i in range(start, n):
        # Bullish FVG: candle i low > candle i-2 high
        if low[i] - high[i - 2] >= min_gap:
            gap_low = float(high[i - 2])
            gap_high = float(low[i])
            mitigated = bool(np.any(low[i + 1 :] <= gap_low)) if i + 1 < n else False
            if not mitigated:
                zones.append(PriceZone(kind="BULL_FVG", low=gap_low, high=gap_high, bar_index=i - 1))

        # Bearish FVG: candle i high < candle i-2 low
        if low[i - 2] - high[i] >= min_gap:
            gap_low = float(high[i])
            gap_high = float(low[i - 2])
            mitigated = bool(np.any(high[i + 1 :] >= gap_high)) if i + 1 < n else False
            if not mitigated:
                zones.append(PriceZone(kind="BEAR_FVG", low=gap_low, high=gap_high, bar_index=i - 1))

    return zones[-6:]


def _detect_active_order_blocks(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: float,
    lookback: int = 65,
) -> list[PriceZone]:
    """Identify unmitigated institutional Order Blocks preceding impulsive displacement moves."""
    n = len(close)
    start = max(1, n - lookback)
    zones: list[PriceZone] = []
    impulse_thresh = max(atr * 1.15, 1e-9)

    for i in range(start, n - 1):
        body = abs(close[i] - open_[i])
        prev_bearish = close[i - 1] < open_[i - 1]
        prev_bullish = close[i - 1] > open_[i - 1]

        # Bullish displacement following a bearish candle
        if prev_bearish and close[i] > open_[i] and (body >= impulse_thresh or (close[i] - low[i - 1]) >= atr * 1.6):
            ob_low, ob_high = float(low[i - 1]), float(high[i - 1])
            invalidated = bool(np.any(close[i + 1 :] < ob_low))
            if not invalidated:
                zones.append(PriceZone(kind="BULL_OB", low=ob_low, high=ob_high, bar_index=i - 1))

        # Bearish displacement following a bullish candle
        if prev_bullish and close[i] < open_[i] and (body >= impulse_thresh or (high[i - 1] - close[i]) >= atr * 1.6):
            ob_low, ob_high = float(low[i - 1]), float(high[i - 1])
            invalidated = bool(np.any(close[i + 1 :] > ob_high))
            if not invalidated:
                zones.append(PriceZone(kind="BEAR_OB", low=ob_low, high=ob_high, bar_index=i - 1))

    return zones[-6:]


def analyze_smc_structure(
    closed_df: pd.DataFrame,
    *,
    live_close: float,
    atr: float,
) -> SMCSnapshot:
    """Compute Smart Money Concepts & Volume Profile strictly on completed closed candles."""
    o = closed_df["open"].to_numpy(dtype=float)
    h = closed_df["high"].to_numpy(dtype=float)
    l = closed_df["low"].to_numpy(dtype=float)
    c = closed_df["close"].to_numpy(dtype=float)
    v = closed_df["volume"].to_numpy(dtype=float) if "volume" in closed_df.columns else np.zeros_like(c)

    n = len(c)
    lookback = min(n, 110)
    o_w, h_w, l_w, c_w, v_w = o[-lookback:], h[-lookback:], l[-lookback:], c[-lookback:], v[-lookback:]

    swing_highs, swing_lows = detect_confirmed_swings(h_w, l_w, left=3, right=3)

    # Prior market structure bias
    bias = "RANGING"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1][1] > swing_highs[-2][1]
        hl = swing_lows[-1][1] > swing_lows[-2][1]
        lh = swing_highs[-1][1] < swing_highs[-2][1]
        ll = swing_lows[-1][1] < swing_lows[-2][1]
        if hh and hl:
            bias = "BULLISH"
        elif lh and ll:
            bias = "BEARISH"

    # BOS / CHoCH evaluation on latest closed bars
    bos_type: str | None = None
    choch_type: str | None = None
    last_closed = float(c_w[-1])
    recent_high_break = float(np.max(c_w[-6:]))
    recent_low_break = float(np.min(c_w[-6:]))

    # Symmetric BOS / CHoCH evaluation: when both happen within 6 bars, the more recent break wins
    prior_highs = [pt for pt in swing_highs if pt[0] < len(c_w) - 4]
    prior_lows = [pt for pt in swing_lows if pt[0] < len(c_w) - 4]

    bull_break_idx = -1
    bear_break_idx = -1
    if prior_highs:
        ref_high = prior_highs[-1][1]
        break_bars = [idx for idx in range(max(0, len(c_w) - 6), len(c_w)) if c_w[idx] > ref_high]
        if break_bars and last_closed >= ref_high * 0.9995:
            bull_break_idx = break_bars[-1]

    if prior_lows:
        ref_low = prior_lows[-1][1]
        break_bars = [idx for idx in range(max(0, len(c_w) - 6), len(c_w)) if c_w[idx] < ref_low]
        if break_bars and last_closed <= ref_low * 1.0005:
            bear_break_idx = break_bars[-1]

    if bull_break_idx >= 0 and bull_break_idx >= bear_break_idx:
        if bias == "BEARISH":
            choch_type = "BULLISH_CHOCH"
        else:
            bos_type = "BULLISH_BOS"
        bias = "BULLISH"
    elif bear_break_idx > bull_break_idx and bear_break_idx >= 0:
        if bias == "BULLISH":
            choch_type = "BEARISH_CHOCH"
        else:
            bos_type = "BEARISH_BOS"
        bias = "BEARISH"

    # Liquidity Sweep (Stop Hunt) on last 4 closed candles (symmetric wick-strength tie-break)
    liquidity_sweep: str | None = None
    sweep_check_bars = min(4, len(c_w))
    for k in range(len(c_w) - sweep_check_bars, len(c_w)):
        bar_range = max(h_w[k] - l_w[k], 1e-12)
        lower_wick_ratio = (min(o_w[k], c_w[k]) - l_w[k]) / bar_range
        upper_wick_ratio = (h_w[k] - max(o_w[k], c_w[k])) / bar_range

        bull_hit = 0.0
        bear_hit = 0.0
        eligible_lows = [p for idx, p in swing_lows if idx < k]
        if eligible_lows:
            target_low = eligible_lows[-1]
            if l_w[k] < target_low and c_w[k] > target_low and lower_wick_ratio >= 0.30:
                bull_hit = lower_wick_ratio

        eligible_highs = [p for idx, p in swing_highs if idx < k]
        if eligible_highs:
            target_high = eligible_highs[-1]
            if h_w[k] > target_high and c_w[k] < target_high and upper_wick_ratio >= 0.30:
                bear_hit = upper_wick_ratio

        if bull_hit > bear_hit and bull_hit > 0.0:
            liquidity_sweep = "BULLISH_SWEEP"
        elif bear_hit > bull_hit and bear_hit > 0.0:
            liquidity_sweep = "BEARISH_SWEEP"

    # Nearest swing levels above/below live price
    above_highs = [p for _, p in swing_highs if p > live_close]
    below_lows = [p for _, p in swing_lows if p < live_close]
    fallback_high = float(np.max(h_w))
    fallback_low = float(np.min(l_w))
    nearest_high = min(above_highs) if above_highs else (swing_highs[-1][1] if swing_highs else fallback_high)
    nearest_low = max(below_lows) if below_lows else (swing_lows[-1][1] if swing_lows else fallback_low)

    # Order Blocks & Fair Value Gaps proximity
    atr_safe = max(atr, 1e-9)
    tol = atr_safe * 0.45
    fvgs = _detect_unmitigated_fvgs(h_w, l_w, atr_safe)
    obs = _detect_active_order_blocks(o_w, h_w, l_w, c_w, atr_safe)

    recent_low = float(min(l_w[-1], live_close))
    recent_high = float(max(h_w[-1], live_close))

    near_bull_ob = any(
        z.kind == "BULL_OB" and (z.low - tol <= live_close <= z.high + tol or z.low - tol <= recent_low <= z.high + tol)
        for z in obs
    )
    near_bear_ob = any(
        z.kind == "BEAR_OB" and (z.low - tol <= live_close <= z.high + tol or z.low - tol <= recent_high <= z.high + tol)
        for z in obs
    )
    near_bull_fvg = any(
        z.kind == "BULL_FVG" and (z.low - tol <= live_close <= z.high + tol or z.low - tol <= recent_low <= z.high + tol)
        for z in fvgs
    )
    near_bear_fvg = any(
        z.kind == "BEAR_FVG" and (z.low - tol <= live_close <= z.high + tol or z.low - tol <= recent_high <= z.high + tol)
        for z in fvgs
    )

    # Volume Profile POC
    poc_price = compute_volume_profile_poc(h_w, l_w, v_w, buckets=24)
    poc_dist_atr = (live_close - poc_price) / atr_safe
    last_bull = c_w[-1] > o_w[-1]
    last_bear = c_w[-1] < o_w[-1]

    if abs(poc_dist_atr) <= 0.65 and live_close >= poc_price and last_bull:
        poc_relation = "BOUNCE_BULL"
    elif abs(poc_dist_atr) <= 0.65 and live_close <= poc_price and last_bear:
        poc_relation = "BOUNCE_BEAR"
    elif poc_dist_atr > 4.5:
        poc_relation = "OVEREXTENDED_HIGH"
    elif poc_dist_atr < -4.5:
        poc_relation = "OVEREXTENDED_LOW"
    elif live_close >= poc_price:
        poc_relation = "ABOVE_POC"
    else:
        poc_relation = "BELOW_POC"

    # Concise real telemetry summary
    tags: list[str] = []
    if choch_type:
        tags.append(choch_type.replace("_", " "))
    elif bos_type:
        tags.append(bos_type.replace("_", " "))
    else:
        tags.append(f"{bias} Structure")

    if liquidity_sweep:
        tags.append("Sweep+" if liquidity_sweep == "BULLISH_SWEEP" else "Sweep-")
    if near_bull_ob or near_bear_ob:
        tags.append("OB Zone")
    if near_bull_fvg or near_bear_fvg:
        tags.append("FVG Zone")
    tags.append(f"POC {poc_dist_atr:+.1f} ATR")

    return SMCSnapshot(
        bias=bias,
        bos_type=bos_type,
        choch_type=choch_type,
        liquidity_sweep=liquidity_sweep,
        swing_high=nearest_high,
        swing_low=nearest_low,
        swing_high_points=swing_highs,
        swing_low_points=swing_lows,
        has_overhead_resistance=bool(above_highs),
        has_underlying_support=bool(below_lows),
        near_bull_ob=near_bull_ob,
        near_bear_ob=near_bear_ob,
        near_bull_fvg=near_bull_fvg,
        near_bear_fvg=near_bear_fvg,
        poc_price=poc_price,
        poc_dist_atr=round(poc_dist_atr, 2),
        poc_relation=poc_relation,
        summary_text=" | ".join(tags),
    )
