"""Pure NumPy and Pandas technical indicators with strict anti-repainting closed-candle evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.smc_structure import detect_confirmed_swings


@dataclass(slots=True)
class SwingLevels:
    """Detected swing highs/lows and market structure classification."""

    swing_high: float
    swing_low: float
    recent_highs: list[float]
    recent_lows: list[float]
    structure: str  # "BULLISH_HH_HL" | "BEARISH_LH_LL" | "RANGING"
    has_overhead_resistance: bool = True
    has_underlying_support: bool = True


@dataclass(slots=True)
class PriceActionSnapshot:
    """Completed candle price action characteristics (anti-repainting)."""

    is_bullish_candle: bool
    is_bearish_candle: bool
    body_ratio: float
    upper_wick_ratio: float
    lower_wick_ratio: float
    bullish_engulfing: bool
    bearish_engulfing: bool
    bullish_pinbar: bool
    bearish_pinbar: bool
    label: str


@dataclass(slots=True)
class IndicatorSnapshot:
    """Complete computed quantitative indicators evaluated on completed closed candles."""

    timeframe: str
    bars_count: int
    last_bar_time: pd.Timestamp
    closed_bar_time: pd.Timestamp
    close: float  # Last completed closed candle close
    live_close: float  # Real-time forming candle price
    prev_close: float
    open: float
    high: float
    low: float

    ema9: float
    prev_ema9: float
    ema20: float
    prev_ema20: float
    ema21: float
    prev_ema21: float
    ema50: float

    rsi: float
    prev_rsi: float
    rsi_divergence: str | None  # "BULLISH_REGULAR" | "BULLISH_HIDDEN" | "BEARISH_REGULAR" | "BEARISH_HIDDEN" | None

    stoch_k: float
    prev_stoch_k: float
    stoch_d: float

    adx: float
    prev_adx: float
    plus_di: float
    minus_di: float

    atr: float
    atr_sma20: float
    atr_pct: float
    atr_ratio: float

    bb_upper: float
    bb_middle: float
    bb_lower: float
    bb_percent_b: float
    bb_bandwidth: float

    squeeze_active: bool
    squeeze_breakout: str | None  # "BULLISH_SQUEEZE_BO" | "BEARISH_SQUEEZE_BO" | None

    vwap: float
    vwap_is_tick_proxy: bool

    swing: SwingLevels
    price_action: PriceActionSnapshot


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Compute Exponential Moving Average using pandas ewm."""
    return series.astype(float).ewm(span=period, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI) purely with NumPy/Pandas."""
    close = series.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    avg_gain_np = avg_gain.to_numpy(dtype=float)
    avg_loss_np = avg_loss.to_numpy(dtype=float)

    rsi_np = np.full_like(avg_gain_np, np.nan, dtype=float)
    valid = ~np.isnan(avg_gain_np) & ~np.isnan(avg_loss_np)

    zero_loss = valid & (avg_loss_np == 0.0)
    zero_gain = valid & (avg_gain_np == 0.0) & (avg_loss_np > 0.0)
    normal = valid & (avg_loss_np > 0.0) & (avg_gain_np > 0.0)

    rsi_np[zero_loss] = np.where(avg_gain_np[zero_loss] == 0.0, 50.0, 100.0)
    rsi_np[zero_gain] = 0.0
    rs = avg_gain_np[normal] / avg_loss_np[normal]
    rsi_np[normal] = 100.0 - (100.0 / (1.0 + rs))

    return pd.Series(rsi_np, index=series.index, name=f"rsi_{period}")


def compute_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Compute slow Stochastic %K and %D purely with NumPy/Pandas."""
    h = high.astype(float)
    l = low.astype(float)
    c = close.astype(float)

    lowest_low = l.rolling(window=k_period, min_periods=k_period).min()
    highest_high = h.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)

    fast_k = (100.0 * (c - lowest_low) / denom).fillna(50.0)
    stoch_k = fast_k.rolling(window=smooth_k, min_periods=1).mean()
    stoch_d = stoch_k.rolling(window=d_period, min_periods=1).mean()
    return stoch_k, stoch_d


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Compute Wilder's True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Compute Wilder's Average True Range (ATR)."""
    tr = _true_range(high.astype(float), low.astype(float), close.astype(float))
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Wilder's ADX, +DI, and -DI purely with NumPy/Pandas."""
    h = high.astype(float)
    l = low.astype(float)
    c = close.astype(float)

    up_move = h.diff()
    down_move = -l.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=h.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=h.index,
    )

    tr = _true_range(h, l, c)
    tr_smooth = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_dm_smooth = plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    minus_dm_smooth = minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    safe_tr = tr_smooth.replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm_smooth / safe_tr)
    minus_di = 100.0 * (minus_dm_smooth / safe_tr)

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def compute_bollinger_bands(
    close: pd.Series, period: int = 20, std_dev: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Bands (upper, middle, lower, %B, bandwidth)."""
    c = close.astype(float)
    middle = c.rolling(window=period, min_periods=period).mean()
    std = c.rolling(window=period, min_periods=period).std(ddof=0)

    upper = middle + (std_dev * std)
    lower = middle - (std_dev * std)

    band_width_abs = (upper - lower).replace(0.0, np.nan)
    percent_b = ((c - lower) / band_width_abs).fillna(0.5)
    bandwidth = ((upper - lower) / middle.replace(0.0, np.nan)).fillna(0.0)

    return upper, middle, lower, percent_b, bandwidth


def compute_volatility_squeeze(
    close: pd.Series,
    bb_upper: pd.Series,
    bb_lower: pd.Series,
    ema20: pd.Series,
    atr20: pd.Series,
    kc_mult: float = 1.5,
) -> tuple[bool, str | None]:
    """Detect Bollinger-inside-Keltner volatility squeeze and fresh squeeze breakout."""
    kc_upper = ema20 + (kc_mult * atr20)
    kc_lower = ema20 - (kc_mult * atr20)

    in_squeeze = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    if len(in_squeeze) < 4:
        return False, None

    squeeze_now = bool(in_squeeze.iloc[-1])
    was_in_squeeze = bool(in_squeeze.iloc[-4:-1].any())

    breakout: str | None = None
    if was_in_squeeze and not squeeze_now:
        c_now = float(close.iloc[-1])
        c_prev = float(close.iloc[-2])
        if c_now > float(bb_upper.iloc[-1]) * 0.9995 and c_now > c_prev:
            breakout = "BULLISH_SQUEEZE_BO"
        elif c_now < float(bb_lower.iloc[-1]) * 1.0005 and c_now < c_prev:
            breakout = "BEARISH_SQUEEZE_BO"

    return squeeze_now, breakout


def detect_rsi_divergence(
    high: pd.Series,
    low: pd.Series,
    rsi: pd.Series,
    lookback: int = 80,
) -> str | None:
    """Automatically detect Regular and Hidden RSI divergences on confirmed swing pivots."""
    h = high.astype(float).tail(lookback).to_numpy()
    l = low.astype(float).tail(lookback).to_numpy()
    r = rsi.astype(float).tail(lookback).to_numpy()
    n = len(h)
    if n < 20:
        return None

    highs, lows = detect_confirmed_swings(h, l, left=3, right=3)

    bull_div: tuple[int, str] | None = None
    bear_div: tuple[int, str] | None = None

    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if i2 >= n - 25 and not (np.isnan(r[i1]) or np.isnan(r[i2])):
            if p2 < p1 and r[i2] > r[i1] + 1.5 and r[i1] <= 46.0:
                bull_div = (i2, "BULLISH_REGULAR")
            elif p2 > p1 and r[i2] < r[i1] - 1.5 and r[i2] <= 55.0:
                bull_div = (i2, "BULLISH_HIDDEN")

    if len(highs) >= 2:
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if i2 >= n - 25 and not (np.isnan(r[i1]) or np.isnan(r[i2])):
            if p2 > p1 and r[i2] < r[i1] - 1.5 and r[i1] >= 54.0:
                bear_div = (i2, "BEARISH_REGULAR")
            elif p2 < p1 and r[i2] > r[i1] + 1.5 and r[i2] >= 45.0:
                bear_div = (i2, "BEARISH_HIDDEN")

    if bull_div and bear_div:
        return bull_div[1] if bull_div[0] >= bear_div[0] else bear_div[1]
    if bull_div:
        return bull_div[1]
    if bear_div:
        return bear_div[1]
    return None


def compute_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> tuple[pd.Series, bool]:
    """Compute intraday UTC session VWAP.

    If exchange volume is unavailable (all zeros, common in spot FX feeds),
    falls back cleanly to range-weighted activity proxy so VWAP stays meaningful.
    """
    h = high.astype(float)
    l = low.astype(float)
    c = close.astype(float)
    v = volume.astype(float).fillna(0.0)

    typical_price = (h + l + c) / 3.0
    is_tick_proxy = bool((v <= 0.0).all())
    weights = ((h - l).clip(lower=1e-9)) if is_tick_proxy else v.clip(lower=1e-9)

    pv = typical_price * weights

    if isinstance(close.index, pd.DatetimeIndex):
        session_dates = close.index.tz_convert("UTC").date if close.index.tz is not None else close.index.date
        cum_pv = pv.groupby(session_dates).cumsum()
        cum_w = weights.groupby(session_dates).cumsum()
    else:
        cum_pv = pv.cumsum()
        cum_w = weights.cumsum()

    vwap = cum_pv / cum_w.replace(0.0, np.nan)
    return vwap.ffill().fillna(typical_price), is_tick_proxy


def compute_swing_levels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left: int = 3,
    right: int = 3,
    lookback: int = 90,
) -> SwingLevels:
    """Detect confirmed fractal Swing Highs / Swing Lows without lookahead bias."""
    h = high.astype(float).tail(lookback).to_numpy()
    l = low.astype(float).tail(lookback).to_numpy()
    current_close = float(close.iloc[-1])

    high_pts, low_pts = detect_confirmed_swings(h, l, left=left, right=right)
    swing_highs = [p for _, p in high_pts]
    swing_lows = [p for _, p in low_pts]

    n = len(h)
    fallback_high = float(np.max(h[:-1])) if n > 1 else float(np.max(h))
    fallback_low = float(np.min(l[:-1])) if n > 1 else float(np.min(l))

    above_highs = [p for p in swing_highs if p > current_close]
    below_lows = [p for p in swing_lows if p < current_close]

    nearest_high = min(above_highs) if above_highs else (swing_highs[-1] if swing_highs else fallback_high)
    nearest_low = max(below_lows) if below_lows else (swing_lows[-1] if swing_lows else fallback_low)

    structure = "RANGING"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1] > swing_highs[-2]
        hl = swing_lows[-1] > swing_lows[-2]
        lh = swing_highs[-1] < swing_highs[-2]
        ll = swing_lows[-1] < swing_lows[-2]
        if hh and hl:
            structure = "BULLISH_HH_HL"
        elif lh and ll:
            structure = "BEARISH_LH_LL"

    return SwingLevels(
        swing_high=nearest_high,
        swing_low=nearest_low,
        recent_highs=swing_highs[-4:],
        recent_lows=swing_lows[-4:],
        structure=structure,
        has_overhead_resistance=bool(above_highs),
        has_underlying_support=bool(below_lows),
    )


def detect_price_action(
    open_s: pd.Series, high_s: pd.Series, low_s: pd.Series, close_s: pd.Series
) -> PriceActionSnapshot:
    """Analyze completed candle and prior candle for institutional price-action confirmations."""
    o = float(open_s.iloc[-1])
    h = float(high_s.iloc[-1])
    l = float(low_s.iloc[-1])
    c = float(close_s.iloc[-1])

    prev_o = float(open_s.iloc[-2]) if len(open_s) >= 2 else o
    prev_c = float(close_s.iloc[-2]) if len(close_s) >= 2 else c

    candle_range = max(h - l, 1e-12)
    body = abs(c - o)
    body_top = max(o, c)
    body_bottom = min(o, c)

    upper_wick = max(0.0, h - body_top)
    lower_wick = max(0.0, body_bottom - l)

    body_ratio = body / candle_range
    upper_wick_ratio = upper_wick / candle_range
    lower_wick_ratio = lower_wick / candle_range

    is_bull = c > o
    is_bear = c < o

    bullish_engulfing = (
        len(close_s) >= 2
        and prev_c < prev_o
        and is_bull
        and c >= prev_o
        and o <= prev_c
        and body > abs(prev_c - prev_o) * 1.02
    )
    bearish_engulfing = (
        len(close_s) >= 2
        and prev_c > prev_o
        and is_bear
        and c <= prev_o
        and o >= prev_c
        and body > abs(prev_c - prev_o) * 1.02
    )

    bullish_pinbar = lower_wick_ratio >= 0.55 and body_ratio <= 0.35 and upper_wick_ratio <= 0.22
    bearish_pinbar = upper_wick_ratio >= 0.55 and body_ratio <= 0.35 and lower_wick_ratio <= 0.22

    if bullish_engulfing:
        label = "Bullish Engulfing"
    elif bearish_engulfing:
        label = "Bearish Engulfing"
    elif bullish_pinbar:
        label = f"Bullish Pinbar ({lower_wick_ratio*100:.0f}% wick)"
    elif bearish_pinbar:
        label = f"Bearish Pinbar ({upper_wick_ratio*100:.0f}% wick)"
    elif is_bull:
        label = f"Bullish Close ({body_ratio*100:.0f}% body)"
    elif is_bear:
        label = f"Bearish Close ({body_ratio*100:.0f}% body)"
    else:
        label = "Doji / Indecision"

    return PriceActionSnapshot(
        is_bullish_candle=is_bull,
        is_bearish_candle=is_bear,
        body_ratio=round(body_ratio, 3),
        upper_wick_ratio=round(upper_wick_ratio, 3),
        lower_wick_ratio=round(lower_wick_ratio, 3),
        bullish_engulfing=bullish_engulfing,
        bearish_engulfing=bearish_engulfing,
        bullish_pinbar=bullish_pinbar,
        bearish_pinbar=bearish_pinbar,
        label=label,
    )


def compute_indicator_snapshot(
    df: pd.DataFrame,
    timeframe: str,
    min_bars: int = 55,
    closed_only: bool = True,
) -> IndicatorSnapshot | None:
    """Compute full quantitative IndicatorSnapshot strictly on completed closed candles.

    When `closed_only=True` and enough rows exist, `df.iloc[:-1]` is analyzed so
    `iloc[-2]` of the raw feed is the latest evaluated closed candle (zero repainting),
    while `live_close` preserves the real-time price from `df.iloc[-1]`.
    """
    if df is None or len(df) < min_bars:
        return None

    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(df.columns):
        return None

    clean_df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    if len(clean_df) < min_bars:
        return None

    if "volume" not in clean_df.columns:
        clean_df["volume"] = 0.0

    live_close = float(clean_df["close"].iloc[-1])
    last_bar_ts = clean_df.index[-1]
    if not isinstance(last_bar_ts, pd.Timestamp):
        last_bar_ts = pd.Timestamp.utcnow()

    eval_df = clean_df.iloc[:-1] if (closed_only and len(clean_df) >= min_bars + 1) else clean_df
    closed_bar_ts = eval_df.index[-1]
    if not isinstance(closed_bar_ts, pd.Timestamp):
        closed_bar_ts = last_bar_ts

    o = eval_df["open"].astype(float)
    h = eval_df["high"].astype(float)
    l = eval_df["low"].astype(float)
    c = eval_df["close"].astype(float)
    v = eval_df["volume"].astype(float)

    ema9 = compute_ema(c, 9)
    ema20 = compute_ema(c, 20)
    ema21 = compute_ema(c, 21)
    ema50 = compute_ema(c, 50)
    rsi = compute_rsi(c, 14)
    rsi_div = detect_rsi_divergence(h, l, rsi, lookback=80)
    stoch_k, stoch_d = compute_stochastic(h, l, c, k_period=14, d_period=3, smooth_k=3)
    adx, plus_di, minus_di = compute_adx(h, l, c, 14)
    atr = compute_atr(h, l, c, 14)
    atr20 = compute_atr(h, l, c, 20)
    atr_sma20_series = atr.rolling(window=20, min_periods=10).mean()
    bb_upper, bb_mid, bb_lower, bb_pct_b, bb_bw = compute_bollinger_bands(c, 20, 2.0)
    squeeze_active, squeeze_bo = compute_volatility_squeeze(c, bb_upper, bb_lower, ema20, atr20)
    vwap, vwap_proxy = compute_vwap(h, l, c, v)
    swing = compute_swing_levels(h, l, c, left=3, right=3, lookback=90)
    pa = detect_price_action(o, h, l, c)

    latest_closed = float(c.iloc[-1])
    latest_atr = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0.0
    latest_atr_sma20 = (
        float(atr_sma20_series.iloc[-1])
        if not np.isnan(atr_sma20_series.iloc[-1])
        else latest_atr
    )
    rolling_atr_med = float(atr.tail(50).median()) if len(atr) >= 20 else latest_atr
    atr_ratio = (latest_atr / rolling_atr_med) if rolling_atr_med > 0 else 1.0
    atr_pct = (latest_atr / latest_closed * 100.0) if latest_closed > 0 else 0.0

    required_latest = [
        float(ema9.iloc[-1]),
        float(ema20.iloc[-1]),
        float(ema21.iloc[-1]),
        float(ema50.iloc[-1]),
        float(rsi.iloc[-1]),
        float(adx.iloc[-1]),
        float(bb_upper.iloc[-1]),
        float(vwap.iloc[-1]),
    ]
    if any(np.isnan(val) for val in required_latest):
        return None

    return IndicatorSnapshot(
        timeframe=timeframe,
        bars_count=len(eval_df),
        last_bar_time=last_bar_ts,
        closed_bar_time=closed_bar_ts,
        close=latest_closed,
        live_close=live_close,
        prev_close=float(c.iloc[-2]),
        open=float(o.iloc[-1]),
        high=float(h.iloc[-1]),
        low=float(l.iloc[-1]),
        ema9=float(ema9.iloc[-1]),
        prev_ema9=float(ema9.iloc[-2]),
        ema20=float(ema20.iloc[-1]),
        prev_ema20=float(ema20.iloc[-2]),
        ema21=float(ema21.iloc[-1]),
        prev_ema21=float(ema21.iloc[-2]),
        ema50=float(ema50.iloc[-1]),
        rsi=float(rsi.iloc[-1]),
        prev_rsi=float(rsi.iloc[-2]),
        rsi_divergence=rsi_div,
        stoch_k=float(stoch_k.iloc[-1]),
        prev_stoch_k=float(stoch_k.iloc[-2]),
        stoch_d=float(stoch_d.iloc[-1]),
        adx=float(adx.iloc[-1]),
        prev_adx=float(adx.iloc[-2]),
        plus_di=float(plus_di.iloc[-1]),
        minus_di=float(minus_di.iloc[-1]),
        atr=latest_atr,
        atr_sma20=latest_atr_sma20,
        atr_pct=atr_pct,
        atr_ratio=atr_ratio,
        bb_upper=float(bb_upper.iloc[-1]),
        bb_middle=float(bb_mid.iloc[-1]),
        bb_lower=float(bb_lower.iloc[-1]),
        bb_percent_b=float(bb_pct_b.iloc[-1]),
        bb_bandwidth=float(bb_bw.iloc[-1]),
        squeeze_active=squeeze_active,
        squeeze_breakout=squeeze_bo,
        vwap=float(vwap.iloc[-1]),
        vwap_is_tick_proxy=vwap_proxy,
        swing=swing,
        price_action=pa,
    )
