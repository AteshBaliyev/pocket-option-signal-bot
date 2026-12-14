"""Real-time Order Flow, CVD Divergence, Institutional Absorption & BTC Market Leader Filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from engine.smc_structure import SMCSnapshot


@dataclass(frozen=True, slots=True)
class AggTradesSnapshot:
    """Real-time aggressive taker buy/sell pressure and velocity from Binance aggTrades."""

    symbol: str
    buy_pressure_pct: float  # 0..100
    sell_pressure_pct: float  # 0..100
    trade_count: int
    window_seconds: float
    velocity_tps: float  # trades per second
    price_velocity_bps: float  # price move across aggTrades window in bps
    total_quote_vol: float
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Distance-weighted top-10 Order Book Imbalance (OBI) from live Binance depth."""

    symbol: str
    bid_pct: float  # 0..100
    ask_pct: float  # 0..100
    best_bid: float
    best_ask: float
    spread_bps: float
    weighted_bid_vol: float
    weighted_ask_vol: float
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class OrderFlowSnapshot:
    """Computed Volume Delta, Relative Volume (RVOL), CVD divergence, and Absorption state."""

    has_real_delta: bool
    delta_bias: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    closed_delta_ratio: float  # -1.0 .. +1.0 on last closed bar
    live_delta_ratio: float  # -1.0 .. +1.0 on forming bar
    cvd_slope_norm: float  # 5-bar normalized CVD momentum
    cvd_divergence: str | None  # "BULLISH_CVD_DIV" | "BEARISH_CVD_DIV" | None
    absorption: str | None  # "BULLISH_ABSORPTION" | "BEARISH_ABSORPTION" | None
    closing_pressure: float  # 0..1 candle close location proxy for FX
    rvol: float  # Current bar volume / SMA(volume, 20) (or range proxy on FX)
    liquidity_regime: str  # "HIGH" (>=1.25) | "NORMAL" | "THIN" (<0.65)
    rvol_is_proxy: bool
    taker_buy_ratio_pct: float  # 0..100 aggressive taker buy share
    summary_text: str


@dataclass(frozen=True, slots=True)
class BTCLeaderStatus:
    """Live BTCUSDT macro momentum & taker volume delta leader state for altcoins."""

    available: bool
    trend: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    change_1m_pct: float
    change_5m_pct: float
    delta_bias: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    block_alt_call: bool
    block_alt_put: bool
    summary_text: str


OBI_DECAY_WEIGHTS: tuple[float, ...] = (1.0, 0.75, 0.55, 0.40, 0.30, 0.22, 0.16, 0.12, 0.08, 0.05)


def compute_weighted_obi(
    symbol: str,
    bids: list[list[str | float]],
    asks: list[list[str | float]],
    updated_at: datetime,
) -> OrderBookSnapshot | None:
    """Compute Distance-Weighted Order Book Imbalance across top 10 bid/ask levels."""
    if not bids or not asks:
        return None

    weighted_bid = 0.0
    weighted_ask = 0.0
    for level, weight in zip(bids[:10], OBI_DECAY_WEIGHTS):
        weighted_bid += float(level[1]) * weight
    for level, weight in zip(asks[:10], OBI_DECAY_WEIGHTS):
        weighted_ask += float(level[1]) * weight

    total_weighted = weighted_bid + weighted_ask
    if total_weighted <= 0.0:
        return None

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    mid = (best_bid + best_ask) * 0.5
    spread_bps = ((best_ask - best_bid) / mid * 10000.0) if mid > 0 else 0.0

    bid_pct = (weighted_bid / total_weighted) * 100.0
    ask_pct = 100.0 - bid_pct

    return OrderBookSnapshot(
        symbol=symbol,
        bid_pct=round(bid_pct, 1),
        ask_pct=round(ask_pct, 1),
        best_bid=best_bid,
        best_ask=best_ask,
        spread_bps=round(spread_bps, 2),
        weighted_bid_vol=weighted_bid,
        weighted_ask_vol=weighted_ask,
        updated_at=updated_at,
    )


def compute_agg_trades_snapshot(
    symbol: str,
    trades: list[dict[str, object]],
    updated_at: datetime,
) -> AggTradesSnapshot | None:
    """Compute real-time Taker Buy Pressure % and short-term velocity from Binance aggTrades.

    In Binance aggTrades:
    - `m == False` (`isBuyerMaker == False`) -> aggressive market BUY lifting the ask
    - `m == True` (`isBuyerMaker == True`) -> aggressive market SELL hitting the bid
    """
    if not trades:
        return None

    now_ms = int(updated_at.timestamp() * 1000)
    cutoff_ms = now_ms - 60_000
    recent = [t for t in trades if int(t.get("T", 0)) >= cutoff_ms]
    sample = recent if len(recent) >= 12 else trades

    buy_quote = 0.0
    sell_quote = 0.0
    prices: list[float] = []
    times: list[int] = []

    for tr in sample:
        price = float(tr["p"])  # type: ignore[arg-type]
        qty = float(tr["q"])  # type: ignore[arg-type]
        ts = int(tr["T"])  # type: ignore[arg-type]
        is_buyer_maker = bool(tr["m"])
        notional = price * qty
        if is_buyer_maker:
            sell_quote += notional
        else:
            buy_quote += notional
        prices.append(price)
        times.append(ts)

    total_quote = buy_quote + sell_quote
    if total_quote <= 0.0 or not prices:
        return None

    buy_pct = (buy_quote / total_quote) * 100.0
    sell_pct = 100.0 - buy_pct
    window_sec = max((max(times) - min(times)) / 1000.0, 1.0)
    velocity_tps = len(sample) / window_sec
    first_p = prices[0]
    last_p = prices[-1]
    price_vel_bps = ((last_p - first_p) / first_p * 10000.0) if first_p > 0 else 0.0

    return AggTradesSnapshot(
        symbol=symbol,
        buy_pressure_pct=round(buy_pct, 1),
        sell_pressure_pct=round(sell_pct, 1),
        trade_count=len(sample),
        window_seconds=round(window_sec, 1),
        velocity_tps=round(velocity_tps, 2),
        price_velocity_bps=round(price_vel_bps, 2),
        total_quote_vol=total_quote,
        updated_at=updated_at,
    )


def analyze_orderflow(
    raw_df: pd.DataFrame,
    closed_df: pd.DataFrame,
    smc: SMCSnapshot,
    agg_trades: AggTradesSnapshot | None = None,
) -> OrderFlowSnapshot:
    """Analyze Relative Volume (RVOL), taker buy/sell delta, CVD divergence, and absorption."""
    has_real_delta = (
        "buy_vol" in closed_df.columns
        and "delta" in closed_df.columns
        and "cvd" in closed_df.columns
        and bool((closed_df["buy_vol"] > 0).any())
    )

    o = closed_df["open"].to_numpy(dtype=float)
    h = closed_df["high"].to_numpy(dtype=float)
    l = closed_df["low"].to_numpy(dtype=float)
    c = closed_df["close"].to_numpy(dtype=float)
    v = closed_df["volume"].to_numpy(dtype=float) if "volume" in closed_df.columns else np.zeros_like(c)

    last_range = max(h[-1] - l[-1], 1e-12)
    closing_pressure = float((c[-1] - l[-1]) / last_range)

    # Relative Volume (RVOL = current_volume / SMA(volume, 20)); FX falls back to range-activity ratio
    has_vol = bool(np.any(v > 0.0))
    if has_vol and len(v) >= 21:
        sma_vol_20 = float(np.mean(v[-21:-1]))
        rvol_closed = (float(v[-1]) / sma_vol_20) if sma_vol_20 > 1e-12 else 1.0
        # Also blend live forming bar pace only if forming bar already exceeds average
        live_v = float(raw_df.iloc[-1].get("volume", 0.0)) if len(raw_df) > len(closed_df) else 0.0
        rvol_live = (live_v / sma_vol_20) if sma_vol_20 > 1e-12 else 0.0
        rvol = max(rvol_closed, rvol_live)
        rvol_is_proxy = False
    else:
        ranges = np.maximum(h - l, 1e-12)
        if len(ranges) >= 21:
            sma_rng_20 = float(np.mean(ranges[-21:-1]))
            rvol = (float(ranges[-1]) / sma_rng_20) if sma_rng_20 > 1e-12 else 1.0
        else:
            rvol = 1.0
        rvol_is_proxy = True

    rvol = round(float(np.clip(rvol, 0.0, 8.0)), 2)
    if rvol >= 1.25:
        liquidity_regime = "HIGH"
    elif rvol < 0.65:
        liquidity_regime = "THIN"
    else:
        liquidity_regime = "NORMAL"

    # Symmetric Taker Buy Ratio % (live aggTrades -> closed candle taker buy_vol -> FX closing pressure)
    taker_buy_ratio_pct = closing_pressure * 100.0
    if agg_trades is not None:
        taker_buy_ratio_pct = float(agg_trades.buy_pressure_pct)
    elif has_real_delta:
        bv = closed_df["buy_vol"].to_numpy(dtype=float)
        vol_3 = float(np.sum(v[-3:])) if len(v) >= 3 else float(v[-1])
        bv_3 = float(np.sum(bv[-3:])) if len(bv) >= 3 else float(bv[-1])
        if vol_3 > 1e-12:
            taker_buy_ratio_pct = float(np.clip((bv_3 / vol_3) * 100.0, 0.0, 100.0))

    # Pre-compute CVD metrics if available so Absorption can verify buyer/seller absorption cleanly
    closed_delta_ratio = 0.0
    live_delta_ratio = 0.0
    cvd_slope_norm = 0.0
    cvd_divergence: str | None = None
    if has_real_delta:
        delta_closed = closed_df["delta"].to_numpy(dtype=float)
        cvd_closed = closed_df["cvd"].to_numpy(dtype=float)
        vol_closed = closed_df["volume"].to_numpy(dtype=float)

        closed_vol_last = max(float(vol_closed[-1]), 1e-9)
        closed_delta_ratio = float(np.clip(delta_closed[-1] / closed_vol_last, -1.0, 1.0))

        live_row = raw_df.iloc[-1]
        live_vol = max(float(live_row.get("volume", 0.0)), 1e-9)
        live_delta = float(live_row.get("delta", 0.0))
        live_delta_ratio = float(np.clip(live_delta / live_vol, -1.0, 1.0))

        avg_vol = float(np.mean(vol_closed[-20:])) if len(vol_closed) >= 20 else float(np.mean(vol_closed))
        avg_vol_safe = max(avg_vol, 1e-9)
        delta_5 = float(np.sum(delta_closed[-5:]))
        cvd_slope_norm = delta_5 / (5.0 * avg_vol_safe)

        # Symmetric CVD Divergence across confirmed swings (more recent swing wins if both appear)
        lookback = min(len(closed_df), 110)
        cvd_win = cvd_closed[-lookback:]
        bull_div_idx = -1
        bear_div_idx = -1
        if len(smc.swing_low_points) >= 2:
            (_i1, p1), (idx2, p2) = smc.swing_low_points[-2], smc.swing_low_points[-1]
            idx1 = _i1
            if idx2 >= len(cvd_win) - 35 and p2 <= p1 and cvd_win[idx2] > cvd_win[idx1]:
                bull_div_idx = idx2
        if len(smc.swing_high_points) >= 2:
            (_i1, p1), (idx2, p2) = smc.swing_high_points[-2], smc.swing_high_points[-1]
            idx1 = _i1
            if idx2 >= len(cvd_win) - 35 and p2 >= p1 and cvd_win[idx2] < cvd_win[idx1]:
                bear_div_idx = idx2
        if bull_div_idx >= 0 and bull_div_idx >= bear_div_idx:
            cvd_divergence = "BULLISH_CVD_DIV"
        elif bear_div_idx > bull_div_idx and bear_div_idx >= 0:
            cvd_divergence = "BEARISH_CVD_DIV"

    # Mirror-Symmetric Institutional Absorption check:
    # High participation (RVOL > 1.4) at local extreme / S-R zone + opposing taker absorption
    absorption: str | None = None
    if len(c) >= 12:
        new_local_low = float(np.min(l[-2:])) <= float(np.min(l[-12:-2]))
        new_local_high = float(np.max(h[-2:])) >= float(np.max(h[-12:-2]))
        near_bull_zone = (
            new_local_low
            or smc.near_bull_ob
            or smc.near_bull_fvg
            or smc.liquidity_sweep == "BULLISH_SWEEP"
            or (-0.85 <= smc.poc_dist_atr <= 0.45)
        )
        near_bear_zone = (
            new_local_high
            or smc.near_bear_ob
            or smc.near_bear_fvg
            or smc.liquidity_sweep == "BEARISH_SWEEP"
            or (-0.45 <= smc.poc_dist_atr <= 0.85)
        )
        rng_last = max(float(h[-1] - l[-1]), 1e-12)
        body_ratio_last = abs(float(c[-1] - o[-1])) / rng_last
        l_wick_last = max(0.0, min(float(o[-1]), float(c[-1])) - float(l[-1])) / rng_last
        u_wick_last = max(0.0, float(h[-1]) - max(float(o[-1]), float(c[-1]))) / rng_last

        bull_abs = (
            rvol > 1.4
            and near_bull_zone
            and (
                (has_real_delta and (taker_buy_ratio_pct > 53.0 or cvd_slope_norm > 0.04))
                or (body_ratio_last < 0.38 and l_wick_last >= 0.42)
            )
        )
        bear_abs = (
            rvol > 1.4
            and near_bear_zone
            and (
                (has_real_delta and (taker_buy_ratio_pct < 47.0 or cvd_slope_norm < -0.04))
                or (body_ratio_last < 0.38 and u_wick_last >= 0.42)
            )
        )
        if bull_abs and not bear_abs:
            absorption = "BULLISH_ABSORPTION"
        elif bear_abs and not bull_abs:
            absorption = "BEARISH_ABSORPTION"
        elif bull_abs and bear_abs:
            absorption = "BULLISH_ABSORPTION" if taker_buy_ratio_pct >= 50.0 else "BEARISH_ABSORPTION"

    if not has_real_delta:
        if closing_pressure >= 0.65 and c[-1] > o[-1]:
            delta_bias = "BULLISH"
        elif closing_pressure <= 0.35 and c[-1] < o[-1]:
            delta_bias = "BEARISH"
        else:
            delta_bias = "NEUTRAL"
        summary = f"RVOL {rvol:.2f}x | Price Pressure {closing_pressure*100:.0f}% (Spot FX)"
        if absorption:
            summary += f" | {'Bull Abs' if 'BULL' in absorption else 'Bear Abs'}"
        return OrderFlowSnapshot(
            has_real_delta=False,
            delta_bias=delta_bias,
            closed_delta_ratio=0.0,
            live_delta_ratio=0.0,
            cvd_slope_norm=0.0,
            cvd_divergence=None,
            absorption=absorption,
            closing_pressure=round(closing_pressure, 3),
            rvol=rvol,
            liquidity_regime=liquidity_regime,
            rvol_is_proxy=rvol_is_proxy,
            taker_buy_ratio_pct=round(taker_buy_ratio_pct, 1),
            summary_text=summary,
        )

    if cvd_slope_norm >= 0.05 and (closed_delta_ratio > 0 or live_delta_ratio > 0.05):
        delta_bias = "BULLISH"
    elif cvd_slope_norm <= -0.05 and (closed_delta_ratio < 0 or live_delta_ratio < -0.05):
        delta_bias = "BEARISH"
    elif live_delta_ratio >= 0.15 and closed_delta_ratio >= 0:
        delta_bias = "BULLISH"
    elif live_delta_ratio <= -0.15 and closed_delta_ratio <= 0:
        delta_bias = "BEARISH"
    else:
        delta_bias = "NEUTRAL"

    parts = [f"RVOL {rvol:.2f}x", f"5m-CVD {cvd_slope_norm:+.2f}", f"Buy {taker_buy_ratio_pct:.0f}%"]
    if cvd_divergence:
        parts.append("Bull CVD Div" if "BULL" in cvd_divergence else "Bear CVD Div")
    if absorption:
        parts.append("Bull Abs" if "BULL" in absorption else "Bear Abs")

    return OrderFlowSnapshot(
        has_real_delta=True,
        delta_bias=delta_bias,
        closed_delta_ratio=round(closed_delta_ratio, 3),
        live_delta_ratio=round(live_delta_ratio, 3),
        cvd_slope_norm=round(cvd_slope_norm, 3),
        cvd_divergence=cvd_divergence,
        absorption=absorption,
        closing_pressure=round(closing_pressure, 3),
        rvol=rvol,
        liquidity_regime=liquidity_regime,
        rvol_is_proxy=rvol_is_proxy,
        taker_buy_ratio_pct=round(taker_buy_ratio_pct, 1),
        summary_text=" | ".join(parts),
    )


def check_btc_leader(
    btc_1m: pd.DataFrame | None,
    btc_5m: pd.DataFrame | None,
) -> BTCLeaderStatus:
    """Evaluate BTCUSDT short-term trend and taker volume delta as market leader filter."""
    if btc_1m is None or len(btc_1m) < 15 or btc_5m is None or len(btc_5m) < 25:
        return BTCLeaderStatus(
            available=False,
            trend="NEUTRAL",
            change_1m_pct=0.0,
            change_5m_pct=0.0,
            delta_bias="NEUTRAL",
            block_alt_call=False,
            block_alt_put=False,
            summary_text="BTC Leader: Syncing",
        )

    c1 = btc_1m["close"].astype(float)
    c5 = btc_5m["close"].astype(float)
    change_1m_pct = ((float(c1.iloc[-1]) / float(c1.iloc[-3])) - 1.0) * 100.0
    change_5m_pct = ((float(c5.iloc[-1]) / float(c5.iloc[-2])) - 1.0) * 100.0

    ema9 = c5.ewm(span=9, adjust=False).mean()
    ema21 = c5.ewm(span=21, adjust=False).mean()
    ema_bull = float(ema9.iloc[-1]) > float(ema21.iloc[-1]) and float(c5.iloc[-1]) > float(ema21.iloc[-1])
    ema_bear = float(ema9.iloc[-1]) < float(ema21.iloc[-1]) and float(c5.iloc[-1]) < float(ema21.iloc[-1])

    delta_bias = "NEUTRAL"
    delta_ratio = 0.0
    if "delta" in btc_1m.columns and "volume" in btc_1m.columns:
        d_sum = float(btc_1m["delta"].tail(4).sum())
        v_sum = max(float(btc_1m["volume"].tail(4).sum()), 1e-9)
        delta_ratio = d_sum / v_sum
        if delta_ratio >= 0.08:
            delta_bias = "BULLISH"
        elif delta_ratio <= -0.08:
            delta_bias = "BEARISH"

    if (change_5m_pct > 0.08 or ema_bull) and delta_bias != "BEARISH":
        trend = "BULLISH"
    elif (change_5m_pct < -0.08 or ema_bear) and delta_bias != "BULLISH":
        trend = "BEARISH"
    else:
        trend = "NEUTRAL"

    # Hard conflict blockers: do not fight strong BTC impulse + opposing taker flow
    block_alt_call = (change_1m_pct <= -0.25 or change_5m_pct <= -0.40) and delta_ratio <= -0.08
    block_alt_put = (change_1m_pct >= 0.25 or change_5m_pct >= 0.40) and delta_ratio >= 0.08

    icon = "🟢" if trend == "BULLISH" else ("🔴" if trend == "BEARISH" else "🟡")
    summary = f"{icon} BTC {change_5m_pct:+.2f}% (5m) | Δ {delta_ratio*100:+.0f}%"

    return BTCLeaderStatus(
        available=True,
        trend=trend,
        change_1m_pct=round(change_1m_pct, 3),
        change_5m_pct=round(change_5m_pct, 3),
        delta_bias=delta_bias,
        block_alt_call=block_alt_call,
        block_alt_put=block_alt_put,
        summary_text=summary,
    )
