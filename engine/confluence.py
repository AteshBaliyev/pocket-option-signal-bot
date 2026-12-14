"""Dual-Regime (TREND & RANGE) Multi-Expiry (S30/M1/M3/M5) Quantitative Duel Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from config import PairSpec, Settings
from engine.indicators import IndicatorSnapshot, compute_indicator_snapshot
from engine.news_filter import EconomicEvent, NewsFilter
from engine.orderflow import (
    AggTradesSnapshot,
    BTCLeaderStatus,
    OrderBookSnapshot,
    OrderFlowSnapshot,
    analyze_orderflow,
    check_btc_leader,
)
from engine.session_manager import SessionManager
from engine.smc_structure import SMCSnapshot, analyze_smc_structure

EXPIRY_MODES: dict[int, str] = {
    30: "S30",
    60: "M1",
    180: "M3",
    300: "M5",
}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _ramp(val: float, low: float, high: float, max_pts: float) -> float:
    """Linearly ramp from 0.0 at <= low up to max_pts at >= high."""
    if high <= low:
        return max_pts if val >= high else 0.0
    ratio = (val - low) / (high - low)
    return max(0.0, min(1.0, ratio)) * max_pts


def _inv_ramp(val: float, low: float, high: float, max_pts: float) -> float:
    """Linearly ramp from max_pts at <= low down to 0.0 at >= high."""
    return max_pts - _ramp(val, low, high, max_pts)


@dataclass(slots=True)
class ScanTrace:
    """Real computed market scan telemetry captured during live multi-stage scanning."""

    scanned_pairs: list[str]
    btc_status: str
    selected_pair: str
    expiry_seconds: int
    expiry_code: str
    regime: str  # "TREND" | "RANGE"
    direction: str  # "CALL" | "PUT" | "NO_TRADE"
    score: int  # Calibrated confidence % (55..94)
    signal_tier: str  # "STRONG" | "STABLE" | "SCALP" | "NEUTRAL_MARKET" | "BLOCKED"
    entry_price: float | None
    smc_summary: str
    orderbook_summary: str
    cvd_summary: str
    indicators_summary: str
    candle_summary: str
    risk_guard_summary: str
    short_reasons: list[str]


@dataclass(slots=True)
class SignalEvaluation:
    """Deterministic Dual-Regime quantitative evaluation result for a pair and expiry."""

    pair: str
    decision: str  # "CALL" | "PUT" | "NO_TRADE"
    score: int  # Calibrated Confidence % (55..94 when active, 0..57 if blocked/indecisive)
    call_score: int  # 0..100 raw duel score
    put_score: int  # 0..100 raw duel score
    direction: str | None  # "CALL" | "PUT" | None
    winning_direction: str  # "CALL" | "PUT" (used even if <58% for auto-scan tiebreak)
    signal_tier: str  # "STRONG" | "STABLE" | "SCALP" | "NEUTRAL_MARKET" | "BLOCKED"
    regime: str  # "TREND" | "RANGE" | "CLOSED"
    timeframe: str  # "S30" | "1m" | "5m"
    expiry_seconds: int
    expiry_minutes: int
    entry_price: float | None
    price_decimals: int
    session_name: str
    liquidity_grade: str
    reason_key: str
    reason_detail: str
    evaluated_at: datetime
    news_locked: bool = False
    locked_event: EconomicEvent | None = None
    upcoming_events: list[EconomicEvent] = field(default_factory=list)
    factors: dict[str, object] = field(default_factory=dict)
    scan_trace: ScanTrace | None = None

    @property
    def is_tradable(self) -> bool:
        """Return True when an actionable CALL or PUT verdict is issued."""
        return self.decision in {"CALL", "PUT"}


class ConfluenceEngine:
    """Dual-Regime (TREND + RANGE) Multi-Expiry CALL-vs-PUT Duel Quantitative Engine."""

    def __init__(
        self,
        settings: Settings,
        session_manager: SessionManager,
        news_filter: NewsFilter,
    ) -> None:
        self.settings = settings
        self.session_manager = session_manager
        self.news_filter = news_filter

    def evaluate_pair(
        self,
        pair: PairSpec,
        df_1m: pd.DataFrame | None,
        df_5m: pd.DataFrame | None,
        df_15m: pd.DataFrame | None,
        *,
        expiry_sec: int = 60,
        orderbook: OrderBookSnapshot | None = None,
        agg_trades: AggTradesSnapshot | None = None,
        btc_1m: pd.DataFrame | None = None,
        btc_5m: pd.DataFrame | None = None,
        scanned_pairs: list[str] | None = None,
        data_updated_at: datetime | None = None,
        now_utc: datetime | None = None,
    ) -> SignalEvaluation:
        """Evaluate CALL vs PUT duel across Trend or Range regime for `expiry_sec`."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        exp_sec = expiry_sec if expiry_sec in EXPIRY_MODES else 60
        exp_code = EXPIRY_MODES[exp_sec]
        exp_min = max(1, (exp_sec + 59) // 60)
        tf_label = "S30" if exp_sec == 30 else ("1m" if exp_sec == 60 else "5m")

        session = self.session_manager.assess_pair(pair, now)
        upcoming = self.news_filter.get_upcoming_for_pair(pair, within_hours=4, now_utc=now)
        btc_leader = (
            check_btc_leader(btc_1m, btc_5m)
            if pair.asset_class == "crypto"
            else BTCLeaderStatus(
                available=False,
                trend="NEUTRAL",
                change_1m_pct=0.0,
                change_5m_pct=0.0,
                delta_bias="NEUTRAL",
                block_alt_call=False,
                block_alt_put=False,
                summary_text="FX Macro Mode",
            )
        )
        pairs_list = scanned_pairs or list(self.settings.ACTIVE_PAIRS)

        def _make_blocked(
            *,
            reason_key: str,
            reason_detail: str,
            regime: str = "CLOSED",
            signal_tier: str = "BLOCKED",
            score: int = 0,
            call_score: int = 0,
            put_score: int = 0,
            winning_direction: str = "CALL",
            entry_price: float | None = None,
            news_locked: bool = False,
            locked_event: EconomicEvent | None = None,
            smc_summary: str = "N/A",
            orderbook_summary: str = "N/A",
            cvd_summary: str = "N/A",
            indicators_summary: str = "N/A",
            candle_summary: str = "N/A",
            risk_guard_summary: str | None = None,
            factors: dict[str, object] | None = None,
        ) -> SignalEvaluation:
            trace = ScanTrace(
                scanned_pairs=pairs_list,
                btc_status=btc_leader.summary_text,
                selected_pair=pair.symbol,
                expiry_seconds=exp_sec,
                expiry_code=exp_code,
                regime=regime,
                direction="NO_TRADE",
                score=score,
                signal_tier=signal_tier,
                entry_price=entry_price,
                smc_summary=smc_summary,
                orderbook_summary=orderbook_summary,
                cvd_summary=cvd_summary,
                indicators_summary=indicators_summary,
                candle_summary=candle_summary,
                risk_guard_summary=risk_guard_summary or reason_detail,
                short_reasons=[reason_detail],
            )
            return SignalEvaluation(
                pair=pair.symbol,
                decision="NO_TRADE",
                score=score,
                call_score=call_score,
                put_score=put_score,
                direction=None,
                winning_direction=winning_direction,
                signal_tier=signal_tier,
                regime=regime,
                timeframe=tf_label,
                expiry_seconds=exp_sec,
                expiry_minutes=exp_min,
                entry_price=entry_price,
                price_decimals=pair.price_decimals,
                session_name=session.primary_session_name,
                liquidity_grade=session.liquidity_grade,
                reason_key=reason_key,
                reason_detail=reason_detail,
                evaluated_at=now,
                news_locked=news_locked,
                locked_event=locked_event,
                upcoming_events=upcoming,
                factors=factors or {},
                scan_trace=trace,
            )

        # Hard Blocker 1: Forex/Commodity weekend closed
        if not session.is_market_open:
            return _make_blocked(
                reason_key="reason_market_closed",
                reason_detail="Market is closed for weekend session",
                regime="CLOSED",
            )

        # Hard Blocker 2: High-impact red economic news within ±10 min
        is_locked, lock_event = self.news_filter.check_pair_lock(pair, now)
        if is_locked and lock_event is not None:
            return _make_blocked(
                reason_key="reason_news_lock",
                reason_detail=f"{lock_event.currency} {lock_event.title}",
                regime="NEWS_LOCK",
                news_locked=True,
                locked_event=lock_event,
                risk_guard_summary=f"NEWS LOCK: {lock_event.currency} {lock_event.title}",
            )

        # Hard Blocker 3: Data availability & freshness (strict closed-candle anti-repainting)
        snap_1m = compute_indicator_snapshot(df_1m, "1m", min_bars=55, closed_only=True) if df_1m is not None else None
        snap_5m = compute_indicator_snapshot(df_5m, "5m", min_bars=55, closed_only=True) if df_5m is not None else None
        snap_15m = compute_indicator_snapshot(df_15m, "15m", min_bars=50, closed_only=True) if df_15m is not None else None

        if snap_1m is None or snap_5m is None or df_1m is None:
            return _make_blocked(
                reason_key="reason_insufficient_data",
                reason_detail="Insufficient live OHLCV bars to evaluate indicators",
                entry_price=snap_1m.live_close if snap_1m else None,
            )

        if data_updated_at is not None:
            fetch_age = (now - data_updated_at.astimezone(timezone.utc)).total_seconds()
            if fetch_age > self.settings.DATA_STALE_SECONDS:
                return _make_blocked(
                    reason_key="reason_stale_data",
                    reason_detail=f"Market feed stale ({int(fetch_age)}s old)",
                    entry_price=snap_1m.live_close,
                )

        last_bar_utc = snap_1m.last_bar_time
        if last_bar_utc.tzinfo is None:
            last_bar_utc = last_bar_utc.tz_localize("UTC")
        else:
            last_bar_utc = last_bar_utc.tz_convert("UTC")
        bar_age_seconds = (now - last_bar_utc.to_pydatetime()).total_seconds()
        if bar_age_seconds > max(self.settings.DATA_STALE_SECONDS * 3, 480):
            return _make_blocked(
                reason_key="reason_stale_data",
                reason_detail=f"Latest candle timestamp is {int(bar_age_seconds)}s behind UTC",
                entry_price=snap_1m.live_close,
            )

        # Anti-repainted closed 1m dataframe for SMC & Order Flow
        closed_1m = df_1m.iloc[:-1] if len(df_1m) >= 56 else df_1m
        smc_1m = analyze_smc_structure(closed_1m, live_close=snap_1m.live_close, atr=snap_1m.atr)
        flow_1m = analyze_orderflow(df_1m, closed_1m, smc_1m)

        regime = "TREND" if snap_1m.adx >= 20.0 else "RANGE"

        # Format telemetry strings cleanly from real data
        ob_summary = (
            f"Bid {orderbook.bid_pct:.0f}% / Ask {orderbook.ask_pct:.0f}%"
            if orderbook is not None
            else ("OrderBook Syncing" if pair.asset_class == "crypto" else "Spot FX")
        )
        if agg_trades is not None:
            flow_summary = (
                f"Buy {agg_trades.buy_pressure_pct:.0f}% / Sell {agg_trades.sell_pressure_pct:.0f}% "
                f"| Vel {agg_trades.price_velocity_bps:+.1f}bps"
            )
        else:
            flow_summary = flow_1m.summary_text

        rsi_div_tag = f" | {snap_1m.rsi_divergence.replace('_', ' ')}" if snap_1m.rsi_divergence else ""
        vwap_rel = "Above VWAP" if snap_1m.live_close >= snap_1m.vwap else "Below VWAP"
        ema_bias_15m = (
            "Bull" if (snap_15m and snap_15m.ema20 > snap_15m.ema50)
            else ("Bear" if (snap_15m and snap_15m.ema20 < snap_15m.ema50) else "Flat")
        )
        ind_summary = f"{regime} (ADX {snap_1m.adx:.1f}) | RSI {snap_1m.rsi:.1f}{rsi_div_tag} | {vwap_rel}"
        squeeze_tag = f" | {snap_1m.squeeze_breakout}" if snap_1m.squeeze_breakout else ""
        candle_summary = f"{snap_1m.price_action.label}{squeeze_tag}"

        # Hard Blocker 4: Extreme flash-crash anomaly ONLY (ATR > 4.0 * ATR_SMA20)
        atr_sma_safe = max(snap_1m.atr_sma20, 1e-12)
        spike_mult = snap_1m.atr / atr_sma_safe
        if snap_1m.atr <= 0 or spike_mult > 4.0:
            return _make_blocked(
                reason_key="reason_volatility_spike",
                reason_detail=f"Extreme flash-crash volatility (ATR {spike_mult:.2f}x > 4.0x SMA20)",
                regime=regime,
                entry_price=snap_1m.live_close,
                smc_summary=smc_1m.summary_text,
                orderbook_summary=ob_summary,
                cvd_summary=flow_summary,
                indicators_summary=ind_summary,
                candle_summary=candle_summary,
                risk_guard_summary=f"BLOCKED: Flash-crash ATR {spike_mult:.2f}x",
            )

        # Dual-Regime CALL vs PUT Continuous Duel Scoring
        is_crypto = pair.asset_class == "crypto"
        call_raw = self._score_side(
            "CALL",
            exp_sec=exp_sec,
            regime=regime,
            pair=pair,
            s1=snap_1m,
            s5=snap_5m,
            s15=snap_15m,
            smc=smc_1m,
            flow=flow_1m,
            ob=orderbook,
            agg=agg_trades,
            btc=btc_leader,
            is_crypto=is_crypto,
        )
        put_raw = self._score_side(
            "PUT",
            exp_sec=exp_sec,
            regime=regime,
            pair=pair,
            s1=snap_1m,
            s5=snap_5m,
            s15=snap_15m,
            smc=smc_1m,
            flow=flow_1m,
            ob=orderbook,
            agg=agg_trades,
            btc=btc_leader,
            is_crypto=is_crypto,
        )

        call_score = int(round(_clamp(call_raw["total"], 0.0, 100.0)))
        put_score = int(round(_clamp(put_raw["total"], 0.0, 100.0)))

        if call_score >= put_score:
            win_dir = "CALL"
            winner = call_score
            loser = put_score
            win_breakdown = call_raw
        else:
            win_dir = "PUT"
            winner = put_score
            loser = call_score
            win_breakdown = put_raw

        raw_edge = winner - loser
        confidence = self._calibrate_confidence(winner, raw_edge)

        if confidence >= 78:
            tier = "STRONG"
        elif confidence >= 66:
            tier = "STABLE"
        elif confidence >= 58:
            tier = "SCALP"
        else:
            tier = "NEUTRAL_MARKET"

        decision = "NO_TRADE" if tier == "NEUTRAL_MARKET" else win_dir
        reason_key = "reason_conflicting_signals" if decision == "NO_TRADE" else "signal_valid"
        reason_detail = (
            f"Indecisive market (CALL {call_score} vs PUT {put_score}, Conf {confidence}%)"
            if decision == "NO_TRADE"
            else f"{win_dir} {tier} {confidence}% ({regime} | {exp_code})"
        )

        risk_guard_summary = (
            f"PASS: {regime} Mode | ADX {snap_1m.adx:.1f} | News Clear"
            if decision != "NO_TRADE"
            else f"IND: CALL {call_score} vs PUT {put_score}"
        )

        short_reasons = self._build_short_reasons(
            win_dir,
            regime,
            pair,
            snap_1m,
            snap_15m,
            smc_1m,
            flow_1m,
            orderbook,
            agg_trades,
            btc_leader,
        )

        factors_dict: dict[str, object] = {
            "breakdown": {k: round(v, 1) for k, v in win_breakdown.items()},
            "regime": regime,
            "expiry_code": exp_code,
            "expiry_seconds": exp_sec,
            "signal_tier": tier,
            "raw_edge": raw_edge,
            "rsi_1m": round(snap_1m.rsi, 2),
            "rsi_5m": round(snap_5m.rsi, 2),
            "stoch_k": round(snap_1m.stoch_k, 1),
            "stoch_d": round(snap_1m.stoch_d, 1),
            "rsi_div": snap_1m.rsi_divergence,
            "adx_1m": round(snap_1m.adx, 2),
            "ema20_1m": round(snap_1m.ema20, 6),
            "ema50_5m": round(snap_5m.ema50, 6),
            "ema_bias_15m": ema_bias_15m.upper(),
            "bb_pct_b": round(snap_1m.bb_percent_b, 3),
            "squeeze": snap_1m.squeeze_breakout or ("ACTIVE" if snap_1m.squeeze_active else "NONE"),
            "atr_ratio": round(snap_1m.atr_ratio, 2),
            "vwap": round(snap_1m.vwap, 6),
            "smc_bias": smc_1m.bias,
            "smc_bos": smc_1m.choch_type or smc_1m.bos_type,
            "smc_sweep": smc_1m.liquidity_sweep,
            "poc_price": round(smc_1m.poc_price, 6),
            "cvd_slope": flow_1m.cvd_slope_norm,
            "obi_bid_pct": orderbook.bid_pct if orderbook else None,
            "agg_buy_pct": agg_trades.buy_pressure_pct if agg_trades else None,
            "agg_vel_bps": agg_trades.price_velocity_bps if agg_trades else None,
            "btc_trend": btc_leader.trend,
        }

        trace = ScanTrace(
            scanned_pairs=pairs_list,
            btc_status=btc_leader.summary_text,
            selected_pair=pair.symbol,
            expiry_seconds=exp_sec,
            expiry_code=exp_code,
            regime=regime,
            direction=decision,
            score=confidence,
            signal_tier=tier,
            entry_price=snap_1m.live_close,
            smc_summary=smc_1m.summary_text,
            orderbook_summary=ob_summary,
            cvd_summary=flow_summary,
            indicators_summary=ind_summary,
            candle_summary=candle_summary,
            risk_guard_summary=risk_guard_summary,
            short_reasons=short_reasons,
        )

        return SignalEvaluation(
            pair=pair.symbol,
            decision=decision,
            score=confidence,
            call_score=call_score,
            put_score=put_score,
            direction=win_dir if decision != "NO_TRADE" else None,
            winning_direction=win_dir,
            signal_tier=tier,
            regime=regime,
            timeframe=tf_label,
            expiry_seconds=exp_sec,
            expiry_minutes=exp_min,
            entry_price=snap_1m.live_close,
            price_decimals=pair.price_decimals,
            session_name=session.primary_session_name,
            liquidity_grade=session.liquidity_grade,
            reason_key=reason_key,
            reason_detail=reason_detail,
            evaluated_at=now,
            upcoming_events=upcoming,
            factors=factors_dict,
            scan_trace=trace,
        )

    @staticmethod
    def _calibrate_confidence(winner_score: int, raw_edge: int) -> int:
        """Map winner duel score + edge cleanly into calibrated 55%..94% Confidence %."""
        raw_conf = 52.0 + 0.35 * max(0.0, float(winner_score) - 35.0) + 0.55 * min(float(raw_edge), 45.0)
        return int(round(_clamp(raw_conf, 55.0, 94.0)))

    def _score_side(
        self,
        direction: str,
        *,
        exp_sec: int,
        regime: str,
        pair: PairSpec,
        s1: IndicatorSnapshot,
        s5: IndicatorSnapshot,
        s15: IndicatorSnapshot | None,
        smc: SMCSnapshot,
        flow: OrderFlowSnapshot,
        ob: OrderBookSnapshot | None,
        agg: AggTradesSnapshot | None,
        btc: BTCLeaderStatus,
        is_crypto: bool,
    ) -> dict[str, float]:
        """Compute continuous proportional [0..1] component scores & apply expiry-adaptive weights."""
        bull = direction == "CALL"
        atr_safe = max(s1.atr, 1e-9)

        # 1. AggTrades Buy/Sell Pressure & Velocity [0..1]
        if agg is not None:
            pressure = agg.buy_pressure_pct if bull else agg.sell_pressure_pct
            vel_bps = agg.price_velocity_bps if bull else -agg.price_velocity_bps
            live_delta = flow.live_delta_ratio if bull else -flow.live_delta_ratio
            s_agg = _ramp(pressure, 40.0, 66.0, 0.70) + _ramp(vel_bps, -1.5, 4.0, 0.18) + _ramp(live_delta, -0.10, 0.40, 0.12)
        elif flow.has_real_delta:
            live_delta = flow.live_delta_ratio if bull else -flow.live_delta_ratio
            cvd_sl = flow.cvd_slope_norm if bull else -flow.cvd_slope_norm
            s_agg = _ramp(live_delta, -0.20, 0.40, 0.55) + _ramp(cvd_sl, -0.15, 0.30, 0.45)
        else:
            cp = flow.closing_pressure if bull else (1.0 - flow.closing_pressure)
            s_agg = _ramp(cp, 0.30, 0.80, 1.0)

        # 2. Live Order Book Imbalance [0..1]
        if ob is not None:
            ob_pct = ob.bid_pct if bull else ob.ask_pct
            s_ob = _ramp(ob_pct, 38.0, 68.0, 1.0)
            if regime == "RANGE" and ob_pct >= 58.0:
                s_ob = min(1.0, s_ob + 0.08)
        else:
            s_ob = 0.50  # neutral fallback if depth briefly missing

        # 3. 1m Regime-Adaptive Micro Momentum / Mean-Reversion [0..1]
        if regime == "TREND":
            if bull:
                bb_part = _ramp(s1.bb_percent_b, 0.30, 0.82, 0.30)
                rsi_part = _ramp(s1.rsi, 42.0, 65.0, 0.35) + (0.07 if s1.rsi >= s1.prev_rsi else 0.0)
                candle_part = (0.18 if s1.price_action.is_bullish_candle else 0.04) + _ramp(s1.stoch_k - s1.stoch_d, -4.0, 8.0, 0.10)
            else:
                bb_part = _inv_ramp(s1.bb_percent_b, 0.18, 0.70, 0.30)
                rsi_part = _inv_ramp(s1.rsi, 35.0, 58.0, 0.35) + (0.07 if s1.rsi <= s1.prev_rsi else 0.0)
                candle_part = (0.18 if s1.price_action.is_bearish_candle else 0.04) + _ramp(s1.stoch_d - s1.stoch_k, -4.0, 8.0, 0.10)
            s_micro_1m = min(1.0, bb_part + rsi_part + candle_part)
        else:
            # RANGE MODE: Favor Mean-Reversion Bounce at BB/RSI/Stochastic extremes + rejection wicks
            if bull:
                bb_part = _inv_ramp(s1.bb_percent_b, 0.05, 0.52, 0.35)
                rsi_part = _inv_ramp(s1.rsi, 28.0, 48.0, 0.28) + (0.10 if s1.rsi > s1.prev_rsi else 0.0)
                stoch_turn = 0.14 if (s1.stoch_k <= 38.0 and s1.stoch_k > s1.prev_stoch_k) else _inv_ramp(s1.stoch_k, 18.0, 48.0, 0.10)
                wick_part = _ramp(s1.price_action.lower_wick_ratio, 0.15, 0.55, 0.13)
            else:
                bb_part = _ramp(s1.bb_percent_b, 0.48, 0.95, 0.35)
                rsi_part = _ramp(s1.rsi, 52.0, 72.0, 0.28) + (0.10 if s1.rsi < s1.prev_rsi else 0.0)
                stoch_turn = 0.14 if (s1.stoch_k >= 62.0 and s1.stoch_k < s1.prev_stoch_k) else _ramp(s1.stoch_k, 52.0, 82.0, 0.10)
                wick_part = _ramp(s1.price_action.upper_wick_ratio, 0.15, 0.55, 0.13)
            s_micro_1m = min(1.0, bb_part + rsi_part + stoch_turn + wick_part)

        # 4. 1m EMA(9/21) & VWAP Alignment [0..1]
        ema_spread_atr = (s1.ema9 - s1.ema21) / atr_safe
        vwap_dist_atr = (s1.live_close - s1.vwap) / atr_safe
        if regime == "TREND":
            if bull:
                s_ema_vwap = _ramp(ema_spread_atr, -0.15, 0.45, 0.55) + _ramp(vwap_dist_atr, -0.30, 1.0, 0.45)
            else:
                s_ema_vwap = _ramp(-ema_spread_atr, -0.15, 0.45, 0.55) + _ramp(-vwap_dist_atr, -0.30, 1.0, 0.45)
        else:
            # In RANGE mode, pullback below VWAP favors mean-reversion bounce back toward VWAP
            if bull:
                s_ema_vwap = _ramp(-vwap_dist_atr, 0.0, 1.5, 0.60) + _ramp(s1.live_close - s1.ema9, -0.5 * atr_safe, 0.4 * atr_safe, 0.40)
            else:
                s_ema_vwap = _ramp(vwap_dist_atr, 0.0, 1.5, 0.60) + _ramp(s1.ema9 - s1.live_close, -0.5 * atr_safe, 0.4 * atr_safe, 0.40)

        # 5. 5m & 15m MTF Trend & Regime Bias [0..1]
        atr5_safe = max(s5.atr, 1e-9)
        ema5_spread = ((s5.ema9 - s5.ema21) / atr5_safe) if bull else ((s5.ema21 - s5.ema9) / atr5_safe)
        s5_dir = _ramp(ema5_spread, -0.20, 0.50, 0.45) + _ramp((s5.rsi - 50.0) if bull else (50.0 - s5.rsi), -8.0, 14.0, 0.20)
        if regime == "RANGE" and s5.adx < 22.0:
            # 5m mean-reversion bonus in range regime
            s5_dir = max(s5_dir, _inv_ramp(s5.bb_percent_b, 0.10, 0.55, 0.65) if bull else _ramp(s5.bb_percent_b, 0.45, 0.90, 0.65))
        if s15 is not None:
            atr15_safe = max(s15.atr, 1e-9)
            ema15_sp = ((s15.ema20 - s15.ema50) / atr15_safe) if bull else ((s15.ema50 - s15.ema20) / atr15_safe)
            s15_dir = _ramp(ema15_sp, -0.25, 0.60, 0.35)
        else:
            s15_dir = 0.175
        s_mtf = min(1.0, s5_dir + s15_dir)

        # 6. SMC Structure, S/R, POC & Sweeps [0..1]
        s_smc = 0.0
        if bull:
            if smc.choch_type == "BULLISH_CHOCH" or smc.bos_type == "BULLISH_BOS":
                s_smc += 0.32
            elif smc.bias == "BULLISH":
                s_smc += 0.22
            if smc.liquidity_sweep == "BULLISH_SWEEP":
                s_smc += 0.32
            elif smc.near_bull_ob or smc.near_bull_fvg:
                s_smc += 0.24
            if smc.poc_relation == "BOUNCE_BULL":
                s_smc += 0.22
            elif smc.poc_relation == "ABOVE_POC" and regime == "TREND":
                s_smc += 0.16
            elif smc.poc_dist_atr < -0.5 and regime == "RANGE":
                s_smc += 0.16  # Discount below POC in range
            support_dist = (s1.live_close - smc.swing_low) / atr_safe
            if 0.0 <= support_dist <= 0.85:
                s_smc += 0.14
            elif (not smc.has_overhead_resistance) or (smc.swing_high - s1.live_close) / atr_safe >= 1.0:
                s_smc += 0.14
        else:
            if smc.choch_type == "BEARISH_CHOCH" or smc.bos_type == "BEARISH_BOS":
                s_smc += 0.32
            elif smc.bias == "BEARISH":
                s_smc += 0.22
            if smc.liquidity_sweep == "BEARISH_SWEEP":
                s_smc += 0.32
            elif smc.near_bear_ob or smc.near_bear_fvg:
                s_smc += 0.24
            if smc.poc_relation == "BOUNCE_BEAR":
                s_smc += 0.22
            elif smc.poc_relation == "BELOW_POC" and regime == "TREND":
                s_smc += 0.16
            elif smc.poc_dist_atr > 0.5 and regime == "RANGE":
                s_smc += 0.16  # Premium above POC in range
            res_dist = (smc.swing_high - s1.live_close) / atr_safe
            if 0.0 <= res_dist <= 0.85:
                s_smc += 0.14
            elif (not smc.has_underlying_support) or (s1.live_close - smc.swing_low) / atr_safe >= 1.0:
                s_smc += 0.14
        s_smc = min(1.0, s_smc)

        # 7. Real Volume Delta / CVD [0..1]
        if flow.has_real_delta:
            cvd_sl = flow.cvd_slope_norm if bull else -flow.cvd_slope_norm
            cl_delta = flow.closed_delta_ratio if bull else -flow.closed_delta_ratio
            s_cvd = _ramp(cvd_sl, -0.15, 0.35, 0.50) + _ramp(cl_delta, -0.15, 0.40, 0.30)
            if (bull and (flow.cvd_divergence == "BULLISH_CVD_DIV" or flow.absorption == "BULLISH_ABSORPTION")) or (
                not bull and (flow.cvd_divergence == "BEARISH_CVD_DIV" or flow.absorption == "BEARISH_ABSORPTION")
            ):
                s_cvd += 0.20
            s_cvd = min(1.0, s_cvd)
        else:
            cp = flow.closing_pressure if bull else (1.0 - flow.closing_pressure)
            s_cvd = _ramp(cp, 0.30, 0.80, 1.0)

        # 8. Candlestick Confirmation, RSI Divergence & Squeeze [0..1]
        s_candle = 0.0
        pa = s1.price_action
        if bull:
            if pa.bullish_engulfing or pa.bullish_pinbar:
                s_candle += 0.45
            elif pa.is_bullish_candle:
                s_candle += _ramp(pa.body_ratio, 0.15, 0.65, 0.35)
            else:
                s_candle += _ramp(pa.lower_wick_ratio, 0.25, 0.65, 0.25)
            if s1.rsi_divergence in {"BULLISH_REGULAR", "BULLISH_HIDDEN"}:
                s_candle += 0.30
            if s1.squeeze_breakout == "BULLISH_SQUEEZE_BO":
                s_candle += 0.25
            elif s1.stoch_k > s1.prev_stoch_k:
                s_candle += 0.15
        else:
            if pa.bearish_engulfing or pa.bearish_pinbar:
                s_candle += 0.45
            elif pa.is_bearish_candle:
                s_candle += _ramp(pa.body_ratio, 0.15, 0.65, 0.35)
            else:
                s_candle += _ramp(pa.upper_wick_ratio, 0.25, 0.65, 0.25)
            if s1.rsi_divergence in {"BEARISH_REGULAR", "BEARISH_HIDDEN"}:
                s_candle += 0.30
            if s1.squeeze_breakout == "BEARISH_SQUEEZE_BO":
                s_candle += 0.25
            elif s1.stoch_k < s1.prev_stoch_k:
                s_candle += 0.15
        s_candle = min(1.0, s_candle)

        # Timeframe-Adaptive Weighting (exact 100-point scale)
        if exp_sec == 30:
            if is_crypto:
                base_score = 100.0 * (
                    0.35 * s_agg + 0.25 * s_ob + 0.25 * s_micro_1m + 0.15 * s_ema_vwap
                )
            else:
                base_score = 100.0 * (
                    0.45 * s_micro_1m + 0.30 * s_ema_vwap + 0.15 * s_candle + 0.10 * s_mtf
                )
        elif exp_sec == 60:
            if is_crypto:
                micro_flow = 0.50 * s_ob + 0.50 * (0.55 * s_agg + 0.45 * s_cvd)
                mtf_vwap = 0.65 * s_mtf + 0.35 * s_ema_vwap
                smc_pa = 0.55 * s_smc + 0.45 * s_candle
                base_score = 100.0 * (
                    0.25 * s_micro_1m + 0.25 * micro_flow + 0.25 * mtf_vwap + 0.25 * smc_pa
                )
            else:
                mtf_vwap = 0.65 * s_mtf + 0.35 * s_ema_vwap
                smc_pa = 0.55 * s_smc + 0.45 * s_candle
                base_score = 100.0 * (
                    0.35 * s_micro_1m + 0.30 * mtf_vwap + 0.35 * smc_pa
                )
        elif exp_sec == 180:
            # M3 (3m): Balanced bridge between 1m order flow/momentum and 5m/15m SMC structure
            if is_crypto:
                flow_mix = 0.35 * s_agg + 0.35 * s_cvd + 0.30 * s_ob
                mom_mix = 0.45 * s_micro_1m + 0.30 * s_ema_vwap + 0.25 * s_candle
                base_score = 100.0 * (
                    0.25 * s_mtf + 0.25 * s_smc + 0.25 * flow_mix + 0.25 * mom_mix
                )
            else:
                mom_mix = 0.45 * s_micro_1m + 0.30 * s_ema_vwap + 0.25 * s_candle
                base_score = 100.0 * (
                    0.35 * s_mtf + 0.30 * s_smc + 0.35 * mom_mix
                )
        else:
            # M5 (5m): Swing precision led by 5m/15m MTF Trend, SMC zones & CVD divergence
            if is_crypto:
                flow_ob = 0.65 * s_cvd + 0.35 * s_ob
                rsi_pa = 0.45 * s_micro_1m + 0.55 * s_candle
                base_score = 100.0 * (
                    0.35 * s_mtf + 0.30 * s_smc + 0.20 * flow_ob + 0.15 * rsi_pa
                )
            else:
                rsi_pa = 0.45 * s_micro_1m + 0.55 * s_candle
                base_score = 100.0 * (
                    0.40 * s_mtf + 0.35 * s_smc + 0.25 * rsi_pa
                )

        # BTC Leader Adjustment (Altcoins only)
        btc_adj = 0.0
        if is_crypto and pair.symbol != "BTC/USDT" and btc.available:
            if bull:
                if btc.change_1m_pct <= -0.30 or btc.change_5m_pct <= -0.45:
                    btc_adj = -10.0
                elif btc.trend == "BULLISH" and btc.change_5m_pct >= 0.05:
                    btc_adj = 6.0
            else:
                if btc.change_1m_pct >= 0.30 or btc.change_5m_pct >= 0.45:
                    btc_adj = -10.0
                elif btc.trend == "BEARISH" and btc.change_5m_pct <= -0.05:
                    btc_adj = 6.0

        total = _clamp(base_score + btc_adj, 0.0, 100.0)
        return {
            "total": total,
            "base": base_score,
            "btc_adj": btc_adj,
            "agg": s_agg * 100.0,
            "ob": s_ob * 100.0,
            "micro_1m": s_micro_1m * 100.0,
            "mtf": s_mtf * 100.0,
            "smc": s_smc * 100.0,
            "cvd": s_cvd * 100.0,
            "candle": s_candle * 100.0,
        }

    def _build_short_reasons(
        self,
        direction: str,
        regime: str,
        pair: PairSpec,
        s1: IndicatorSnapshot,
        s15: IndicatorSnapshot | None,
        smc: SMCSnapshot,
        flow: OrderFlowSnapshot,
        ob: OrderBookSnapshot | None,
        agg: AggTradesSnapshot | None,
        btc: BTCLeaderStatus,
    ) -> list[str]:
        """Generate up to 4 crisp factual checkmark bullets."""
        reasons: list[str] = []
        bull = direction == "CALL"

        if agg is not None:
            pct = agg.buy_pressure_pct if bull else agg.sell_pressure_pct
            side = "Buy" if bull else "Sell"
            ob_txt = f" | OB {(ob.bid_pct if bull else ob.ask_pct):.0f}%" if ob else ""
            reasons.append(f"AggTrades {side} {pct:.0f}%{ob_txt}")
        elif ob is not None:
            reasons.append(f"Order Book {(ob.bid_pct if bull else ob.ask_pct):.0f}% | CVD {flow.cvd_slope_norm:+.2f}")
        else:
            reasons.append(f"Price Pressure {flow.closing_pressure*100:.0f}% ({s1.price_action.label})")

        if regime == "RANGE":
            reasons.append(f"Range Bounce: BB %B {s1.bb_percent_b:.2f}, RSI {s1.rsi:.1f}, Stoch {s1.stoch_k:.0f}")
        else:
            ema15 = "Bull" if (s15 and s15.ema20 > s15.ema50) else ("Bear" if s15 else "Aligned")
            reasons.append(f"Trend ADX {s1.adx:.1f} | 15m EMA {ema15}, RSI {s1.rsi:.1f}")

        if smc.liquidity_sweep:
            reasons.append(f"SMC {smc.liquidity_sweep.replace('_', ' ').title()}")
        elif smc.choch_type or smc.bos_type:
            reasons.append(f"SMC {(smc.choch_type or smc.bos_type or '').replace('_', ' ')} | POC {smc.poc_dist_atr:+.1f} ATR")
        else:
            reasons.append(f"SMC {smc.bias} | POC {smc.poc_dist_atr:+.1f} ATR")

        if pair.asset_class == "crypto" and pair.symbol != "BTC/USDT" and btc.available:
            reasons.append(btc.summary_text)
        else:
            reasons.append(f"{s1.price_action.label} | News Clear")

        return reasons[:4]
