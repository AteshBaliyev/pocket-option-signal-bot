"""Mirror-Symmetric Dual-Regime, Manipulation & Liquidity Quantitative Engine (S30/M1/M3/M5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from config import PairSpec, Settings
from engine.indicators import IndicatorSnapshot, compute_indicator_snapshot
from engine.manipulation import ManipulationSnapshot, analyze_manipulation
from engine.news_filter import EconomicEvent, NewsFilter
from engine.orderflow import (
    AggTradesSnapshot,
    BTCLeaderStatus,
    OrderBookSnapshot,
    OrderFlowSnapshot,
    analyze_orderflow,
    check_btc_leader,
)
from engine.session_manager import SessionAssessment, SessionManager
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
    manipulation_summary: str = ""
    liquidity_summary: str = ""
    session_summary: str = ""


@dataclass(slots=True)
class SignalEvaluation:
    """Deterministic Mirror-Symmetric evaluation result for a pair and expiry."""

    pair: str
    decision: str  # "CALL" | "PUT" | "NO_TRADE"
    score: int  # Calibrated Confidence % (55..94 when active, 0..57 if blocked/indecisive)
    call_score: int  # 0..100 raw duel score
    put_score: int  # 0..100 raw duel score
    direction: str | None  # "CALL" | "PUT" | None
    winning_direction: str  # "CALL" | "PUT"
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
    """Symmetric Manipulation, Liquidity/Depth & Day/Session Quantitative Engine."""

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
        """Evaluate mirror-symmetric CALL vs PUT duel for `pair` and `expiry_sec`."""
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
            manipulation_summary: str = "N/A",
            liquidity_summary: str = "N/A",
            session_summary: str | None = None,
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
                manipulation_summary=manipulation_summary,
                liquidity_summary=liquidity_summary,
                session_summary=session_summary or session.session_display_label,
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

        # Hard Blocker 2: High-impact red economic news within ±12 min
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

        # Hard Blocker 3: Strict closed-candle data availability & freshness (anti-repainting)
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

        # Strict completed closed candles for SMC, Manipulation & Order Flow
        closed_1m = df_1m.iloc[:-1] if len(df_1m) >= 56 else df_1m
        smc_1m = analyze_smc_structure(closed_1m, live_close=snap_1m.live_close, atr=snap_1m.atr)
        manip_1m = analyze_manipulation(
            closed_1m, smc_1m, live_close=snap_1m.live_close, atr=snap_1m.atr
        )
        flow_1m = analyze_orderflow(df_1m, closed_1m, smc_1m, agg_trades=agg_trades)

        regime = "TREND" if snap_1m.adx >= 20.0 else "RANGE"

        # Symmetric telemetry strings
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

        rvol_txt = f"RVOL {flow_1m.rvol:.2f}x"
        if orderbook is not None:
            wall_txt = (
                f"Bid {orderbook.bid_pct:.0f}%"
                if orderbook.bid_pct >= orderbook.ask_pct
                else f"Ask {orderbook.ask_pct:.0f}%"
            )
        else:
            wall_txt = f"Flow {flow_1m.taker_buy_ratio_pct:.0f}%/{100.0 - flow_1m.taker_buy_ratio_pct:.0f}%"
        liquidity_summary = f"{rvol_txt} • {wall_txt}"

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
                manipulation_summary=manip_1m.summary_text,
                liquidity_summary=liquidity_summary,
                risk_guard_summary=f"BLOCKED: Flash-crash ATR {spike_mult:.2f}x",
            )

        # 100% Mirror-Symmetric CALL vs PUT Duel Scoring
        is_crypto = pair.asset_class == "crypto"
        call_raw = self._score_side(
            "CALL",
            exp_sec=exp_sec,
            regime=regime,
            pair=pair,
            session=session,
            s1=snap_1m,
            s5=snap_5m,
            s15=snap_15m,
            smc=smc_1m,
            manip=manip_1m,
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
            session=session,
            s1=snap_1m,
            s5=snap_5m,
            s15=snap_15m,
            smc=smc_1m,
            manip=manip_1m,
            flow=flow_1m,
            ob=orderbook,
            agg=agg_trades,
            btc=btc_leader,
            is_crypto=is_crypto,
        )

        call_float = call_raw["total"]
        put_float = put_raw["total"]
        call_score = int(round(_clamp(call_float, 0.0, 100.0)))
        put_score = int(round(_clamp(put_float, 0.0, 100.0)))

        # Symmetric Tie-Breaker when abs(call_float - put_float) < 2.0:
        # resolve via live aggressive taker buy vs sell flow (NEVER default to PUT or CALL blindly)
        if abs(call_float - put_float) < 2.0:
            win_dir = self._resolve_flow_tiebreak(
                agg=agg_trades,
                flow=flow_1m,
                ob=orderbook,
                call_float=call_float,
                put_float=put_float,
            )
        else:
            win_dir = "CALL" if call_float > put_float else "PUT"

        if win_dir == "CALL":
            winner = call_score
            loser = put_score
            win_breakdown = call_raw
        else:
            winner = put_score
            loser = call_score
            win_breakdown = put_raw

        raw_edge = abs(winner - loser)

        # Symmetric Market Liquidity ("RVOL") & Session Killzone Calibration
        rvol_conf_adj = 0.0
        if flow_1m.rvol < 0.65:
            rvol_conf_adj = -6.0  # Thin/empty liquidity prone to noise
        elif flow_1m.rvol < session.min_rvol_required:
            rvol_conf_adj = -4.0  # Below Monday-open / session minimum RVOL
        elif flow_1m.rvol >= 1.25:
            rvol_conf_adj = 3.0  # High institutional participation

        session_conf_adj = (session.score_bonus - 4) * 0.6  # Peak +1.8, Low -1.8 (symmetric)
        confidence = self._calibrate_confidence(winner, raw_edge, rvol_conf_adj + session_conf_adj)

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
            f"PASS: {regime} | RVOL {flow_1m.rvol:.2f}x | News Clear"
            if decision != "NO_TRADE"
            else f"IND: CALL {call_score} vs PUT {put_score}"
        )

        short_reasons = self._build_short_reasons(
            win_dir,
            regime,
            pair,
            session,
            snap_1m,
            snap_15m,
            smc_1m,
            manip_1m,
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
            "smc_sweep": manip_1m.liquidity_sweep or smc_1m.liquidity_sweep,
            "manip_tag": manip_1m.primary_tag,
            "manip_wyckoff": manip_1m.wyckoff_pattern,
            "manip_zone_reclaim": manip_1m.zone_reclaim,
            "manip_bull": manip_1m.bull_score,
            "manip_bear": manip_1m.bear_score,
            "rvol": flow_1m.rvol,
            "liquidity_regime": flow_1m.liquidity_regime,
            "rvol_is_proxy": flow_1m.rvol_is_proxy,
            "taker_buy_pct": flow_1m.taker_buy_ratio_pct,
            "absorption": flow_1m.absorption,
            "poc_price": round(smc_1m.poc_price, 6),
            "cvd_slope": flow_1m.cvd_slope_norm,
            "obi_bid_pct": orderbook.bid_pct if orderbook else None,
            "agg_buy_pct": agg_trades.buy_pressure_pct if agg_trades else None,
            "agg_vel_bps": agg_trades.price_velocity_bps if agg_trades else None,
            "btc_trend": btc_leader.trend,
            "day_profile": session.day_profile,
            "killzone": session.killzone,
            "session_display": session.session_display_label,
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
            manipulation_summary=manip_1m.summary_text,
            liquidity_summary=liquidity_summary,
            session_summary=session.session_display_label,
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
    def _resolve_flow_tiebreak(
        *,
        agg: AggTradesSnapshot | None,
        flow: OrderFlowSnapshot,
        ob: OrderBookSnapshot | None,
        call_float: float,
        put_float: float,
    ) -> str:
        """Break near-ties (< 2.0 pts) using real-time aggressive flow rather than defaulting."""
        if agg is not None and abs(agg.buy_pressure_pct - agg.sell_pressure_pct) >= 1.0:
            return "CALL" if agg.buy_pressure_pct > agg.sell_pressure_pct else "PUT"
        if flow.has_real_delta and abs(flow.live_delta_ratio) >= 0.02:
            return "CALL" if flow.live_delta_ratio > 0 else "PUT"
        if ob is not None and abs(ob.bid_pct - ob.ask_pct) >= 2.0:
            return "CALL" if ob.bid_pct > ob.ask_pct else "PUT"
        if abs(flow.closing_pressure - 0.5) >= 0.03:
            return "CALL" if flow.closing_pressure > 0.5 else "PUT"
        return "CALL" if call_float >= put_float else "PUT"

    @staticmethod
    def _calibrate_confidence(winner_score: int, raw_edge: int, context_adj: float = 0.0) -> int:
        """Map winner duel score, edge, and RVOL/Killzone context into 55%..94% Confidence %."""
        raw_conf = (
            52.0
            + 0.35 * max(0.0, float(winner_score) - 35.0)
            + 0.55 * min(float(raw_edge), 45.0)
            + context_adj
        )
        return int(round(_clamp(raw_conf, 55.0, 94.0)))

    def _score_side(
        self,
        direction: str,
        *,
        exp_sec: int,
        regime: str,
        pair: PairSpec,
        session: SessionAssessment,
        s1: IndicatorSnapshot,
        s5: IndicatorSnapshot,
        s15: IndicatorSnapshot | None,
        smc: SMCSnapshot,
        manip: ManipulationSnapshot,
        flow: OrderFlowSnapshot,
        ob: OrderBookSnapshot | None,
        agg: AggTradesSnapshot | None,
        btc: BTCLeaderStatus,
        is_crypto: bool,
    ) -> dict[str, float]:
        """Compute 100% mirror-symmetric component scores for CALL (`+1`) or PUT (`-1`)."""
        bull = direction == "CALL"
        sign = 1.0 if bull else -1.0
        atr_safe = max(s1.atr, 1e-9)

        # 1. Live AggTrades & Taker Flow [0..1]
        if agg is not None:
            pressure = agg.buy_pressure_pct if bull else agg.sell_pressure_pct
            vel_bps = sign * agg.price_velocity_bps
            live_delta = sign * flow.live_delta_ratio
            s_agg = (
                _ramp(pressure, 40.0, 65.0, 0.65)
                + _ramp(vel_bps, -1.5, 4.0, 0.20)
                + _ramp(live_delta, -0.15, 0.40, 0.15)
            )
        elif flow.has_real_delta:
            taker_pct = flow.taker_buy_ratio_pct if bull else (100.0 - flow.taker_buy_ratio_pct)
            live_delta = sign * flow.live_delta_ratio
            cvd_sl = sign * flow.cvd_slope_norm
            s_agg = (
                _ramp(taker_pct, 42.0, 62.0, 0.45)
                + _ramp(live_delta, -0.20, 0.40, 0.30)
                + _ramp(cvd_sl, -0.15, 0.30, 0.25)
            )
        else:
            cp = flow.closing_pressure if bull else (1.0 - flow.closing_pressure)
            s_agg = _ramp(cp, 0.25, 0.78, 1.0)

        # 2. Distance-Weighted Order Book Depth (OBI) [0..1]
        if ob is not None:
            ob_pct = ob.bid_pct if bull else ob.ask_pct
            s_ob = _ramp(ob_pct, 38.0, 66.0, 0.88)
            if ob_pct >= 60.0:
                s_ob = min(1.0, s_ob + 0.12)
        else:
            s_ob = 0.50

        # 3. Manipulation Detector (Liquidity Sweep / Wyckoff Spring-Upthrust / OB-FVG Reclaim) [0..1]
        s_manip_det = manip.bull_score if bull else manip.bear_score

        # Mirror-symmetric SMC Structure & POC context [0..1]
        struct_pts = 0.0
        target_choch = "BULLISH_CHOCH" if bull else "BEARISH_CHOCH"
        target_bos = "BULLISH_BOS" if bull else "BEARISH_BOS"
        target_bias = "BULLISH" if bull else "BEARISH"
        target_poc_bounce = "BOUNCE_BULL" if bull else "BOUNCE_BEAR"
        target_poc_trend = "ABOVE_POC" if bull else "BELOW_POC"

        if smc.choch_type == target_choch or smc.bos_type == target_bos:
            struct_pts += 0.30
        elif smc.bias == target_bias:
            struct_pts += 0.18

        if smc.poc_relation == target_poc_bounce:
            struct_pts += 0.20
        elif smc.poc_relation == target_poc_trend and regime == "TREND":
            struct_pts += 0.12
        elif (sign * smc.poc_dist_atr) < -0.50 and regime == "RANGE":
            struct_pts += 0.16

        zone_dist = ((s1.live_close - smc.swing_low) / atr_safe) if bull else ((smc.swing_high - s1.live_close) / atr_safe)
        headroom = ((smc.swing_high - s1.live_close) / atr_safe) if bull else ((s1.live_close - smc.swing_low) / atr_safe)
        if 0.0 <= zone_dist <= 0.90:
            struct_pts += 0.16
        elif headroom >= 1.1:
            struct_pts += 0.12

        s_smc = min(1.0, struct_pts + 0.45 * s_manip_det)
        has_reversal_catalyst = (
            s_manip_det >= 0.30
            or (flow.absorption == ("BULLISH_ABSORPTION" if bull else "BEARISH_ABSORPTION"))
            or (ob is not None and (ob.bid_pct if bull else ob.ask_pct) >= 60.0)
        )

        # 4. 1m Regime-Adaptive Micro Momentum / Mean-Reversion (exact sign symmetry) [0..1]
        bb_pos = s1.bb_percent_b if bull else (1.0 - s1.bb_percent_b)
        rsi_dir = s1.rsi if bull else (100.0 - s1.rsi)
        rsi_delta = sign * (s1.rsi - s1.prev_rsi)
        stoch_dir = s1.stoch_k if bull else (100.0 - s1.stoch_k)
        stoch_turn = sign * (s1.stoch_k - s1.prev_stoch_k)
        stoch_cross = sign * (s1.stoch_k - s1.stoch_d)
        same_candle = s1.price_action.is_bullish_candle if bull else s1.price_action.is_bearish_candle
        rej_wick = s1.price_action.lower_wick_ratio if bull else s1.price_action.upper_wick_ratio

        if regime == "TREND":
            bb_part = _ramp(bb_pos, 0.25, 0.80, 0.28)
            rsi_part = _ramp(rsi_dir, 42.0, 65.0, 0.32) + (0.08 if rsi_delta >= 0.0 else 0.0)
            candle_part = (0.18 if same_candle else 0.04) + _ramp(stoch_cross, -4.0, 8.0, 0.10)
            s_trend_micro = min(1.0, bb_part + rsi_part + candle_part)

            # Symmetric exhaustion / counter-trend reversal valve:
            # Never force-chase extended moves against an oversold/overbought sweep/absorption bottom/top
            if bb_pos > 0.92 and rsi_dir > 72.0:
                s_trend_micro *= 0.72
            s_rev_micro = (
                _inv_ramp(bb_pos, 0.02, 0.32, 0.42)
                + _inv_ramp(rsi_dir, 24.0, 42.0, 0.30)
                + _ramp(rej_wick, 0.25, 0.55, 0.20)
                + (0.12 if stoch_turn > 0 else 0.0)
            )
            if has_reversal_catalyst and bb_pos < 0.35:
                s_micro_1m = min(1.0, max(s_trend_micro, s_rev_micro * 0.92))
            else:
                s_micro_1m = s_trend_micro
        else:
            bb_part = _inv_ramp(bb_pos, 0.05, 0.52, 0.35)
            rsi_part = _inv_ramp(rsi_dir, 28.0, 48.0, 0.28) + (0.10 if rsi_delta > 0.0 else 0.0)
            stoch_part = (
                0.14 if (stoch_dir <= 38.0 and stoch_turn > 0.0)
                else _inv_ramp(stoch_dir, 18.0, 48.0, 0.10)
            )
            wick_part = _ramp(rej_wick, 0.15, 0.55, 0.13)
            s_micro_1m = min(1.0, bb_part + rsi_part + stoch_part + wick_part)

        # 5. 1m EMA(9/21) & VWAP Alignment (exact sign symmetry) [0..1]
        ema_spread_atr = sign * (s1.ema9 - s1.ema21) / atr_safe
        vwap_dist_atr = sign * (s1.live_close - s1.vwap) / atr_safe
        close_vs_ema9 = sign * (s1.live_close - s1.ema9)
        if regime == "TREND":
            s_ema_vwap = _ramp(ema_spread_atr, -0.15, 0.45, 0.55) + _ramp(vwap_dist_atr, -0.35, 1.0, 0.45)
            if has_reversal_catalyst and close_vs_ema9 > 0.0:
                s_ema_vwap = max(s_ema_vwap, 0.55)
        else:
            s_ema_vwap = _ramp(-vwap_dist_atr, 0.0, 1.5, 0.60) + _ramp(close_vs_ema9, -0.5 * atr_safe, 0.4 * atr_safe, 0.40)

        # 6. Balanced 5m & 15m Multi-Timeframe Alignment [0..1]
        # No downward EMA50 lock: reversal catalysts + 5m oversold/overbought extremes balance HTF lag
        atr5_safe = max(s5.atr, 1e-9)
        ema5_spread = sign * (s5.ema9 - s5.ema21) / atr5_safe
        rsi5_signed = sign * (s5.rsi - 50.0)
        s5_bb_pos = s5.bb_percent_b if bull else (1.0 - s5.bb_percent_b)

        s5_trend = _ramp(ema5_spread, -0.25, 0.55, 0.44) + _ramp(rsi5_signed, -10.0, 15.0, 0.24)
        s5_rev = _inv_ramp(s5_bb_pos, 0.05, 0.36, 0.60)
        if regime == "RANGE" or s5.adx < 24.0 or has_reversal_catalyst:
            s5_dir = max(s5_trend, s5_rev if s5_bb_pos < 0.38 else 0.0)
        else:
            s5_dir = s5_trend

        if s15 is not None:
            atr15_safe = max(s15.atr, 1e-9)
            ema15_sp = sign * (s15.ema20 - s15.ema50) / atr15_safe
            s15_dir = _ramp(ema15_sp, -0.35, 0.65, 0.28)
            if has_reversal_catalyst:
                s15_dir = max(s15_dir, 0.14)  # Counter-trend reversals are never hard-locked by 15m EMA50
        else:
            s15_dir = 0.14
        s_mtf = min(1.0, s5_dir + s15_dir)

        # 7. Real Volume Delta / CVD / Institutional Absorption [0..1]
        target_div = "BULLISH_CVD_DIV" if bull else "BEARISH_CVD_DIV"
        target_abs = "BULLISH_ABSORPTION" if bull else "BEARISH_ABSORPTION"
        if flow.has_real_delta:
            cvd_sl = sign * flow.cvd_slope_norm
            cl_delta = sign * flow.closed_delta_ratio
            taker_pct = flow.taker_buy_ratio_pct if bull else (100.0 - flow.taker_buy_ratio_pct)
            s_cvd = (
                _ramp(cvd_sl, -0.15, 0.35, 0.42)
                + _ramp(cl_delta, -0.15, 0.40, 0.23)
                + _ramp(taker_pct, 44.0, 60.0, 0.15)
            )
            if flow.cvd_divergence == target_div or flow.absorption == target_abs:
                s_cvd += 0.22
            s_cvd = min(1.0, s_cvd)
        else:
            cp = flow.closing_pressure if bull else (1.0 - flow.closing_pressure)
            s_cvd = _ramp(cp, 0.28, 0.78, 0.85) + (0.15 if flow.absorption == target_abs else 0.0)
            s_cvd = min(1.0, s_cvd)

        # 8. Candlestick Confirmation, RSI Divergence & Volatility Squeeze [0..1]
        pa = s1.price_action
        has_pattern = (pa.bullish_engulfing or pa.bullish_pinbar) if bull else (pa.bearish_engulfing or pa.bearish_pinbar)
        target_divs = {"BULLISH_REGULAR", "BULLISH_HIDDEN"} if bull else {"BEARISH_REGULAR", "BEARISH_HIDDEN"}
        target_sq = "BULLISH_SQUEEZE_BO" if bull else "BEARISH_SQUEEZE_BO"

        s_candle = 0.0
        if has_pattern:
            s_candle += 0.45
        elif same_candle:
            s_candle += _ramp(pa.body_ratio, 0.15, 0.65, 0.35)
        else:
            s_candle += _ramp(rej_wick, 0.25, 0.65, 0.25)
        if s1.rsi_divergence in target_divs:
            s_candle += 0.30
        if s1.squeeze_breakout == target_sq:
            s_candle += 0.25
        elif stoch_turn > 0.0:
            s_candle += 0.15
        s_candle = min(1.0, s_candle)

        # 9. Combine via Normalized Expiry-Adaptive & Day/Session Weights
        # Trend group vs Manipulation group vs Flow group (100% identical weighting formula for CALL & PUT)
        manip_mult = session.manipulation_weight_mult
        trend_mult = session.trend_weight_mult

        if exp_sec == 30:
            if is_crypto:
                w_flow, w_micro, w_manip, w_trend = 0.56, 0.24 * trend_mult, 0.12 * manip_mult, 0.08 * trend_mult
                c_flow = 0.55 * s_agg + 0.45 * s_ob
                raw_sum = w_flow * c_flow + w_micro * s_micro_1m + w_manip * s_manip_det + w_trend * s_ema_vwap
                norm_w = w_flow + w_micro + w_manip + w_trend
            else:
                w_micro, w_ema, w_manip, w_mtf = 0.40 * trend_mult, 0.26 * trend_mult, 0.22 * manip_mult, 0.12 * trend_mult
                raw_sum = w_micro * s_micro_1m + w_ema * s_ema_vwap + w_manip * max(s_manip_det, s_candle * 0.7) + w_mtf * s_mtf
                norm_w = w_micro + w_ema + w_manip + w_mtf
        elif exp_sec == 60:
            if is_crypto:
                w_micro, w_flow, w_mtf, w_manip = 0.24 * trend_mult, 0.30, 0.18 * trend_mult, 0.28 * manip_mult
                micro_flow = 0.42 * s_ob + 0.58 * (0.50 * s_agg + 0.50 * s_cvd)
                mtf_vwap = 0.52 * s_mtf + 0.48 * s_ema_vwap
                manip_pa = 0.58 * s_smc + 0.42 * s_candle
                raw_sum = w_micro * s_micro_1m + w_flow * micro_flow + w_mtf * mtf_vwap + w_manip * manip_pa
                norm_w = w_micro + w_flow + w_mtf + w_manip
            else:
                w_micro, w_flow, w_mtf, w_manip = 0.28 * trend_mult, 0.18, 0.24 * trend_mult, 0.30 * manip_mult
                mtf_vwap = 0.52 * s_mtf + 0.48 * s_ema_vwap
                manip_pa = 0.58 * s_smc + 0.42 * s_candle
                raw_sum = w_micro * s_micro_1m + w_flow * s_agg + w_mtf * mtf_vwap + w_manip * manip_pa
                norm_w = w_micro + w_flow + w_mtf + w_manip
        elif exp_sec == 180:
            if is_crypto:
                w_mtf, w_manip, w_flow, w_mom = 0.22 * trend_mult, 0.28 * manip_mult, 0.28, 0.22 * trend_mult
                flow_mix = 0.34 * s_agg + 0.36 * s_cvd + 0.30 * s_ob
                mom_mix = 0.44 * s_micro_1m + 0.30 * s_ema_vwap + 0.26 * s_candle
                raw_sum = w_mtf * s_mtf + w_manip * s_smc + w_flow * flow_mix + w_mom * mom_mix
                norm_w = w_mtf + w_manip + w_flow + w_mom
            else:
                w_mtf, w_manip, w_mom = 0.28 * trend_mult, 0.34 * manip_mult, 0.38 * trend_mult
                mom_mix = 0.44 * s_micro_1m + 0.30 * s_ema_vwap + 0.26 * s_candle
                raw_sum = w_mtf * s_mtf + w_manip * s_smc + w_mom * mom_mix
                norm_w = w_mtf + w_manip + w_mom
        else:
            # M5 (5m)
            if is_crypto:
                w_mtf, w_manip, w_flow, w_pa = 0.26 * trend_mult, 0.30 * manip_mult, 0.26, 0.18 * trend_mult
                flow_ob = 0.62 * s_cvd + 0.38 * s_ob
                rsi_pa = 0.45 * s_micro_1m + 0.55 * s_candle
                raw_sum = w_mtf * s_mtf + w_manip * s_smc + w_flow * flow_ob + w_pa * rsi_pa
                norm_w = w_mtf + w_manip + w_flow + w_pa
            else:
                w_mtf, w_manip, w_pa = 0.32 * trend_mult, 0.36 * manip_mult, 0.32 * trend_mult
                rsi_pa = 0.45 * s_micro_1m + 0.55 * s_candle
                raw_sum = w_mtf * s_mtf + w_manip * s_smc + w_pa * rsi_pa
                norm_w = w_mtf + w_manip + w_pa

        base_score = 100.0 * (raw_sum / max(norm_w, 1e-9))

        # Mirror-Symmetric BTC Leader Adjustment (Altcoins only)
        btc_adj = 0.0
        if is_crypto and pair.symbol != "BTC/USDT" and btc.available:
            btc_1m_signed = sign * btc.change_1m_pct
            btc_5m_signed = sign * btc.change_5m_pct
            same_btc_trend = btc.trend == ("BULLISH" if bull else "BEARISH")
            if btc_1m_signed <= -0.30 or btc_5m_signed <= -0.45:
                btc_adj = -8.0 if has_reversal_catalyst else -10.0
            elif same_btc_trend and btc_5m_signed >= 0.05:
                btc_adj = 5.0

        # Mirror-Symmetric RVOL Liquidity Penalty/Boost (applies identically to active side)
        rvol_adj = 0.0
        if flow.rvol < 0.65:
            rvol_adj = -5.0
        elif flow.rvol < session.min_rvol_required:
            rvol_adj = -3.0
        elif flow.rvol >= 1.25 and (s_cvd >= 0.55 or s_manip_det >= 0.30):
            rvol_adj = 3.0

        total = _clamp(base_score + btc_adj + rvol_adj, 0.0, 100.0)
        return {
            "total": total,
            "base": base_score,
            "btc_adj": btc_adj,
            "rvol_adj": rvol_adj,
            "agg": s_agg * 100.0,
            "ob": s_ob * 100.0,
            "manip": s_manip_det * 100.0,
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
        session: SessionAssessment,
        s1: IndicatorSnapshot,
        s15: IndicatorSnapshot | None,
        smc: SMCSnapshot,
        manip: ManipulationSnapshot,
        flow: OrderFlowSnapshot,
        ob: OrderBookSnapshot | None,
        agg: AggTradesSnapshot | None,
        btc: BTCLeaderStatus,
    ) -> list[str]:
        """Generate up to 4 crisp factual bullets covering Manipulation, Liquidity, Session & Trend."""
        reasons: list[str] = []
        bull = direction == "CALL"

        if manip.primary_tag in {"SWEEP", "SPRING", "UPTHRUST", "ZONE_RECLAIM"}:
            reasons.append(manip.summary_text)
        elif smc.choch_type or smc.bos_type:
            reasons.append(f"{(smc.choch_type or smc.bos_type or '').replace('_', ' ').title()} | POC {smc.poc_dist_atr:+.1f} ATR")
        else:
            reasons.append(f"SMC {smc.bias.title()} | POC {smc.poc_dist_atr:+.1f} ATR")

        if agg is not None:
            pct = agg.buy_pressure_pct if bull else agg.sell_pressure_pct
            side = "Buy" if bull else "Sell"
            ob_txt = f" | OB {(ob.bid_pct if bull else ob.ask_pct):.0f}%" if ob else ""
            reasons.append(f"RVOL {flow.rvol:.2f}x | {side} {pct:.0f}%{ob_txt}")
        elif ob is not None:
            reasons.append(f"RVOL {flow.rvol:.2f}x | OB {(ob.bid_pct if bull else ob.ask_pct):.0f}%")
        else:
            reasons.append(f"RVOL {flow.rvol:.2f}x | Pressure {flow.closing_pressure*100:.0f}%")

        if regime == "RANGE":
            reasons.append(f"Range: BB %B {s1.bb_percent_b:.2f}, RSI {s1.rsi:.1f}")
        else:
            ema15 = "Bull" if (s15 and s15.ema20 > s15.ema50) else ("Bear" if s15 else "Aligned")
            reasons.append(f"Trend ADX {s1.adx:.1f} | 15m {ema15}, RSI {s1.rsi:.1f}")

        if pair.asset_class == "crypto" and pair.symbol != "BTC/USDT" and btc.available:
            reasons.append(f"{session.session_display_label} | {btc.summary_text}")
        else:
            reasons.append(f"{session.session_display_label} | {s1.price_action.label}")

        return reasons[:4]
