"""Handlers for Dual-Regime 4-Expiry scanning, real-candle PNG reports, feedback, and stats."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from html import escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, CallbackQuery, InlineKeyboardMarkup, Message

from bot.handlers.start import (
    _tier_badge,
    build_step2_registration_text,
    format_quota_status,
    safe_edit_message,
)
from bot.i18n import Translator
from bot.keyboards import (
    account_activation_keyboard,
    daily_limit_reached_keyboard,
    language_keyboard,
    main_menu_keyboard,
    no_trade_keyboard,
    pairs_selection_keyboard,
    signal_action_keyboard,
)
from config import TRADING_PAIRS, Settings
from database.crud import (
    QuotaCheckResult,
    check_and_consume_quota,
    create_signal,
    get_global_signal_stats,
    get_vip_auto_alert_tg_ids,
    record_signal_feedback,
    update_user_expiry,
    update_user_selected_pair,
)
from database.db import DatabaseManager
from database.models import User
from engine.chart_generator import generate_signal_chart
from engine.confluence import EXPIRY_MODES, ScanTrace, SignalEvaluation
from engine.market_worker import MarketCache, MarketWorker
from engine.orderflow import check_btc_leader
from engine.session_manager import get_active_utc_sessions, is_fx_weekend_closed

logger = logging.getLogger(__name__)
router = Router(name="signals")
TranslateFn = Callable[..., str]

# Strict 5-second per-user anti-spam cooldown & 10-minute rapid-request discipline guard
user_last_signal_ts: dict[int, float] = {}
user_recent_request_ts: dict[int, deque[float]] = defaultdict(deque)
_DISCIPLINE_WINDOW_SEC: float = 600.0
_DISCIPLINE_THRESHOLD_COUNT: int = 6


def check_signal_cooldown(
    tg_id: int,
    *,
    now_mono: float | None = None,
    cooldown_seconds: float = 5.0,
) -> tuple[bool, int, bool]:
    """Enforce strict 5s cooldown per Telegram user without draining quota on spam clicks."""
    now = now_mono if now_mono is not None else time.monotonic()
    last_ts = user_last_signal_ts.get(tg_id, -1e9)
    elapsed = now - last_ts
    if elapsed < cooldown_seconds:
        wait_sec = max(1, math.ceil(cooldown_seconds - elapsed))
        return False, wait_sec, False

    user_last_signal_ts[tg_id] = now
    history = user_recent_request_ts[tg_id]
    cutoff = now - _DISCIPLINE_WINDOW_SEC
    while history and history[0] < cutoff:
        history.popleft()
    history.append(now)
    return True, 0, len(history) >= _DISCIPLINE_THRESHOLD_COUNT

_LANG_TIMEZONES: dict[str, tuple[str, str]] = {
    "az": ("Asia/Baku", "UTC+4"),
    "tr": ("Europe/Istanbul", "UTC+3"),
    "ru": ("Europe/Moscow", "UTC+3"),
    "hi": ("Asia/Kolkata", "IST"),
    "pt": ("America/Sao_Paulo", "UTC-3"),
    "es": ("America/Bogota", "UTC-5"),
    "en": ("UTC", "UTC"),
}


def _localized_clock(lang: str, override_tz: str = "") -> tuple[str, str]:
    """Return `(tz_label, HH:MM:SS)` localized to user's region or DISPLAY_TIMEZONE."""
    now_utc = datetime.now(timezone.utc)
    if override_tz:
        try:
            zi = ZoneInfo(override_tz)
            local_dt = now_utc.astimezone(zi)
            return override_tz, local_dt.strftime("%H:%M:%S")
        except ZoneInfoNotFoundError:
            logger.debug("Invalid DISPLAY_TIMEZONE '%s', falling back to locale TZ", override_tz)

    tz_name, tz_label = _LANG_TIMEZONES.get(lang, ("UTC", "UTC"))
    try:
        local_dt = now_utc.astimezone(ZoneInfo(tz_name))
        return tz_label, local_dt.strftime("%H:%M:%S")
    except ZoneInfoNotFoundError:
        return "UTC", now_utc.strftime("%H:%M:%S")


def _format_expiry_label(t: TranslateFn, expiry_seconds: int) -> str:
    """Format 30s / 1m / 3m / 5m cleanly in the user's locale."""
    code = EXPIRY_MODES.get(expiry_seconds, "M1")
    if expiry_seconds < 60:
        unit = t("expiry_sec_label_fmt", seconds=expiry_seconds)
    else:
        unit = t("expiry_label_fmt", minutes=expiry_seconds // 60)
    return f"{code} ({unit})"


async def _safe_live_edit(
    msg: Message,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Edit live text scan message safely, respecting Telegram rate limits."""
    try:
        await msg.edit_text(
            text=text,
            reply_markup=reply_markup,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
    except TelegramRetryAfter as exc:
        await asyncio.sleep(min(float(exc.retry_after), 2.5))
        try:
            await msg.edit_text(
                text=text,
                reply_markup=reply_markup,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )
        except Exception:
            logger.debug("Skipped live edit after retry delay")
    except TelegramBadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            logger.debug("Live scan edit warning: %s", exc)


def _format_no_trade_reason(t: TranslateFn, ev: SignalEvaluation) -> str:
    """Render localized human-readable explanation for why NO_TRADE was returned."""
    if ev.reason_key == "reason_market_closed":
        return t("reason_market_closed")
    if ev.reason_key == "reason_rollover_spread":
        return t("reason_rollover_spread")
    if ev.reason_key == "reason_insufficient_data":
        return t("reason_insufficient_data")
    if ev.reason_key == "reason_stale_data":
        return t("reason_stale_data")
    return t(ev.reason_key, detail=escape(ev.reason_detail))


def _format_signal_report_caption(
    t: TranslateFn,
    ev: SignalEvaluation,
    user: User,
    settings: Settings,
    lang: str,
    remaining_text: str,
    show_discipline: bool = False,
) -> str:
    """Build clean monospace HTML signal report caption with Tier badge & Dual-Regime context."""
    tz_label, local_time = _localized_clock(lang, settings.DISPLAY_TIMEZONE)
    factors = ev.factors or {}
    trace = ev.scan_trace

    tier_badge_key = {
        "STRONG": "tier_badge_strong",
        "STABLE": "tier_badge_stable",
        "SCALP": "tier_badge_scalp",
    }.get(ev.signal_tier, "tier_badge_stable")
    tier_header_tag = t(tier_badge_key)

    adx_val = factors.get("adx_1m", "--")
    regime_name = t("regime_trend_label") if ev.regime == "TREND" else t("regime_range_label")
    regime_text = f"{regime_name} (ADX <code>{adx_val}</code>)"

    rsi_val = factors.get("rsi_1m", "--")
    stoch_k = factors.get("stoch_k", "--")
    rsi_div = factors.get("rsi_div")
    if rsi_div:
        rsi_state = str(rsi_div).replace("_", " ").title()
    elif isinstance(rsi_val, (int, float)):
        if rsi_val >= 62:
            if ev.regime == "TREND" and ev.direction == "CALL":
                rsi_state = t("rsi_state_bull")
            else:
                rsi_state = t("rsi_state_overbought")
        elif rsi_val <= 38:
            if ev.regime == "TREND" and ev.direction == "PUT":
                rsi_state = t("rsi_state_bear")
            else:
                rsi_state = t("rsi_state_oversold")
        elif rsi_val >= 52:
            rsi_state = t("rsi_state_bull")
        elif rsi_val <= 48:
            rsi_state = t("rsi_state_bear")
        else:
            rsi_state = t("rsi_state_neutral")
    else:
        rsi_state = "Neutral"
    rsi_state_full = f"{rsi_state} • Stoch {stoch_k}"

    if trace and trace.manipulation_summary:
        if factors.get("smc_sweep"):
            manip_text = t("manip_sweep_label")
        elif factors.get("manip_wyckoff") == "SPRING":
            manip_text = t("manip_spring_label")
        elif factors.get("manip_wyckoff") == "UPTHRUST":
            manip_text = t("manip_upthrust_label")
        elif factors.get("manip_zone_reclaim"):
            manip_text = t("manip_reclaim_label")
        elif factors.get("smc_bos"):
            manip_text = t("manip_bos_label")
        else:
            manip_text = escape(trace.manipulation_summary)
    else:
        manip_text = escape(f"15m EMA {factors.get('ema_bias_15m', 'N/A')}")

    rvol_val = factors.get("rvol", 1.0)
    rvol_num = float(rvol_val) if isinstance(rvol_val, (int, float)) else 1.0
    obi_bid = factors.get("obi_bid_pct")
    agg_buy = factors.get("agg_buy_pct")
    taker_buy = factors.get("taker_buy_pct", 50.0)
    taker_num = float(taker_buy) if isinstance(taker_buy, (int, float)) else 50.0

    if isinstance(obi_bid, (int, float)):
        wall_part = (
            t("liq_bid_wall", pct=f"{float(obi_bid):.0f}")
            if float(obi_bid) >= 50.0
            else t("liq_ask_wall", pct=f"{100.0 - float(obi_bid):.0f}")
        )
    elif isinstance(agg_buy, (int, float)):
        wall_part = (
            t("liq_bid_wall", pct=f"{float(agg_buy):.0f}")
            if float(agg_buy) >= 50.0
            else t("liq_ask_wall", pct=f"{100.0 - float(agg_buy):.0f}")
        )
    else:
        wall_part = t("liq_taker_flow", pct=f"{taker_num:.0f}")
    liquidity_text = f"{t('liq_rvol_fmt', rvol=f'{rvol_num:.2f}')} • {wall_part}"

    kz_code = str(factors.get("killzone", "OFF_PEAK"))
    day_prof = str(factors.get("day_profile", "MIDWEEK_PEAK"))
    kz_key = {
        "LONDON_KZ": "kz_london",
        "NY_KZ": "kz_ny",
        "ASIAN_RANGE": "kz_asian",
        "CRYPTO_24_7": "kz_crypto",
        "OFF_PEAK": "kz_offpeak",
    }.get(kz_code, "kz_offpeak")
    day_key = {
        "MONDAY_HUNT": "day_monday_hunt",
        "FRIDAY_PROFIT": "day_friday_profit",
        "WEEKEND_CRYPTO": "day_weekend_crypto",
    }.get(day_prof, "day_active_liq")
    session_text = f"{t(kz_key)} • {t(day_key)}"

    is_call = ev.direction == "CALL"
    direction_emoji = "🟢" if is_call else "🔴"
    direction_label = t("verdict_call_plain") if is_call else t("verdict_put_plain")
    expiry_label = _format_expiry_label(t, ev.expiry_seconds)

    scalp_note = f"\n⚠️ <i>{t('stake_advice_scalp')}</i>" if ev.signal_tier == "SCALP" else ""
    discipline_note = f"\n\n🧘 <i>{t('discipline_break_notice')}</i>" if show_discipline else ""

    has_vip_promo_status = bool(
        settings.GLOBAL_UNLIMITED_MODE
        or user.is_vip
        or user.is_admin_unlimited
        or user.has_depositing_referral
        or user.tier == "vip"
    )
    promo_desc = (
        t(
            "promo_desc_vip",
            promo_min=f"{settings.PROMO_MIN_DEPOSIT:.0f}",
            remaining_text=remaining_text,
        )
        if has_vip_promo_status
        else t(
            "promo_desc_standard",
            promo_min=f"{settings.PROMO_MIN_DEPOSIT:.0f}",
            vip_min=f"{settings.MIN_DEPOSIT_USD:.0f}",
            remaining_text=remaining_text,
        )
    )

    caption = t(
        "signal_report_caption",
        tier_header_tag=tier_header_tag,
        pair=escape(ev.pair),
        expiry_label=escape(expiry_label),
        tz_label=escape(tz_label),
        local_time=escape(local_time),
        regime_text=regime_text,
        manip_text=manip_text,
        liquidity_text=liquidity_text,
        session_text=session_text,
        rsi_value=rsi_val,
        rsi_state=escape(rsi_state_full),
        score=ev.score,
        direction_emoji=direction_emoji,
        direction_label=direction_label,
        scalp_note=scalp_note,
        promo_code=escape(settings.PROMO_CODE),
        promo_description=promo_desc,
    )
    if discipline_note and len(caption) + len(discipline_note) <= 1020:
        caption = f"{caption}{discipline_note}"
    return caption[:1020]


def _format_no_trade_verdict_card(
    t: TranslateFn,
    ev: SignalEvaluation,
    recs: list[SignalEvaluation],
) -> str:
    """Render concise Indecisive/Blocked card with immediate 1-tap jump to #1 active coin."""
    if recs:
        rec_lines = [
            t(
                "recommendation_line",
                rank=idx + 1,
                pair=escape(r.pair),
                score=r.score,
                session=escape(r.winning_direction),
            )
            for idx, r in enumerate(recs[:3])
        ]
        rec_block = "\n".join(rec_lines)
    else:
        rec_block = t("no_recommendations_available")

    return t(
        "no_trade_card",
        pair=escape(ev.pair),
        score=ev.score,
        call_score=ev.call_score,
        put_score=ev.put_score,
        reason_text=_format_no_trade_reason(t, ev),
        recommendations=rec_block,
    )


async def _build_chart_bytes(cache: MarketCache, ev: SignalEvaluation) -> bytes | None:
    """Build real-candle PNG bytes for `ev` from cached 1m OHLCV data."""
    df_1m, _ = await cache.get_candles(ev.pair, "1m")
    if df_1m is None or len(df_1m) < 10:
        return None
    poc_raw = ev.factors.get("poc_price") if ev.factors else None
    poc_price = float(poc_raw) if isinstance(poc_raw, (int, float)) else None
    try:
        return await generate_signal_chart(
            df_1m,
            pair=ev.pair,
            direction=ev.direction or ev.winning_direction or "CALL",
            score=ev.score,
            expiry_minutes=ev.expiry_minutes,
            expiry_seconds=ev.expiry_seconds,
            entry_price=ev.entry_price or float(df_1m["close"].iloc[-1]),
            price_decimals=ev.price_decimals,
            timeframe=ev.timeframe,
            regime=ev.regime,
            poc_price=poc_price,
        )
    except Exception as exc:
        logger.warning("Chart generation failed for %s: %s", ev.pair, exc)
        return None


async def dispatch_vip_auto_alert(
    *,
    bot: Bot,
    db: DatabaseManager,
    cache: MarketCache,
    settings: Settings,
    translator: Translator,
    evaluation: SignalEvaluation,
) -> None:
    """Send strong real-time signal alert (with real-candle chart PNG) to opted-in VIP users."""
    if not evaluation.is_tradable:
        return
    async with db.session() as session:
        recipients = await get_vip_auto_alert_tg_ids(session)
    if not recipients:
        return

    chart_bytes = await _build_chart_bytes(cache, evaluation)

    for tg_id, lang in recipients:
        def _t(key: str, **kwargs: object) -> str:
            return translator.t(lang, key, **kwargs)

        dummy_vip = User(telegram_id=tg_id, tier="vip", is_vip=True, is_registered=True)
        caption = _format_signal_report_caption(
            _t, evaluation, dummy_vip, settings, lang, remaining_text="VIP Auto-Alert"
        )
        full_caption = f"{_t('vip_auto_alert_header')}\n{caption}"[:1020]
        markup = signal_action_keyboard(
            _t,
            pair=evaluation.pair,
            ref_url=settings.get_referral_url(lang),
            telegram_id=tg_id,
            promo_code=settings.PROMO_CODE,
            show_cta=False,
            is_auto_scan=True,
        )
        try:
            if chart_bytes:
                photo = BufferedInputFile(chart_bytes, filename="signal_alert.png")
                await bot.send_photo(
                    chat_id=tg_id,
                    photo=photo,
                    caption=full_caption,
                    reply_markup=markup,
                    parse_mode="HTML",
                )
            else:
                await bot.send_message(
                    chat_id=tg_id,
                    text=full_caption,
                    reply_markup=markup,
                    parse_mode="HTML",
                    disable_web_page_preview=True,
                )
        except (TelegramForbiddenError, TelegramBadRequest):
            continue
        except Exception as exc:
            logger.debug("Auto-alert failed for %s: %s", tg_id, exc)


def _build_quota_gate_response(
    *,
    t: TranslateFn,
    user: User,
    settings: Settings,
    quota: QuotaCheckResult,
    lang: str,
) -> tuple[str, InlineKeyboardMarkup]:
    """Build registration gate (after 3 preview trials) or daily limit upgrade card."""
    ref_url = settings.get_referral_url(lang)
    if quota.requires_registration:
        return (
            build_step2_registration_text(t, settings),
            account_activation_keyboard(
                t,
                ref_url=ref_url,
                telegram_id=user.telegram_id,
                promo_code=settings.PROMO_CODE,
            ),
        )

    gate_text = t(
        "daily_limit_reached_card",
        tier_badge=_tier_badge(t, user),
        used_today=quota.used_today,
        daily_limit=quota.daily_limit,
        vip_min=f"{settings.MIN_DEPOSIT_USD:.0f}",
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        promo_code=escape(settings.PROMO_CODE),
    )
    show_deposit_btn = not (user.is_vip or user.tier == "vip")
    gate_markup = daily_limit_reached_keyboard(
        t,
        ref_url=ref_url,
        telegram_id=user.telegram_id,
        promo_code=settings.PROMO_CODE,
        show_deposit_btn=show_deposit_btn,
    )
    return gate_text, gate_markup


async def _enforce_funnel_access(
    *,
    t: TranslateFn,
    lang: str,
    user: User,
    settings: Settings,
    is_admin: bool,
    message: Message | None = None,
    callback: CallbackQuery | None = None,
) -> bool:
    """Enforce Step 1 language selection while allowing Tier 0 users to test 3 preview signals."""
    if not user.has_selected_lang:
        kb = language_keyboard(t, include_back=False)
        if callback is not None:
            await safe_edit_message(callback, t("choose_language"), kb)
        elif message is not None:
            await message.answer(t("choose_language"), reply_markup=kb, parse_mode="HTML")
        return False
    return True


async def _render_pairs_menu(
    t: TranslateFn,
    user: User,
    cache: MarketCache,
    settings: Settings,
    page: int = 0,
) -> tuple[str, object]:
    """Build Forex-First Market Control Panel (Forex on top, paginated Crypto below)."""
    exp_sec = user.selected_expiry_sec if user.selected_expiry_sec in EXPIRY_MODES else 60
    weekend = is_fx_weekend_closed()
    evals = await cache.get_all_evaluations(expiry_sec=exp_sec)
    eval_map = {ev.pair: ev for ev in evals}
    top_best = await cache.get_top_pairs(
        limit=1,
        expiry_sec=exp_sec,
        tradable_only=False,
        crypto_only=weekend,
    )
    best_pair = top_best[0] if top_best else None

    sessions = get_active_utc_sessions()
    sessions_str = ", ".join(sessions) if sessions else "24/7 Crypto"
    exp_label = _format_expiry_label(t, exp_sec)
    remaining_status = format_quota_status(t, user, settings)

    selected_pair = user.selected_pair or "EUR/USD"
    if weekend and (spec := TRADING_PAIRS.get(selected_pair)) and spec.asset_class in {"forex", "commodity"}:
        selected_pair = best_pair.pair if best_pair else "BTC/USDT"

    text = t(
        "select_pair_header",
        selected_pair=escape(selected_pair),
        active_sessions=escape(sessions_str),
        expiry_label=escape(exp_label),
        remaining_status=escape(remaining_status),
    )
    markup = pairs_selection_keyboard(
        t,
        settings.ACTIVE_PAIRS,
        eval_map,
        selected_expiry_sec=exp_sec,
        best_pair=best_pair,
        is_weekend=weekend,
        page=page,
    )
    return text, markup


async def _resolve_live_evaluation(
    *,
    target_pair: str | None,
    expiry_sec: int,
    cache: MarketCache,
    market_worker: MarketWorker | None,
) -> SignalEvaluation | None:
    """Resolve fresh live evaluation (fetching aggTrades + depth on-demand in <400ms)."""
    if target_pair is not None:
        spec = TRADING_PAIRS.get(target_pair)
        if spec is None:
            return None
        if market_worker is not None:
            refreshed = await market_worker.refresh_candidates_microstructure(
                [target_pair], expiry_sec=expiry_sec
            )
            if refreshed:
                return refreshed[0]
        return await cache.get_evaluation(target_pair, expiry_sec=expiry_sec)

    weekend = is_fx_weekend_closed()
    top_3 = await cache.get_top_pairs(
        limit=3,
        expiry_sec=expiry_sec,
        tradable_only=False,
        crypto_only=weekend,
    )
    if not top_3 and market_worker is not None:
        await market_worker.run_cycle()
        top_3 = await cache.get_top_pairs(
            limit=3,
            expiry_sec=expiry_sec,
            tradable_only=False,
            crypto_only=weekend,
        )

    if top_3 and market_worker is not None:
        refreshed = await market_worker.refresh_candidates_microstructure(
            [ev.pair for ev in top_3], expiry_sec=expiry_sec
        )
        candidates = refreshed or top_3
        if not weekend:
            candidates.sort(
                key=lambda ev: (
                    ev.is_tradable,
                    ev.score,
                    1 if (spec := TRADING_PAIRS.get(ev.pair)) and spec.asset_class in {"forex", "commodity"} else 0,
                    abs(ev.call_score - ev.put_score),
                ),
                reverse=True,
            )
        best = candidates[0]
    elif top_3:
        best = top_3[0]
    else:
        return None

    # Guaranteed actionable output for Auto-Scan (#1 highest-confidence open market)
    if best.decision == "NO_TRADE" and best.signal_tier == "NEUTRAL_MARKET":
        promoted_trace = (
            replace(best.scan_trace, direction=best.winning_direction, signal_tier="SCALP")
            if best.scan_trace
            else None
        )
        return replace(
            best,
            decision=best.winning_direction,
            direction=best.winning_direction,
            signal_tier="SCALP",
            scan_trace=promoted_trace,
        )
    return best


async def _run_live_scan_sequence(
    *,
    source_msg: Message,
    target_pair: str | None,
    t: TranslateFn,
    lang: str,
    db: DatabaseManager,
    cache: MarketCache,
    market_worker: MarketWorker | None,
    user: User,
    settings: Settings,
    is_admin: bool,
    show_discipline: bool = False,
) -> None:
    """Run 4-Stage Real-Time Analysis Animation, then send BUY/SELL chart PNG + monospace report."""
    exp_sec = user.selected_expiry_sec if user.selected_expiry_sec in EXPIRY_MODES else 60
    ref_url = settings.get_referral_url(lang)

    async with db.session() as session:
        pre_quota = await check_and_consume_quota(
            session,
            user.telegram_id,
            unverified_limit=settings.FREE_TRIALS_COUNT,
            free_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
            vip_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
            tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
            global_unlimited=settings.GLOBAL_UNLIMITED_MODE,
            consume=False,
        )

    is_photo_source = bool(getattr(source_msg, "photo", None))

    if not pre_quota.allowed and not is_admin:
        gate_text, gate_markup = _build_quota_gate_response(
            t=t, user=user, settings=settings, quota=pre_quota, lang=lang
        )
        if is_photo_source:
            await source_msg.answer(
                text=gate_text,
                reply_markup=gate_markup,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )
        else:
            await _safe_live_edit(source_msg, gate_text, gate_markup)
        return

    # --- STAGE 1: Market & Coin Scanner ---
    active_pairs = list(settings.ACTIVE_PAIRS)
    preview_list = [target_pair] if target_pair else active_pairs[:5]
    extra_count = max(0, len(active_pairs) - len(preview_list))
    pairs_preview = " • ".join(preview_list) + (f" +{extra_count}" if extra_count > 0 else "")

    btc_1m, btc_5m = await cache.get_btc_data()
    btc_status = check_btc_leader(btc_1m, btc_5m).summary_text

    stage1_text = t(
        "scan_stage_1",
        pairs_preview=escape(pairs_preview),
        total_pairs=1 if target_pair else len(active_pairs),
        btc_status=escape(btc_status),
    )

    if is_photo_source:
        scan_msg = await source_msg.answer(
            text=stage1_text,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
    else:
        scan_msg = source_msg
        await _safe_live_edit(scan_msg, stage1_text)

    eval_task = asyncio.create_task(
        _resolve_live_evaluation(
            target_pair=target_pair,
            expiry_sec=exp_sec,
            cache=cache,
            market_worker=market_worker,
        )
    )
    await asyncio.sleep(0.55)
    evaluation = await eval_task

    if evaluation is None:
        await _safe_live_edit(
            scan_msg,
            t("no_tradable_pairs_now"),
            main_menu_keyboard(t, is_admin=is_admin),
        )
        return

    trace: ScanTrace | None = evaluation.scan_trace
    smc_txt = (
        f"{trace.manipulation_summary} | {trace.smc_summary}"
        if (trace and trace.manipulation_summary)
        else (trace.smc_summary if trace else "Analyzing...")
    )
    ob_txt = trace.liquidity_summary or trace.orderbook_summary if trace else "Analyzing..."
    cvd_txt = trace.cvd_summary if trace else "Analyzing..."
    ind_txt = trace.indicators_summary if trace else "Analyzing..."
    candle_txt = trace.candle_summary if trace else "Analyzing..."
    guard_txt = (
        f"{trace.session_summary} | {trace.risk_guard_summary}"
        if (trace and trace.session_summary)
        else (trace.risk_guard_summary if trace else "Checking...")
    )

    # --- STAGE 2: Candidate Locked + SMC & Microstructure ---
    stage2_text = t(
        "scan_stage_2",
        pair=escape(evaluation.pair),
        score=evaluation.score,
        smc_summary=escape(smc_txt),
        orderbook_summary=escape(ob_txt),
        cvd_summary=escape(cvd_txt),
    )
    await _safe_live_edit(scan_msg, stage2_text)
    await asyncio.sleep(0.55)

    # --- STAGE 3: Indicators, Divergence & Chart Render ---
    stage3_text = t(
        "scan_stage_3",
        pair=escape(evaluation.pair),
        indicators_summary=escape(ind_txt),
        candle_summary=escape(candle_txt),
        risk_guard_summary=escape(guard_txt),
    )
    await _safe_live_edit(scan_msg, stage3_text)

    chart_task = (
        asyncio.create_task(_build_chart_bytes(cache, evaluation))
        if evaluation.is_tradable
        else None
    )
    await asyncio.sleep(0.55)

    # --- STAGE 4: Final Verdict ---
    if not evaluation.is_tradable:
        recs = await cache.get_top_pairs(
            limit=3,
            expiry_sec=exp_sec,
            exclude_pair=evaluation.pair,
            tradable_only=True,
            crypto_only=True,
        )
        if not recs:
            recs = await cache.get_top_pairs(
                limit=3,
                expiry_sec=exp_sec,
                exclude_pair=evaluation.pair,
                tradable_only=False,
                crypto_only=True,
            )
        verdict_text = _format_no_trade_verdict_card(t, evaluation, recs)
        await _safe_live_edit(scan_msg, verdict_text, no_trade_keyboard(t, evaluation.pair, recs))
        return

    chart_bytes = await chart_task if chart_task is not None else None

    async with db.session() as session:
        if not is_admin:
            quota = await check_and_consume_quota(
                session,
                user.telegram_id,
                unverified_limit=settings.FREE_TRIALS_COUNT,
                free_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
                vip_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
                tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
                global_unlimited=settings.GLOBAL_UNLIMITED_MODE,
                consume=True,
            )
            if not quota.allowed:
                gate_text, gate_markup = _build_quota_gate_response(
                    t=t, user=user, settings=settings, quota=quota, lang=lang
                )
                await _safe_live_edit(scan_msg, gate_text, gate_markup)
                return

            if quota.is_unlimited:
                remaining_text = "∞"
            else:
                remaining_text = f"{quota.remaining}/{quota.daily_limit}"
        else:
            remaining_text = "∞ (Admin)"

        signal_row = await create_signal(
            session,
            user_id=user.id,
            pair=evaluation.pair,
            direction=evaluation.direction or "CALL",
            timeframe=evaluation.timeframe,
            expiry_minutes=evaluation.expiry_minutes,
            expiry_seconds=evaluation.expiry_seconds,
            confluence_score=evaluation.score,
            entry_price=evaluation.entry_price or 0.0,
            session_name=evaluation.session_name,
            factors_summary=evaluation.factors,
        )

    # Offer 1-tap switch to #1 strongest AI coin if user picked a SCALP coin (58-65%)
    stronger_alt: tuple[str, int] | None = None
    if target_pair is not None and evaluation.signal_tier == "SCALP":
        top_alts = await cache.get_top_pairs(
            limit=1,
            expiry_sec=exp_sec,
            exclude_pair=evaluation.pair,
            tradable_only=True,
            crypto_only=is_fx_weekend_closed(),
        )
        if top_alts and top_alts[0].score >= evaluation.score + 3:
            stronger_alt = (top_alts[0].pair, top_alts[0].score)

    caption = _format_signal_report_caption(
        t,
        evaluation,
        user,
        settings,
        lang,
        remaining_text=remaining_text,
        show_discipline=show_discipline,
    )
    markup = signal_action_keyboard(
        t,
        pair=evaluation.pair,
        ref_url=ref_url,
        telegram_id=user.telegram_id,
        promo_code=settings.PROMO_CODE,
        signal_id=signal_row.id,
        stronger_alternative=stronger_alt,
        show_cta=True,
        is_auto_scan=(target_pair is None),
    )

    if chart_bytes:
        try:
            await scan_msg.delete()
        except TelegramBadRequest:
            logger.debug("Could not delete temporary scan message")
        filename = f"{evaluation.pair.replace('/', '_')}_{evaluation.direction}.png"
        photo = BufferedInputFile(chart_bytes, filename=filename)
        await scan_msg.answer_photo(
            photo=photo,
            caption=caption,
            reply_markup=markup,
            parse_mode="HTML",
        )
    else:
        await _safe_live_edit(scan_msg, caption, markup)


@router.message(Command("signal"))
async def cmd_signal(
    message: Message,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Open Forex-first Market Control Panel from /signal command."""
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, message=message
    ):
        return
    text, markup = await _render_pairs_menu(t, db_user, cache, settings)
    await message.answer(
        text=text,
        reply_markup=markup,  # type: ignore[arg-type]
        parse_mode="HTML",
    )


@router.callback_query(F.data == "menu:signals")
async def cb_signals_menu(
    callback: CallbackQuery,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Show Forex-first Market Control Panel with Expiry modes, AI Auto-Scan & Crypto pagination."""
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    text, markup = await _render_pairs_menu(t, db_user, cache, settings)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data.startswith("exp:set:"))
async def cb_set_expiry(
    callback: CallbackQuery,
    db: DatabaseManager,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Persist user's chosen expiry mode (30s, 1m, 3m, 5m) and refresh pair scores."""
    raw_sec = (callback.data or "").split("exp:set:", 1)[1].strip()
    sec = int(raw_sec) if raw_sec.isdigit() and int(raw_sec) in EXPIRY_MODES else 60
    async with db.session() as session:
        updated = await update_user_expiry(session, db_user.telegram_id, sec)
    db_user.selected_expiry_sec = updated.selected_expiry_sec if updated else sec

    exp_label = _format_expiry_label(t, db_user.selected_expiry_sec)
    await callback.answer(t("expiry_updated_toast", expiry_label=exp_label))
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    text, markup = await _render_pairs_menu(t, db_user, cache, settings)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data.startswith("signals:page:"))
async def cb_signals_page(
    callback: CallbackQuery,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Switch pages in the 24/7 Crypto section below Forex & Gold."""
    raw_page = (callback.data or "").split("signals:page:", 1)[1].strip()
    page = int(raw_page) if raw_page.isdigit() else 0
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    text, markup = await _render_pairs_menu(t, db_user, cache, settings, page=page)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data.startswith("signals:cat:"))
async def cb_signals_category(
    callback: CallbackQuery,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Backward-compatible handler for legacy category/page buttons."""
    raw = (callback.data or "").split("signals:cat:", 1)[1].strip().lower()
    parts = raw.split(":")
    page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    text, markup = await _render_pairs_menu(t, db_user, cache, settings, page=page)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data == "sig:best")
async def cb_best_signal(
    callback: CallbackQuery,
    db: DatabaseManager,
    cache: MarketCache,
    db_user: User,
    t: TranslateFn,
    lang: str,
    settings: Settings,
    is_admin: bool,
    market_worker: MarketWorker | None = None,
) -> None:
    """Run live 4-stage scan picking the #1 highest-confidence open market."""
    allowed_cd, wait_sec, show_discipline = check_signal_cooldown(db_user.telegram_id)
    if not allowed_cd:
        await callback.answer(t("cooldown_wait_alert", wait_sec=wait_sec), show_alert=True)
        return
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    if callback.message is None:
        return
    await _run_live_scan_sequence(
        source_msg=callback.message,  # type: ignore[arg-type]
        target_pair=None,
        t=t,
        lang=lang,
        db=db,
        cache=cache,
        market_worker=market_worker,
        user=db_user,
        settings=settings,
        is_admin=is_admin,
        show_discipline=show_discipline,
    )


@router.callback_query(F.data.startswith("sig:pair:"))
async def cb_pair_signal(
    callback: CallbackQuery,
    db: DatabaseManager,
    cache: MarketCache,
    db_user: User,
    t: TranslateFn,
    lang: str,
    settings: Settings,
    is_admin: bool,
    market_worker: MarketWorker | None = None,
) -> None:
    """Run live 4-stage scan for a chosen pair (explaining FX weekend closure cleanly if locked)."""
    pair = (callback.data or "").split("sig:pair:", 1)[1].strip().upper()
    spec = TRADING_PAIRS.get(pair)
    if spec is None:
        await callback.answer("Unknown pair", show_alert=True)
        return

    allowed_cd, wait_sec, show_discipline = check_signal_cooldown(db_user.telegram_id)
    if not allowed_cd:
        await callback.answer(t("cooldown_wait_alert", wait_sec=wait_sec), show_alert=True)
        return
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    if callback.message is None:
        return

    if spec.asset_class in {"forex", "commodity"} and is_fx_weekend_closed():
        exp_sec = db_user.selected_expiry_sec if db_user.selected_expiry_sec in EXPIRY_MODES else 60
        top_crypto = await cache.get_top_pairs(
            limit=3, expiry_sec=exp_sec, tradable_only=False, crypto_only=True
        )
        notice_text = t("weekend_fx_closed_notice", pair=escape(pair))
        await safe_edit_message(callback, notice_text, no_trade_keyboard(t, pair, top_crypto))
        return

    async with db.session() as session:
        await update_user_selected_pair(session, db_user.telegram_id, pair)
    db_user.selected_pair = pair

    await _run_live_scan_sequence(
        source_msg=callback.message,  # type: ignore[arg-type]
        target_pair=pair,
        t=t,
        lang=lang,
        db=db,
        cache=cache,
        market_worker=market_worker,
        user=db_user,
        settings=settings,
        is_admin=is_admin,
        show_discipline=show_discipline,
    )


@router.callback_query(F.data == "fb:noop")
async def cb_feedback_noop(callback: CallbackQuery, t: TranslateFn) -> None:
    """Acknowledge already-recorded feedback button tap cleanly."""
    await callback.answer(t("feedback_already_saved"))


@router.callback_query(F.data.startswith("fb:"))
async def cb_signal_feedback(
    callback: CallbackQuery,
    db: DatabaseManager,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
) -> None:
    """Record user's trade outcome feedback ('WIN' or 'LOSS') and update inline markup."""
    parts = (callback.data or "").split(":")
    if len(parts) != 3 or parts[1] not in {"win", "loss"} or not parts[2].isdigit():
        await callback.answer()
        return

    outcome = parts[1].upper()
    signal_id = int(parts[2])

    async with db.session() as session:
        sig = await record_signal_feedback(
            session, signal_id=signal_id, telegram_id=db_user.telegram_id, feedback=outcome
        )

    if sig is None:
        await callback.answer(t("feedback_not_found"), show_alert=True)
        return

    toast_key = "feedback_saved_win" if outcome == "WIN" else "feedback_saved_loss"
    await callback.answer(t(toast_key), show_alert=False)

    if callback.message is not None:
        user_lang = db_user.language or settings.DEFAULT_LANGUAGE
        updated_markup = signal_action_keyboard(
            t,
            pair=sig.pair,
            ref_url=settings.get_referral_url(user_lang),
            telegram_id=db_user.telegram_id,
            promo_code=settings.PROMO_CODE,
            signal_id=sig.id,
            feedback_recorded=outcome,
            show_cta=True,
            is_auto_scan=False,
        )
        try:
            await callback.message.edit_reply_markup(reply_markup=updated_markup)
        except TelegramBadRequest:
            logger.debug("Feedback markup already updated")


@router.callback_query(F.data == "menu:top_pairs")
async def cb_top_pairs(
    callback: CallbackQuery,
    cache: MarketCache,
    db_user: User,
    lang: str,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Display live ranked Dual-Regime leaderboard for user's selected expiry."""
    await callback.answer()
    if not await _enforce_funnel_access(
        t=t, lang=lang, user=db_user, settings=settings, is_admin=is_admin, callback=callback
    ):
        return
    exp_sec = db_user.selected_expiry_sec if db_user.selected_expiry_sec in EXPIRY_MODES else 60
    weekend = is_fx_weekend_closed()
    evals = await cache.get_all_evaluations(expiry_sec=exp_sec)
    eval_map = {ev.pair: ev for ev in evals}
    top_best = await cache.get_top_pairs(
        limit=1, expiry_sec=exp_sec, tradable_only=False, crypto_only=weekend
    )

    rows: list[str] = []
    for ev in evals[:15]:
        if ev.reason_key == "reason_market_closed":
            badge = "⚪"
            status_label = t("status_closed")
        elif ev.news_locked:
            badge = "🔴"
            status_label = t("status_news_locked")
        elif ev.score >= 78:
            badge = "🔥"
            status_label = t("status_signal_ready", direction=ev.winning_direction)
        elif ev.score >= 66:
            badge = "🟢"
            status_label = t("status_signal_ready", direction=ev.winning_direction)
        elif ev.score >= 58:
            badge = "🟡"
            status_label = t("status_signal_ready", direction=ev.winning_direction)
        else:
            badge = "⚪"
            status_label = t("status_watching")
        rows.append(
            t(
                "top_pair_row",
                badge=badge,
                pair=escape(ev.pair),
                score=ev.score,
                status_label=status_label,
                session=escape(ev.regime),
            )
        )

    exp_label = _format_expiry_label(t, exp_sec)
    header = t("top_pairs_header", expiry_label=escape(exp_label))
    body = "\n".join(rows) if rows else t("no_recommendations_available")
    markup = pairs_selection_keyboard(
        t,
        settings.ACTIVE_PAIRS,
        eval_map,
        selected_expiry_sec=exp_sec,
        best_pair=top_best[0] if top_best else None,
        is_weekend=weekend,
        page=0,
    )
    await safe_edit_message(callback, f"{header}\n\n{body}", markup)


@router.callback_query(F.data == "menu:stats")
async def cb_global_stats(
    callback: CallbackQuery,
    db: DatabaseManager,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Show transparent global signal winrate and top-performing pairs."""
    await callback.answer()
    async with db.session() as session:
        stats = await get_global_signal_stats(session)

    top_pairs = stats.get("top_pairs", [])
    if isinstance(top_pairs, list) and top_pairs:
        lines = [
            f"• <b>{escape(str(item['pair']))}</b>: {item['winrate']}% ({item['wins']}W / {item['losses']}L)"
            for item in top_pairs
        ]
        top_block = "\n".join(lines)
    else:
        top_block = t("no_settled_pairs_yet")

    text = t(
        "global_stats_message",
        total=stats["total"],
        wins=stats["wins"],
        losses=stats["losses"],
        ties=stats["ties"],
        pending=stats["pending"],
        winrate=stats["winrate"],
        day_wins=stats["day_wins"],
        day_losses=stats["day_losses"],
        day_winrate=stats["day_winrate"],
        top_pairs_block=top_block,
    )
    await safe_edit_message(callback, text, main_menu_keyboard(t, is_admin=is_admin))
