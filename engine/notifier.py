"""Automated background high-probability signal alerts and funnel retention notifier."""

from __future__ import annotations

import asyncio
import logging
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import escape
from typing import TYPE_CHECKING

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from config import TRADING_PAIRS, Settings


def _affiliate_url(base_url: str, telegram_id: int) -> str:
    """Lazy-import helper to avoid circular dependency between bot.keyboards and engine."""
    from bot.keyboards import build_affiliate_url

    return build_affiliate_url(base_url, telegram_id)
from database.crud import (
    get_alert_eligible_users,
    get_global_signal_stats,
    get_market_alert_recipients,
    get_user_signal_quota,
    get_users_for_dep_reminder,
    get_users_for_reg_reminder,
    mark_dep_reminder_sent,
    mark_market_alert_sent,
    mark_reg_reminder_sent,
    mark_user_alert_sent,
    set_user_alerts_enabled,
)
from database.db import DatabaseManager
from database.models import utcnow
from engine.confluence import SignalEvaluation
from engine.market_worker import MarketCache
from engine.session_manager import (
    get_active_utc_sessions,
    is_daily_rollover_window,
    is_fx_weekend_closed,
)

if TYPE_CHECKING:
    from bot.i18n import Translator

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MarketStabilityReport:
    """Quantitative assessment of whether global market conditions are stable and optimal."""

    is_stable: bool
    reason: str
    median_atr_ratio: float = 0.0
    strong_pairs_count: int = 0
    top_pairs: list[SignalEvaluation] = field(default_factory=list)


class RetentionNotifier:
    """Runs high-probability (>=82%) alerts and 6h/12h funnel reminders safely without spam."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        cache: MarketCache,
        translator: Translator,
        bot: Bot | None = None,
        high_prob_threshold: int = 82,
        alert_check_interval_sec: int = 2700,  # 45 minutes
        reminder_check_interval_sec: int = 900,  # 15 minutes
    ) -> None:
        self.settings = settings
        self.db = db
        self.cache = cache
        self.translator = translator
        self.bot = bot
        self.high_prob_threshold = high_prob_threshold
        self.alert_check_interval_sec = alert_check_interval_sec
        self.reminder_check_interval_sec = reminder_check_interval_sec
        self._stop_event = asyncio.Event()

    async def _send_safe(
        self,
        telegram_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> bool:
        """Send Telegram alert and automatically mute user if bot was blocked."""
        if self.bot is None:
            return False
        try:
            await self.bot.send_message(
                chat_id=telegram_id,
                text=text,
                reply_markup=reply_markup,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )
            return True
        except TelegramForbiddenError:
            async with self.db.session() as session:
                await set_user_alerts_enabled(session, telegram_id, False)
            logger.info("User %s blocked bot — disabled auto-alerts gracefully", telegram_id)
            return False
        except TelegramBadRequest as exc:
            logger.debug("BadRequest sending notification to %s: %s", telegram_id, exc)
            return False
        except Exception as exc:
            logger.warning("Unexpected error notifying %s: %s", telegram_id, exc)
            return False

    async def _pick_best_high_prob_signal(self) -> SignalEvaluation | None:
        """Select highest-confidence active open market >= 82% (prefers Forex over Crypto on ties)."""
        m1_evals = await self.cache.get_all_evaluations(expiry_sec=60)
        m3_evals = await self.cache.get_all_evaluations(expiry_sec=180)
        candidates: list[SignalEvaluation] = []
        for ev in m1_evals + m3_evals:
            if (
                ev.is_tradable
                and ev.score >= self.high_prob_threshold
                and ev.reason_key == "signal_valid"
            ):
                candidates.append(ev)
        if not candidates:
            return None

        def _rank_key(ev: SignalEvaluation) -> tuple[int, int, int]:
            spec = TRADING_PAIRS.get(ev.pair)
            is_fx = 1 if (spec and spec.asset_class in {"forex", "commodity"}) else 0
            return (ev.score, is_fx, abs(ev.call_score - ev.put_score))

        candidates.sort(key=_rank_key, reverse=True)
        return candidates[0]

    async def check_high_probability_alerts(self) -> int:
        """Check >=82% market candidates and dispatch VIP/trial/teaser alerts (max 1 per 3h/user)."""
        if self.bot is None:
            return 0
        best_ev = await self._pick_best_high_prob_signal()
        if best_ev is None:
            return 0

        async with self.db.session() as session:
            users = await get_alert_eligible_users(session, cooldown_hours=3)
        if not users:
            return 0

        sent_count = 0
        dir_arrow = "🟢 ▲ BUY (CALL)" if best_ev.direction == "CALL" else "🔴 ▼ SELL (PUT)"
        exp_txt = f"{best_ev.expiry_seconds}s" if best_ev.expiry_seconds < 60 else f"{best_ev.expiry_seconds // 60}m"

        for user in users:
            lang = user.language or self.settings.DEFAULT_LANGUAGE
            ref_url = _affiliate_url(self.settings.get_referral_url(lang), user.telegram_id)

            quota = get_user_signal_quota(
                user,
                trial_total=self.settings.FREE_TRIALS_COUNT,
                tier1_limit=self.settings.FREE_DAILY_SIGNAL_LIMIT,
                tier2_limit=self.settings.VIP_DAILY_SIGNAL_LIMIT,
                tier3_limit=self.settings.REFERRAL_TIER3_DAILY_LIMIT,
                global_unlimited=self.settings.GLOBAL_UNLIMITED_MODE,
            )

            if (
                self.settings.GLOBAL_UNLIMITED_MODE
                or user.is_vip
                or user.is_admin_unlimited
                or user.has_depositing_referral
                or user.tier == "vip"
            ):
                text = self.translator.t(
                    lang,
                    "alert_vip_high_prob",
                    pair=escape(best_ev.pair),
                    direction=dir_arrow,
                    score=best_ev.score,
                    expiry=exp_txt,
                    regime=escape(best_ev.regime),
                )
                markup = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text=self.translator.t(lang, "btn_get_signal_now"),
                                callback_data=f"sig:pair:{best_ev.pair}",
                            )
                        ]
                    ]
                )
            elif not quota.allowed:
                text = self.translator.t(
                    lang,
                    "alert_teaser_deposit",
                    score=best_ev.score,
                    promo_code=escape(self.settings.PROMO_CODE),
                    vip_min=f"{self.settings.MIN_DEPOSIT_USD:.0f}",
                )
                markup = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text=self.translator.t(
                                    lang, "btn_deposit_promo", promo=self.settings.PROMO_CODE
                                ),
                                url=ref_url,
                            )
                        ]
                    ]
                )
            else:
                text = self.translator.t(
                    lang,
                    "alert_trial_high_prob",
                    pair=escape(best_ev.pair),
                    score=best_ev.score,
                    trials_left=quota.remaining,
                    free_trials=quota.daily_limit,
                )
                markup = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text=self.translator.t(lang, "btn_get_signal_now"),
                                callback_data=f"sig:pair:{best_ev.pair}",
                            )
                        ]
                    ]
                )

            if await self._send_safe(user.telegram_id, text, markup):
                async with self.db.session() as session:
                    await mark_user_alert_sent(session, user.telegram_id)
                sent_count += 1
            await asyncio.sleep(0.05)

        return sent_count

    async def check_funnel_reminders(self) -> int:
        """Send one-time 6h registration reminders and 12h deposit conversion reminders."""
        if self.bot is None or self.settings.GLOBAL_UNLIMITED_MODE:
            return 0
        sent_count = 0

        async with self.db.session() as session:
            reg_targets = await get_users_for_reg_reminder(session, older_than_hours=6)
            dep_targets = await get_users_for_dep_reminder(session, older_than_hours=12)
            stats = await get_global_signal_stats(session) if dep_targets else {}

        for user in reg_targets:
            lang = user.language or self.settings.DEFAULT_LANGUAGE
            ref_url = _affiliate_url(self.settings.get_referral_url(lang), user.telegram_id)
            text = self.translator.t(
                lang,
                "reminder_register_6h",
                promo_code=escape(self.settings.PROMO_CODE),
                promo_min=f"{self.settings.PROMO_MIN_DEPOSIT:.0f}",
                free_trials=self.settings.FREE_TRIALS_COUNT,
            )
            markup = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text=self.translator.t(
                                lang, "btn_open_account_promo", promo=self.settings.PROMO_CODE
                            ),
                            url=ref_url,
                        )
                    ],
                    [
                        InlineKeyboardButton(
                            text=self.translator.t(lang, "btn_verify_trader_id"),
                            callback_data="profile:verify_id",
                        )
                    ],
                ]
            )
            await self._send_safe(user.telegram_id, text, markup)
            async with self.db.session() as session:
                await mark_reg_reminder_sent(session, user.telegram_id)
            sent_count += 1
            await asyncio.sleep(0.05)

        wins = int(stats.get("wins", 0) or 0)
        losses = int(stats.get("losses", 0) or 0)
        winrate = float(stats.get("winrate", 0.0) or 0.0)

        for user in dep_targets:
            lang = user.language or self.settings.DEFAULT_LANGUAGE
            ref_url = _affiliate_url(self.settings.get_referral_url(lang), user.telegram_id)
            if (wins + losses) > 0:
                stats_line = self.translator.t(
                    lang, "reminder_stats_real", winrate=winrate, wins=wins, losses=losses
                )
            else:
                stats_line = self.translator.t(lang, "reminder_stats_live_engine")

            text = self.translator.t(
                lang,
                "reminder_deposit_12h",
                stats_line=stats_line,
                promo_code=escape(self.settings.PROMO_CODE),
                vip_min=f"{self.settings.MIN_DEPOSIT_USD:.0f}",
                promo_min=f"{self.settings.PROMO_MIN_DEPOSIT:.0f}",
            )
            markup = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text=self.translator.t(
                                lang, "btn_deposit_promo", promo=self.settings.PROMO_CODE
                            ),
                            url=ref_url,
                        )
                    ]
                ]
            )
            await self._send_safe(user.telegram_id, text, markup)
            async with self.db.session() as session:
                await mark_dep_reminder_sent(session, user.telegram_id)
            sent_count += 1
            await asyncio.sleep(0.05)

        return sent_count

    async def evaluate_market_stability(
        self, now_utc: datetime | None = None
    ) -> MarketStabilityReport:
        """Check liquid session, normal volatility (<1.8x ATR), and >=3 strong (>=78%) setups."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

        # 1a. Reject daily FX rollover spread widening
        if is_daily_rollover_window(now):
            return MarketStabilityReport(is_stable=False, reason="rollover_dead_zone")

        # 1b. Reject ±15m around any High-Impact economic calendar event
        news_events = await self.cache.get_news_events()
        shock_before = timedelta(minutes=15)
        shock_after = timedelta(minutes=15)
        for ev in news_events:
            if ev.impact != "High":
                continue
            if ev.is_manual and ev.lock_until_utc is not None:
                if ev.event_time_utc <= now <= ev.lock_until_utc:
                    return MarketStabilityReport(is_stable=False, reason="high_impact_news_shock")
            elif (ev.event_time_utc - shock_before) <= now <= (ev.event_time_utc + shock_after):
                return MarketStabilityReport(is_stable=False, reason="high_impact_news_shock")

        # 1c. Verify active liquid session (London/NY/Tokyo on weekdays; peak 24/7 crypto hours on weekends)
        weekend = is_fx_weekend_closed(now)
        sessions = get_active_utc_sessions(now)
        has_liquid_session = (
            (0 <= now.hour < 24 and not is_daily_rollover_window(now))
            if weekend
            else any(s in {"London", "New York", "Tokyo"} for s in sessions)
        )
        if not has_liquid_session:
            return MarketStabilityReport(is_stable=False, reason="low_session_liquidity")

        # 2. Check median ATR volatility stability across open cached pairs
        m1_evals = await self.cache.get_all_evaluations(expiry_sec=60)
        m3_evals = await self.cache.get_all_evaluations(expiry_sec=180)
        open_m1 = [
            ev
            for ev in m1_evals
            if ev.reason_key not in {"reason_market_closed", "reason_insufficient_data"}
        ]
        atr_ratios = [
            float(ev.factors["atr_ratio"])
            for ev in open_m1
            if isinstance(ev.factors, dict)
            and isinstance(ev.factors.get("atr_ratio"), (int, float))
        ]
        if len(open_m1) < 5 or not atr_ratios:
            return MarketStabilityReport(is_stable=False, reason="insufficient_market_data")

        median_atr = float(statistics.median(atr_ratios))
        if median_atr < 0.35 or median_atr >= 1.8:
            return MarketStabilityReport(
                is_stable=False,
                reason="chaotic_or_flat_volatility",
                median_atr_ratio=round(median_atr, 2),
            )

        # 3. Require >= 3 distinct active pairs scoring >= 78% with clear directional edge
        best_per_pair: dict[str, SignalEvaluation] = {}
        for ev in m1_evals + m3_evals:
            if not ev.is_tradable or ev.score < 78 or ev.news_locked:
                continue
            if abs(ev.call_score - ev.put_score) < 6:
                continue
            prev = best_per_pair.get(ev.pair)
            if prev is None or (ev.score, abs(ev.call_score - ev.put_score)) > (
                prev.score,
                abs(prev.call_score - prev.put_score),
            ):
                best_per_pair[ev.pair] = ev

        strong_list = list(best_per_pair.values())
        strong_list.sort(
            key=lambda e: (
                e.score,
                1
                if (spec := TRADING_PAIRS.get(e.pair))
                and spec.asset_class in {"forex", "commodity"}
                else 0,
                abs(e.call_score - e.put_score),
            ),
            reverse=True,
        )

        if len(strong_list) < 3:
            return MarketStabilityReport(
                is_stable=False,
                reason="low_confluence",
                median_atr_ratio=round(median_atr, 2),
                strong_pairs_count=len(strong_list),
                top_pairs=strong_list[:3],
            )

        return MarketStabilityReport(
            is_stable=True,
            reason="optimal",
            median_atr_ratio=round(median_atr, 2),
            strong_pairs_count=len(strong_list),
            top_pairs=strong_list[:3],
        )

    async def check_stable_market_notifications(
        self, now_utc: datetime | None = None
    ) -> int:
        """Notify eligible users (5h cooldown, <2/day) when market is stable and optimal."""
        if self.bot is None:
            return 0
        now = now_utc or utcnow()
        report = await self.evaluate_market_stability(now_utc=now)
        if not report.is_stable or not report.top_pairs:
            logger.debug(
                "Market stability check skipped delivery: reason=%s median_atr=%.2f strong=%d",
                report.reason,
                report.median_atr_ratio,
                report.strong_pairs_count,
            )
            return 0

        async with self.db.session() as session:
            recipients = await get_market_alert_recipients(
                session, cooldown_hours=5, max_daily=2, now_utc=now
            )
        if not recipients:
            return 0

        pairs_block = "\n".join(
            f"• <code>{escape(ev.pair)}</code> — <b>{ev.score}%</b>"
            for ev in report.top_pairs[:3]
        )
        sent_count = 0

        for user in recipients:
            lang = user.language or self.settings.DEFAULT_LANGUAGE
            ref_url = _affiliate_url(self.settings.get_referral_url(lang), user.telegram_id)
            quota = get_user_signal_quota(
                user,
                now_utc=now,
                trial_total=self.settings.FREE_TRIALS_COUNT,
                tier1_limit=self.settings.FREE_DAILY_SIGNAL_LIMIT,
                tier2_limit=self.settings.VIP_DAILY_SIGNAL_LIMIT,
                tier3_limit=self.settings.REFERRAL_TIER3_DAILY_LIMIT,
                global_unlimited=self.settings.GLOBAL_UNLIMITED_MODE,
            )

            if quota.allowed:
                cta_line = self.translator.t(lang, "market_stable_cta_open")
                markup = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text=self.translator.t(lang, "btn_get_signal_now"),
                                callback_data="menu:signals",
                            )
                        ]
                    ]
                )
            else:
                cta_line = self.translator.t(
                    lang,
                    "market_stable_cta_upgrade",
                    promo_code=escape(self.settings.PROMO_CODE),
                    vip_min=f"{self.settings.MIN_DEPOSIT_USD:.0f}",
                )
                if quota.requires_registration:
                    markup = InlineKeyboardMarkup(
                        inline_keyboard=[
                            [
                                InlineKeyboardButton(
                                    text=self.translator.t(
                                        lang,
                                        "btn_open_account_promo",
                                        promo=self.settings.PROMO_CODE,
                                    ),
                                    url=ref_url,
                                )
                            ]
                        ]
                    )
                else:
                    rows = [
                        [
                            InlineKeyboardButton(
                                text=self.translator.t(lang, "btn_invite_friends"),
                                callback_data="menu:invite",
                            )
                        ]
                    ]
                    if not (user.is_vip or user.tier == "vip"):
                        rows.append(
                            [
                                InlineKeyboardButton(
                                    text=self.translator.t(
                                        lang,
                                        "btn_deposit_promo",
                                        promo=self.settings.PROMO_CODE,
                                    ),
                                    url=ref_url,
                                )
                            ]
                        )
                    markup = InlineKeyboardMarkup(inline_keyboard=rows)

            text = self.translator.t(
                lang,
                "market_stable_alert",
                pairs_block=pairs_block,
                cta_line=cta_line,
            )
            if await self._send_safe(user.telegram_id, text, markup):
                async with self.db.session() as session:
                    await mark_market_alert_sent(session, user.telegram_id, now_utc=now)
                sent_count += 1
            await asyncio.sleep(0.05)

        if sent_count:
            logger.info(
                "Dispatched Smart Stable Market alerts to %d users (median_atr=%.2f, strong=%d)",
                sent_count,
                report.median_atr_ratio,
                report.strong_pairs_count,
            )
        return sent_count

    async def run_once(self) -> tuple[int, int, int]:
        """Run high-probability alerts, stable-market alerts, and funnel reminders once."""
        alerts = await self.check_high_probability_alerts()
        stable = await self.check_stable_market_notifications()
        reminders = await self.check_funnel_reminders()
        return alerts, stable, reminders

    def stop(self) -> None:
        """Signal the RetentionNotifier loop to stop cleanly."""
        self._stop_event.set()

    async def run(self) -> None:
        """Background scheduler checking stability+reminders every 15m and high-prob every 45m."""
        self._stop_event.clear()
        logger.info(
            "RetentionNotifier started (alerts_every=%ds, stability_and_reminders_every=%ds, threshold=%d%%)",
            self.alert_check_interval_sec,
            self.reminder_check_interval_sec,
            self.high_prob_threshold,
        )

        # Initial warmup pause so MarketWorker populates initial candles first
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=75.0)
            return
        except asyncio.TimeoutError:
            logger.debug("RetentionNotifier initial warmup complete")

        elapsed_since_alert = self.alert_check_interval_sec
        elapsed_since_reminder = self.reminder_check_interval_sec
        tick = 300  # 5-minute heartbeat

        while not self._stop_event.is_set():
            try:
                if elapsed_since_alert >= self.alert_check_interval_sec:
                    await self.check_high_probability_alerts()
                    elapsed_since_alert = 0
                if elapsed_since_reminder >= self.reminder_check_interval_sec:
                    await self.check_stable_market_notifications()
                    await self.check_funnel_reminders()
                    elapsed_since_reminder = 0
            except Exception as exc:
                logger.exception("Error inside RetentionNotifier loop: %s", exc)

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=float(tick))
                break
            except asyncio.TimeoutError:
                elapsed_since_alert += tick
                elapsed_since_reminder += tick

        logger.info("RetentionNotifier stopped")
