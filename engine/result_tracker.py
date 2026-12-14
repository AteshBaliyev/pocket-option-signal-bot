"""Background signal outcome tracker settling expired signals against live market prices."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from html import escape

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError

from bot.i18n import Translator
from config import TRADING_PAIRS, Settings
from database.crud import ensure_utc, get_pending_expired_signals, set_user_alerts_enabled, settle_signal
from database.db import DatabaseManager
from engine.market_worker import MarketCache, MarketDataFetcher

logger = logging.getLogger(__name__)


class ResultTracker:
    """Periodically settles expired PENDING signals and notifies users via Telegram."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        cache: MarketCache,
        fetcher: MarketDataFetcher,
        translator: Translator,
        bot: Bot | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.cache = cache
        self.fetcher = fetcher
        self.translator = translator
        self.bot = bot
        self._stop_event = asyncio.Event()

    async def _resolve_settlement_price(self, pair_symbol: str) -> float | None:
        """Obtain sub-5s live price from MarketCache or direct provider quote for exact S30/M1/M3/M5 settlement."""
        now = datetime.now(timezone.utc)
        cached_price, cached_at = await self.cache.get_latest_price(pair_symbol)
        if cached_price is not None and cached_at is not None:
            if (now - cached_at.astimezone(timezone.utc)).total_seconds() <= 5:
                return cached_price

        spec = TRADING_PAIRS.get(pair_symbol)
        if spec is None:
            return cached_price
        live_price = await self.fetcher.fetch_latest_price(spec)
        return live_price if live_price is not None else cached_price

    @staticmethod
    def evaluate_outcome(direction: str, entry_price: float, close_price: float) -> str:
        """Compute objective binary options settlement outcome: WIN, LOSS, or TIE."""
        if abs(close_price - entry_price) <= 1e-12:
            return "TIE"
        if direction == "CALL":
            return "WIN" if close_price > entry_price else "LOSS"
        return "WIN" if close_price < entry_price else "LOSS"

    async def process_due_signals(self) -> int:
        """Settle all due PENDING signals and return number of settled rows."""
        now = datetime.now(timezone.utc)
        settled_count = 0

        async with self.db.session() as session:
            due_items = await get_pending_expired_signals(session, as_of=now, limit=100)

        for signal, user in due_items:
            close_price = await self._resolve_settlement_price(signal.pair)
            expires_utc = ensure_utc(signal.expires_at)

            if close_price is None:
                # Retry gracefully for up to 3 minutes past expiry before closing as EXPIRED_NO_DATA
                if now - expires_utc < timedelta(minutes=3):
                    continue
                async with self.db.session() as session:
                    await settle_signal(session, signal.id, close_price=None, status="EXPIRED_NO_DATA")
                settled_count += 1
                continue

            outcome = self.evaluate_outcome(signal.direction, signal.entry_price, close_price)
            async with self.db.session() as session:
                updated = await settle_signal(
                    session, signal.id, close_price=close_price, status=outcome
                )
            if updated is None:
                continue

            settled_count += 1
            await self._notify_user(user.telegram_id, user.language, signal, close_price, outcome)

        return settled_count

    async def _notify_user(
        self,
        telegram_id: int,
        lang: str,
        signal: object,
        close_price: float,
        outcome: str,
    ) -> None:
        if self.bot is None:
            return

        pair_spec = TRADING_PAIRS.get(getattr(signal, "pair", ""))
        decimals = pair_spec.price_decimals if pair_spec else 5
        entry_fmt = f"{getattr(signal, 'entry_price'):.{decimals}f}"
        close_fmt = f"{close_price:.{decimals}f}"

        outcome_badge_key = {
            "WIN": "result_win_badge",
            "LOSS": "result_loss_badge",
            "TIE": "result_tie_badge",
        }.get(outcome, "result_tie_badge")

        outcome_badge = self.translator.t(lang, outcome_badge_key)
        exp_sec = getattr(signal, "expiry_seconds", None) or (getattr(signal, "expiry_minutes", 3) * 60)
        if exp_sec < 60:
            expiry_label = self.translator.t(lang, "expiry_sec_label_fmt", seconds=exp_sec)
        else:
            expiry_label = self.translator.t(lang, "expiry_label_fmt", minutes=exp_sec // 60)

        text = self.translator.t(
            lang,
            "signal_result_notification",
            outcome_badge=outcome_badge,
            pair=escape(getattr(signal, "pair")),
            direction=escape(getattr(signal, "direction")),
            expiry=escape(expiry_label),
            entry_price=entry_fmt,
            close_price=close_fmt,
            score=getattr(signal, "confluence_score"),
        )
        try:
            await self.bot.send_message(chat_id=telegram_id, text=text, parse_mode="HTML")
        except TelegramForbiddenError:
            async with self.db.session() as session:
                await set_user_alerts_enabled(session, telegram_id, False)
            logger.info("User %s blocked bot — disabled alerts on settlement notice", telegram_id)
        except TelegramBadRequest as exc:
            logger.debug("Could not deliver signal result to %s: %s", telegram_id, exc)
        except Exception as exc:
            logger.warning("Unexpected error delivering signal result to %s: %s", telegram_id, exc)

    def stop(self) -> None:
        """Signal the ResultTracker loop to exit."""
        self._stop_event.set()

    async def run(self) -> None:
        """Background loop checking expired pending signals every few seconds."""
        self._stop_event.clear()
        logger.info("ResultTracker started (interval=%ds)", self.settings.RESULT_TRACKER_INTERVAL_SECONDS)

        while not self._stop_event.is_set():
            try:
                await self.process_due_signals()
            except Exception as exc:
                logger.exception("Error inside ResultTracker cycle: %s", exc)

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=float(self.settings.RESULT_TRACKER_INTERVAL_SECONDS),
                )
            except asyncio.TimeoutError:
                continue

        logger.info("ResultTracker stopped")
