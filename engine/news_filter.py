"""Real-time economic calendar news filter to prevent trading during high-impact volatility."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import httpx

from config import PairSpec, Settings

if TYPE_CHECKING:
    from engine.market_worker import MarketCache

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EconomicEvent:
    """Parsed economic calendar event with UTC timestamp."""

    title: str
    currency: str
    impact: str  # "High" | "Medium" | "Low"
    event_time_utc: datetime
    forecast: str = ""
    previous: str = ""
    is_manual: bool = False
    lock_until_utc: datetime | None = None


class NewsFilter:
    """Periodically fetches real economic calendar data and manages currency news locks."""

    def __init__(self, settings: Settings, cache: MarketCache | None = None) -> None:
        self.settings = settings
        self.cache = cache
        self._events: list[EconomicEvent] = []
        self._manual_locks: list[EconomicEvent] = []
        self._last_sync_utc: datetime | None = None
        self._lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

    async def sync_calendar_once(self) -> int:
        """Fetch and parse live economic calendar JSON events. Returns parsed event count."""
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; QuantSignalBot/1.0)",
            "Accept": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.HTTP_TIMEOUT_SECONDS, follow_redirects=True
            ) as client:
                response = await client.get(self.settings.ECONOMIC_CALENDAR_URL, headers=headers)
                response.raise_for_status()
                raw_items = response.json()
        except Exception as exc:
            logger.warning("Economic calendar fetch failed (retaining cached events): %s", exc)
            return len(self._events)

        if not isinstance(raw_items, list):
            logger.warning("Unexpected economic calendar format: %s", type(raw_items))
            return len(self._events)

        parsed: list[EconomicEvent] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            impact = str(item.get("impact", "")).strip().title()
            if impact not in {"High", "Medium"}:
                continue
            currency = str(item.get("country", "") or item.get("currency", "")).strip().upper()
            title = str(item.get("title", "")).strip()
            date_raw = str(item.get("date", "")).strip()
            if not currency or not title or not date_raw:
                continue
            try:
                dt = datetime.fromisoformat(date_raw.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
            except ValueError:
                continue

            parsed.append(
                EconomicEvent(
                    title=title,
                    currency=currency,
                    impact=impact,
                    event_time_utc=dt,
                    forecast=str(item.get("forecast", "") or ""),
                    previous=str(item.get("previous", "") or ""),
                    is_manual=False,
                )
            )

        async with self._lock:
            self._events = parsed
            self._last_sync_utc = datetime.now(timezone.utc)

        if self.cache is not None:
            await self.cache.update_news_state(self.get_all_active_and_upcoming_events())

        logger.info("Economic calendar synced: %d High/Medium impact events loaded", len(parsed))
        return len(parsed)

    async def add_manual_lock(
        self,
        currency: str,
        duration_minutes: int,
        title: str,
        now_utc: datetime | None = None,
    ) -> EconomicEvent:
        """Add an admin-triggered manual news lock starting immediately for `duration_minutes`."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        ev = EconomicEvent(
            title=title.strip() or f"Manual {currency.upper()} News Lock",
            currency=currency.strip().upper(),
            impact="High",
            event_time_utc=now,
            is_manual=True,
            lock_until_utc=now + timedelta(minutes=max(1, duration_minutes)),
        )
        async with self._lock:
            # Keep manual locks tagged clearly; check window uses ±minutes
            self._manual_locks.append(ev)
        if self.cache is not None:
            await self.cache.update_news_state(self.get_all_active_and_upcoming_events())
        return ev

    async def clear_manual_locks(self) -> int:
        """Remove all admin manual news locks and return cleared count."""
        async with self._lock:
            count = len(self._manual_locks)
            self._manual_locks.clear()
        if self.cache is not None:
            await self.cache.update_news_state(self.get_all_active_and_upcoming_events())
        return count

    def get_all_active_and_upcoming_events(self, horizon_hours: int = 12) -> list[EconomicEvent]:
        """Return High-impact events within [-1h, +horizon_hours] of now."""
        now = datetime.now(timezone.utc)
        start = now - timedelta(hours=1)
        end = now + timedelta(hours=horizon_hours)
        combined = [
            ev
            for ev in (self._events + self._manual_locks)
            if ev.impact == "High" and start <= ev.event_time_utc <= end
        ]
        combined.sort(key=lambda e: e.event_time_utc)
        return combined

    def check_pair_lock(
        self, pair: PairSpec, now_utc: datetime | None = None
    ) -> tuple[bool, EconomicEvent | None]:
        """Return `(True, event)` if `pair` is inside a High-impact news lock window."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        before_delta = timedelta(minutes=self.settings.NEWS_LOCK_BEFORE_MINUTES)
        after_delta = timedelta(minutes=self.settings.NEWS_LOCK_AFTER_MINUTES)

        relevant_currencies = {pair.base_currency.upper(), pair.quote_currency.upper()}
        if pair.asset_class == "commodity":
            relevant_currencies.add("USD")
        if pair.asset_class == "crypto":
            # Crypto reacts mainly to major USD macro releases (FOMC/CPI/NFP/Fed)
            relevant_currencies = {"USD"}

        for ev in self._events + self._manual_locks:
            if ev.impact != "High":
                continue
            if ev.currency not in relevant_currencies and ev.currency != "ALL":
                continue

            if pair.asset_class == "crypto" and not ev.is_manual:
                title_lower = ev.title.lower()
                macro_keywords = ("cpi", "fomc", "fed", "interest rate", "non-farm", "nfp", "powell", "gdp")
                if not any(kw in title_lower for kw in macro_keywords):
                    continue

            if ev.is_manual and ev.lock_until_utc is not None:
                window_start = ev.event_time_utc
                window_end = ev.lock_until_utc
            else:
                window_start = ev.event_time_utc - before_delta
                window_end = ev.event_time_utc + after_delta
            if window_start <= now <= window_end:
                return True, ev

        return False, None

    def get_upcoming_for_pair(
        self, pair: PairSpec, within_hours: int = 4, now_utc: datetime | None = None
    ) -> list[EconomicEvent]:
        """List upcoming High-impact events affecting a pair within `within_hours`."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        end = now + timedelta(hours=within_hours)
        relevant = {pair.base_currency.upper(), pair.quote_currency.upper(), "ALL"}
        if pair.asset_class in {"commodity", "crypto"}:
            relevant.add("USD")

        upcoming = [
            ev
            for ev in (self._events + self._manual_locks)
            if ev.impact == "High" and ev.currency in relevant and now <= ev.event_time_utc <= end
        ]
        upcoming.sort(key=lambda e: e.event_time_utc)
        return upcoming

    def stop(self) -> None:
        """Signal the news polling loop to exit."""
        self._stop_event.set()

    async def run(self) -> None:
        """Background scheduler periodically refreshing economic calendar events."""
        self._stop_event.clear()
        logger.info("NewsFilter background scheduler started")
        await self.sync_calendar_once()

        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=float(self.settings.NEWS_POLL_INTERVAL_SECONDS),
                )
            except asyncio.TimeoutError:
                await self.sync_calendar_once()

        logger.info("NewsFilter background scheduler stopped")
