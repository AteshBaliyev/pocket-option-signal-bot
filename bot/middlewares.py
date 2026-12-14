"""aiogram 3.x middlewares for user loading, i18n injection, and rate limiting."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject

from bot.i18n import Translator
from config import Settings
from database.crud import get_or_create_user
from database.db import DatabaseManager
from engine.market_worker import MarketCache


class UserContextMiddleware(BaseMiddleware):
    """Loads/creates DB user, enforces ban state, and injects i18n & runtime services."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        cache: MarketCache,
        translator: Translator,
    ) -> None:
        self.settings = settings
        self.db = db
        self.cache = cache
        self.translator = translator

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        tg_user = getattr(event, "from_user", None)
        if tg_user is None:
            return await handler(event, data)

        referred_by: int | None = None
        if isinstance(event, Message) and event.text and event.text.startswith("/start "):
            arg = event.text.split(maxsplit=1)[1].strip()
            if arg.startswith("ref_") and arg[4:].isdigit():
                referred_by = int(arg[4:])

        async with self.db.session() as session:
            db_user, is_new = await get_or_create_user(
                session,
                telegram_id=tg_user.id,
                username=tg_user.username,
                first_name=tg_user.first_name,
                default_language=self.settings.DEFAULT_LANGUAGE,
                referred_by_tg_id=referred_by,
                free_trials_count=self.settings.FREE_TRIALS_COUNT,
            )

        lang = db_user.language or self.settings.DEFAULT_LANGUAGE

        def _t(key: str, **kwargs: object) -> str:
            return self.translator.t(lang, key, **kwargs)

        if db_user.is_banned and tg_user.id not in self.settings.ADMIN_IDS:
            banned_text = _t("user_banned")
            if isinstance(event, CallbackQuery):
                await event.answer(banned_text, show_alert=True)
            elif isinstance(event, Message):
                await event.answer(banned_text)
            return None

        data["db_user"] = db_user
        data["is_new_user"] = is_new
        data["lang"] = lang
        data["t"] = _t
        data["translator"] = self.translator
        data["settings"] = self.settings
        data["db"] = self.db
        data["cache"] = self.cache
        data["is_admin"] = tg_user.id in self.settings.ADMIN_IDS

        return await handler(event, data)


class RateLimitMiddleware(BaseMiddleware):
    """Protects bot handlers and market engine against spam floods using MarketCache."""

    def __init__(self, settings: Settings, cache: MarketCache) -> None:
        self.settings = settings
        self.cache = cache

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        tg_user = getattr(event, "from_user", None)
        if tg_user is None or tg_user.id in self.settings.ADMIN_IDS:
            return await handler(event, data)

        allowed, retry_after = await self.cache.check_rate_limit(
            tg_user.id,
            max_requests=self.settings.USER_RATE_LIMIT_MAX_REQUESTS,
            window_seconds=self.settings.USER_RATE_LIMIT_WINDOW_SECONDS,
        )
        if not allowed:
            t_fn = data.get("t")
            msg = (
                t_fn("rate_limited", seconds=retry_after)
                if callable(t_fn)
                else f"Please wait {retry_after}s before your next request."
            )
            if isinstance(event, CallbackQuery):
                await event.answer(msg, show_alert=True)
            elif isinstance(event, Message):
                await event.answer(msg)
            return None

        return await handler(event, data)
