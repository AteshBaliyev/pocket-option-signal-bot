"""Unified async entrypoint orchestrating Telegram bot, FastAPI postback server, and engine workers."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

import uvicorn
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BotCommand

from api.postback_server import create_postback_app
from bot.handlers import build_root_router
from bot.i18n import Translator
from bot.middlewares import RateLimitMiddleware, UserContextMiddleware
from config import Settings, get_settings
from database.db import create_db_manager
from engine.confluence import ConfluenceEngine
from engine.market_worker import MarketCache, MarketDataFetcher, MarketWorker
from engine.news_filter import NewsFilter
from engine.notifier import RetentionNotifier
from engine.result_tracker import ResultTracker
from engine.session_manager import SessionManager


class EmbeddedUvicornServer(uvicorn.Server):
    """Uvicorn server subclass that yields OS signal handling to the parent asyncio loop."""

    def install_signal_handlers(self) -> None:
        """Disable Uvicorn's built-in signal handler registration so main.py manages shutdown."""
        return None


def configure_logging(level_name: str) -> None:
    """Configure structured root logging."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


async def register_bot_commands(bot: Bot) -> None:
    """Publish clean slash command menu in Telegram."""
    commands = [
        BotCommand(command="start", description="Start / Main Menu"),
        BotCommand(command="signal", description="Get Quantitative Trading Signal"),
        BotCommand(command="profile", description="Account Tier, Trader ID & VIP"),
        BotCommand(command="invite", description="Invite Friends & Boost Limit"),
        BotCommand(command="language", description="Change Language (7 languages)"),
        BotCommand(command="help", description="How the Confluence Engine Works"),
        BotCommand(command="cancel", description="Cancel current input"),
    ]
    await bot.set_my_commands(commands)


async def run_application(settings: Settings) -> None:
    """Boot all services concurrently inside a single asyncio event loop with graceful shutdown."""
    logger = logging.getLogger("main")

    if not settings.BOT_TOKEN or "REPLACE_WITH" in settings.BOT_TOKEN:
        logger.critical("BOT_TOKEN is missing or unconfigured in .env / environment variables.")
        raise SystemExit(1)

    db = create_db_manager(settings)
    await db.init_db()
    logger.info("Database initialized (%s)", "SQLite" if db.is_sqlite else "PostgreSQL/Async")

    translator = Translator(default_lang=settings.DEFAULT_LANGUAGE)
    cache = MarketCache()
    session_manager = SessionManager()
    news_filter = NewsFilter(settings=settings, cache=cache)
    confluence_engine = ConfluenceEngine(
        settings=settings,
        session_manager=session_manager,
        news_filter=news_filter,
    )
    fetcher = MarketDataFetcher(settings=settings)

    bot = Bot(
        token=settings.BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    market_worker = MarketWorker(
        settings=settings,
        cache=cache,
        fetcher=fetcher,
        engine=confluence_engine,
        on_strong_signal=None,
    )
    result_tracker = ResultTracker(
        settings=settings,
        db=db,
        cache=cache,
        fetcher=fetcher,
        translator=translator,
        bot=bot,
    )
    retention_notifier = RetentionNotifier(
        settings=settings,
        db=db,
        cache=cache,
        translator=translator,
        bot=bot,
    )

    dp = Dispatcher(storage=MemoryStorage())
    user_mw = UserContextMiddleware(
        settings=settings,
        db=db,
        cache=cache,
        translator=translator,
    )
    rate_mw = RateLimitMiddleware(settings=settings, cache=cache)

    dp.message.outer_middleware(user_mw)
    dp.callback_query.outer_middleware(user_mw)
    dp.message.outer_middleware(rate_mw)
    dp.callback_query.outer_middleware(rate_mw)
    dp.include_router(build_root_router())

    dp.workflow_data.update(
        {
            "market_worker": market_worker,
            "news_filter": news_filter,
            "bot_username": settings.BOT_USERNAME,
        }
    )

    fastapi_app = create_postback_app(
        settings=settings,
        db=db,
        cache=cache,
        translator=translator,
        bot=bot,
    )
    uvicorn_config = uvicorn.Config(
        app=fastapi_app,
        host=settings.POSTBACK_HOST,
        port=settings.POSTBACK_PORT,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=False,
    )
    uvicorn_server = EmbeddedUvicornServer(config=uvicorn_config)

    shutdown_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_shutdown(sig_name: str) -> None:
        if not shutdown_event.is_set():
            logger.info("Received %s — initiating graceful shutdown...", sig_name)
            shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown, sig.name)
        except NotImplementedError:
            # Windows ProactorEventLoop does not support add_signal_handler
            signal.signal(sig, lambda s, _f: loop.call_soon_threadsafe(_request_shutdown, signal.Signals(s).name))

    try:
        me = await bot.get_me()
        if me.username:
            dp.workflow_data["bot_username"] = me.username
    except Exception as exc:
        logger.warning("Could not fetch bot username via get_me(): %s", exc)

    try:
        await register_bot_commands(bot)
    except Exception as exc:
        logger.warning("Could not set Telegram slash commands at startup: %s", exc)

    tasks: list[asyncio.Task[object]] = [
        asyncio.create_task(news_filter.run(), name="news_filter"),
        asyncio.create_task(market_worker.run(), name="market_worker"),
        asyncio.create_task(result_tracker.run(), name="result_tracker"),
        asyncio.create_task(retention_notifier.run(), name="retention_notifier"),
        asyncio.create_task(uvicorn_server.serve(), name="postback_server"),
        asyncio.create_task(
            dp.start_polling(
                bot,
                allowed_updates=dp.resolve_used_update_types(),
                handle_signals=False,
            ),
            name="telegram_polling",
        ),
    ]
    shutdown_waiter = asyncio.create_task(shutdown_event.wait(), name="shutdown_waiter")

    logger.info(
        "All services running (Postback HTTP on http://%s:%d)",
        settings.POSTBACK_HOST,
        settings.POSTBACK_PORT,
    )

    try:
        done, _pending = await asyncio.wait(
            [*tasks, shutdown_waiter],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for finished in done:
            if finished is not shutdown_waiter:
                exc = finished.exception()
                if exc is not None:
                    logger.error("Service %s exited with error: %s", finished.get_name(), exc, exc_info=exc)
                else:
                    logger.warning("Service %s exited unexpectedly", finished.get_name())
    finally:
        logger.info("Stopping all background services...")
        news_filter.stop()
        market_worker.stop()
        result_tracker.stop()
        retention_notifier.stop()
        uvicorn_server.should_exit = True
        try:
            await dp.stop_polling()
        except Exception:
            logger.debug("Polling stop already finalized")

        if not shutdown_waiter.done():
            shutdown_waiter.cancel()

        _, still_pending = await asyncio.wait(tasks, timeout=10.0)
        for task in still_pending:
            logger.warning("Force cancelling lingering task: %s", task.get_name())
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)

        await fetcher.close()
        await bot.session.close()
        await db.close()
        logger.info("Shutdown complete.")


def main() -> None:
    """Synchronous CLI entrypoint."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    try:
        asyncio.run(run_application(settings))
    except KeyboardInterrupt:
        logging.getLogger("main").info("Interrupted by user")


if __name__ == "__main__":
    main()
