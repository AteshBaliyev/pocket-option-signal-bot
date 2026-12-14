"""Telegram bot routers aggregation."""

from aiogram import Router

from bot.handlers.admin import router as admin_router
from bot.handlers.profile import router as profile_router
from bot.handlers.signals import router as signals_router
from bot.handlers.start import router as start_router


def build_root_router() -> Router:
    """Create root router including all feature routers in priority order."""
    root = Router()
    root.include_router(start_router)
    root.include_router(profile_router)
    root.include_router(signals_router)
    root.include_router(admin_router)
    return root


__all__ = ["build_root_router"]
