"""Protected administrator handlers for stats, broadcasts, user management, and news locks."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from html import escape

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot.handlers.start import safe_edit_message
from bot.keyboards import admin_panel_keyboard, cancel_fsm_keyboard
from bot.states import AdminStates
from config import Settings
from database.crud import (
    get_admin_dashboard_stats,
    get_all_active_user_tg_ids,
    get_user_by_tg_id,
    get_user_by_trader_id,
    set_admin_unlimited,
    set_user_ban,
    set_user_tier,
)
from database.db import DatabaseManager
from engine.market_worker import MarketCache
from engine.news_filter import NewsFilter

logger = logging.getLogger(__name__)
router = Router(name="admin")
TranslateFn = Callable[..., str]


async def _build_admin_dashboard_text(
    t: TranslateFn, db: DatabaseManager, cache: MarketCache
) -> str:
    async with db.session() as session:
        stats = await get_admin_dashboard_stats(session)
    health = await cache.get_health_summary()
    sig = stats["signals"]
    assert isinstance(sig, dict)
    return t(
        "admin_panel_header",
        total_users=stats["total_users"],
        registered_users=stats["registered_users"],
        vip_users=stats["vip_users"],
        banned_users=stats["banned_users"],
        total_deposits=f"{stats['total_deposits_usd']:.2f}",
        postbacks_count=stats["postbacks_count"],
        total_signals=sig["total"],
        winrate=sig["winrate"],
        cached_pairs=health["cached_pairs"],
        tradable_pairs=health["tradable_pairs"],
        news_locked_pairs=health["news_locked_pairs"],
    )


@router.message(Command("admin"))
async def cmd_admin(
    message: Message,
    state: FSMContext,
    db: DatabaseManager,
    cache: MarketCache,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Open administrator control panel."""
    if not is_admin:
        await message.answer(t("admin_only"))
        return
    await state.clear()
    text = await _build_admin_dashboard_text(t, db, cache)
    await message.answer(text=text, reply_markup=admin_panel_keyboard(t), parse_mode="HTML")


@router.callback_query(F.data.in_({"admin:panel", "admin:stats"}))
async def cb_admin_panel(
    callback: CallbackQuery,
    state: FSMContext,
    db: DatabaseManager,
    cache: MarketCache,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Show or refresh live admin dashboard."""
    if not is_admin:
        await callback.answer(t("admin_only"), show_alert=True)
        return
    await state.clear()
    await callback.answer()
    text = await _build_admin_dashboard_text(t, db, cache)
    await safe_edit_message(callback, text, admin_panel_keyboard(t))


@router.callback_query(F.data == "admin:broadcast")
async def cb_admin_broadcast(
    callback: CallbackQuery, state: FSMContext, t: TranslateFn, is_admin: bool
) -> None:
    """Prompt admin to enter broadcast message."""
    if not is_admin:
        await callback.answer(t("admin_only"), show_alert=True)
        return
    await callback.answer()
    await state.set_state(AdminStates.waiting_for_broadcast_message)
    await safe_edit_message(callback, t("admin_broadcast_prompt"), cancel_fsm_keyboard(t))


@router.message(AdminStates.waiting_for_broadcast_message)
async def handle_admin_broadcast(
    message: Message,
    state: FSMContext,
    bot: Bot,
    db: DatabaseManager,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Broadcast admin message to all non-banned users safely within Telegram rate limits."""
    if not is_admin:
        await state.clear()
        return

    await state.clear()
    async with db.session() as session:
        recipient_ids = await get_all_active_user_tg_ids(session)

    sent = 0
    failed = 0
    for uid in recipient_ids:
        try:
            await bot.copy_message(
                chat_id=uid,
                from_chat_id=message.chat.id,
                message_id=message.message_id,
            )
            sent += 1
        except TelegramRetryAfter as exc:
            await asyncio.sleep(float(exc.retry_after) + 0.5)
            try:
                await bot.copy_message(
                    chat_id=uid,
                    from_chat_id=message.chat.id,
                    message_id=message.message_id,
                )
                sent += 1
            except Exception:
                failed += 1
        except (TelegramForbiddenError, TelegramBadRequest):
            failed += 1
        except Exception as exc:
            logger.debug("Broadcast failure to %s: %s", uid, exc)
            failed += 1

        await asyncio.sleep(0.04)  # ~25 msgs/sec safe ceiling

    await message.answer(
        text=t("admin_broadcast_result", total=len(recipient_ids), sent=sent, failed=failed),
        reply_markup=admin_panel_keyboard(t),
        parse_mode="HTML",
    )


@router.callback_query(F.data == "admin:lookup")
async def cb_admin_lookup(
    callback: CallbackQuery, state: FSMContext, t: TranslateFn, is_admin: bool
) -> None:
    """Prompt admin for Telegram ID or Trader ID."""
    if not is_admin:
        await callback.answer(t("admin_only"), show_alert=True)
        return
    await callback.answer()
    await state.set_state(AdminStates.waiting_for_user_lookup)
    await safe_edit_message(callback, t("admin_lookup_prompt"), cancel_fsm_keyboard(t))


@router.message(AdminStates.waiting_for_user_lookup)
async def handle_admin_lookup(
    message: Message,
    state: FSMContext,
    db: DatabaseManager,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Look up user by Telegram ID or Pocket Option Trader ID."""
    if not is_admin:
        await state.clear()
        return
    query = (message.text or "").strip()
    await state.clear()

    async with db.session() as session:
        user = await get_user_by_tg_id(session, int(query)) if query.isdigit() else None
        if user is None:
            user = await get_user_by_trader_id(session, query)

    if user is None:
        await message.answer(
            text=t("admin_user_not_found"),
            reply_markup=admin_panel_keyboard(t),
            parse_mode="HTML",
        )
        return

    text = t(
        "admin_lookup_result",
        telegram_id=user.telegram_id,
        username=escape(user.username or "N/A"),
        tier=escape(user.tier),
        trader_id=escape(user.pocket_option_id or "N/A"),
        deposit=f"{user.total_deposit_usd:.2f}",
        used_today=user.daily_signals_used,
        total_signals=user.total_signals_received,
        wins=user.wins_count,
        losses=user.losses_count,
        banned=str(user.is_banned),
        lang=escape(user.language),
    )
    await message.answer(text=text, reply_markup=admin_panel_keyboard(t), parse_mode="HTML")


@router.callback_query(F.data == "admin:vip")
async def cb_admin_vip(
    callback: CallbackQuery, state: FSMContext, t: TranslateFn, is_admin: bool
) -> None:
    """Prompt admin to manually assign tier or ban state."""
    if not is_admin:
        await callback.answer(t("admin_only"), show_alert=True)
        return
    await callback.answer()
    await state.set_state(AdminStates.waiting_for_manual_vip_grant)
    await safe_edit_message(callback, t("admin_vip_prompt"), cancel_fsm_keyboard(t))


@router.message(Command("grant_vip"))
async def cmd_grant_vip(
    message: Message,
    db: DatabaseManager,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Grant (`is_admin_unlimited=True`) or revoke (`/grant_vip <tg_id> off`) Lifetime Unlimited."""
    if not is_admin:
        await message.answer(t("admin_only"))
        return

    parts = (message.text or "").strip().split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer(
            "Usage: <code>/grant_vip &lt;telegram_id&gt;</code> or <code>/grant_vip &lt;telegram_id&gt; off</code>",
            parse_mode="HTML",
        )
        return

    tg_id = int(parts[1])
    unlimited = not (len(parts) >= 3 and parts[2].lower() in {"off", "revoke", "false", "0"})
    async with db.session() as session:
        user = await set_admin_unlimited(session, tg_id, unlimited=unlimited)

    if user is None:
        await message.answer(t("admin_user_not_found"), parse_mode="HTML")
        return

    tier_label = "unlimited (∞)" if user.is_admin_unlimited else user.tier
    await message.answer(
        text=t(
            "admin_vip_updated",
            telegram_id=user.telegram_id,
            tier=escape(tier_label),
            banned=str(user.is_banned),
        ),
        reply_markup=admin_panel_keyboard(t),
        parse_mode="HTML",
    )


@router.message(AdminStates.waiting_for_manual_vip_grant)
async def handle_admin_vip_grant(
    message: Message,
    state: FSMContext,
    db: DatabaseManager,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Process `<telegram_id> <unlimited|vip|registered|unverified|ban|unban>`."""
    if not is_admin:
        await state.clear()
        return
    parts = (message.text or "").strip().split()
    if len(parts) != 2 or not parts[0].isdigit():
        await message.answer(t("admin_vip_invalid"), reply_markup=cancel_fsm_keyboard(t), parse_mode="HTML")
        return

    tg_id = int(parts[0])
    action = parts[1].lower()
    if action not in {"unlimited", "vip", "registered", "unverified", "ban", "unban"}:
        await message.answer(t("admin_vip_invalid"), reply_markup=cancel_fsm_keyboard(t), parse_mode="HTML")
        return

    await state.clear()
    async with db.session() as session:
        if action in {"ban", "unban"}:
            user = await set_user_ban(session, tg_id, action == "ban")
        else:
            user = await set_user_tier(session, tg_id, action)

    if user is None:
        await message.answer(
            text=t("admin_user_not_found"),
            reply_markup=admin_panel_keyboard(t),
            parse_mode="HTML",
        )
        return

    await message.answer(
        text=t(
            "admin_vip_updated",
            telegram_id=user.telegram_id,
            tier=escape("unlimited (∞)" if user.is_admin_unlimited else user.tier),
            banned=str(user.is_banned),
        ),
        reply_markup=admin_panel_keyboard(t),
        parse_mode="HTML",
    )


@router.callback_query(F.data == "admin:news")
async def cb_admin_news(
    callback: CallbackQuery,
    state: FSMContext,
    cache: MarketCache,
    t: TranslateFn,
    is_admin: bool,
) -> None:
    """Show active news events and allow adding/clearing manual news locks."""
    if not is_admin:
        await callback.answer(t("admin_only"), show_alert=True)
        return
    await callback.answer()
    events = await cache.get_news_events()
    if events:
        lines = [
            f"• [{escape(ev.currency)}] {escape(ev.title)} @ {ev.event_time_utc.strftime('%H:%M UTC')}"
            for ev in events[:8]
        ]
        events_str = "\n".join(lines)
    else:
        events_str = "None"

    await state.set_state(AdminStates.waiting_for_news_lock)
    await safe_edit_message(
        callback,
        t("admin_news_prompt", active_locks=events_str),
        cancel_fsm_keyboard(t),
    )


@router.message(AdminStates.waiting_for_news_lock)
async def handle_admin_news_lock(
    message: Message,
    state: FSMContext,
    t: TranslateFn,
    is_admin: bool,
    news_filter: NewsFilter | None = None,
) -> None:
    """Add manual news lock (`USD 30 Fed Speech`) or `clear` manual locks."""
    if not is_admin:
        await state.clear()
        return

    raw = (message.text or "").strip()
    if raw.lower() == "clear":
        await state.clear()
        count = await news_filter.clear_manual_locks() if news_filter else 0
        await message.answer(
            text=t("admin_news_cleared", count=count),
            reply_markup=admin_panel_keyboard(t),
            parse_mode="HTML",
        )
        return

    parts = raw.split(maxsplit=2)
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer(
            text=t("admin_news_invalid"),
            reply_markup=cancel_fsm_keyboard(t),
            parse_mode="HTML",
        )
        return

    currency = parts[0].upper()[:6]
    minutes = max(5, min(240, int(parts[1])))
    title = parts[2] if len(parts) > 2 else f"Manual {currency} Lock"

    await state.clear()
    if news_filter is not None:
        await news_filter.add_manual_lock(currency=currency, duration_minutes=minutes, title=title)

    await message.answer(
        text=t(
            "admin_news_added",
            currency=escape(currency),
            minutes=minutes,
            title=escape(title),
        ),
        reply_markup=admin_panel_keyboard(t),
        parse_mode="HTML",
    )
