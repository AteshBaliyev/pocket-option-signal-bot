"""Handlers for strict onboarding, 5-tier quota welcome, invite friends menu & help."""

from __future__ import annotations

import logging
from collections.abc import Callable
from html import escape

from aiogram import F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from bot.i18n import Translator
from bot.keyboards import (
    build_referral_invite_url,
    invite_friends_keyboard,
    language_keyboard,
    main_menu_keyboard,
)
from config import SUPPORTED_LANGUAGES, Settings
from database.crud import get_user_signal_quota, update_user_language
from database.db import DatabaseManager
from database.models import User
from engine.session_manager import get_active_utc_sessions

router = Router(name="start")
logger = logging.getLogger(__name__)
TranslateFn = Callable[..., str]


def _tier_badge(t: TranslateFn, user: User, *, global_unlimited: bool = False) -> str:
    qual_refs = int(user.qualified_referrals or 0)
    if (
        bool(global_unlimited)
        or bool(user.is_admin_unlimited)
        or qual_refs >= 3
        or bool(user.has_depositing_referral)
    ):
        return t("tier_unlimited")
    if qual_refs >= 1:
        return t("tier_ref_50")
    if bool(user.is_vip) or user.tier == "vip":
        return t("tier_vip")
    if bool(user.is_registered) or user.tier == "registered":
        return t("tier_registered")
    return t("tier_unverified")


def format_quota_status(t: TranslateFn, user: User, settings: Settings) -> str:
    """Format human-readable active tier remaining quota cleanly."""
    quota = get_user_signal_quota(
        user,
        trial_total=settings.FREE_TRIALS_COUNT,
        tier1_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
        tier2_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        global_unlimited=settings.GLOBAL_UNLIMITED_MODE,
    )
    if quota.is_unlimited:
        return t("vip_unlimited_label")
    return f"{quota.remaining}/{quota.daily_limit}"


def build_step2_registration_text(t: TranslateFn, settings: Settings) -> str:
    """Render Step 2 registration + WELCOME50 bonus card explaining 15/day & 25/day VIP."""
    promo_min = settings.PROMO_MIN_DEPOSIT
    bonus_example_total = int(round(promo_min * 1.5))
    return t(
        "step2_registration_card",
        promo_code=escape(settings.PROMO_CODE),
        promo_min=f"{promo_min:.0f}",
        bonus_example_total=bonus_example_total,
        free_trials=settings.FREE_TRIALS_COUNT,
        reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
        vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        vip_min=f"{settings.MIN_DEPOSIT_USD:.0f}",
    )


def build_invite_card(
    t: TranslateFn, user: User, settings: Settings, bot_username: str | None = None
) -> tuple[str, InlineKeyboardMarkup]:
    """Render personalized Invite Friends dashboard & share keyboard."""
    uname = (bot_username or settings.BOT_USERNAME).lstrip("@")
    invite_url = build_referral_invite_url(uname, user.telegram_id)
    quota_status = format_quota_status(t, user, settings)
    dep_ref_status = t("status_enabled") if user.has_depositing_referral else t("status_disabled")

    text = t(
        "invite_friends_card",
        invite_url=escape(invite_url),
        qualified=int(user.qualified_referrals),
        dep_ref_status=dep_ref_status,
        current_limit=escape(quota_status),
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        vip_min=f"{settings.MIN_DEPOSIT_USD:.0f}",
        promo_code=escape(settings.PROMO_CODE),
    )
    share_text = t("invite_share_text", invite_url=invite_url, promo_code=settings.PROMO_CODE)
    markup = invite_friends_keyboard(t, invite_url=invite_url, share_text=share_text)
    return text, markup


async def safe_edit_message(
    callback: CallbackQuery,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Edit callback message gracefully, handling photo messages and 'not modified' errors."""
    if callback.message is None:
        return
    if getattr(callback.message, "photo", None):
        try:
            await callback.message.delete()
        except TelegramBadRequest:
            logger.debug("Could not delete previous photo message")
        await callback.message.answer(
            text=text,
            reply_markup=reply_markup,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
        return
    try:
        await callback.message.edit_text(
            text=text,
            reply_markup=reply_markup,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
    except TelegramBadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            await callback.message.answer(
                text=text,
                reply_markup=reply_markup,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )


def build_welcome_text(t: TranslateFn, user: User, settings: Settings) -> str:
    """Format localized welcome card with active tier quota, sessions & promo overview."""
    sessions = get_active_utc_sessions()
    sessions_str = ", ".join(sessions) if sessions else "24/7 Crypto"
    name = escape(user.first_name or user.username or "Trader")
    trial_status = format_quota_status(t, user, settings)
    return t(
        "welcome_message",
        name=name,
        tier_badge=_tier_badge(t, user, global_unlimited=settings.GLOBAL_UNLIMITED_MODE),
        active_sessions=escape(sessions_str),
        min_score=settings.MIN_CONFLUENCE_SCORE,
        vip_min=f"{settings.MIN_DEPOSIT_USD:.0f}",
        trial_total=settings.FREE_TRIALS_COUNT,
        reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
        vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        trial_status=escape(trial_status),
        promo_code=escape(settings.PROMO_CODE),
        promo_min=f"{settings.PROMO_MIN_DEPOSIT:.0f}",
    )


@router.message(Command("start"))
async def cmd_start(
    message: Message,
    state: FSMContext,
    db_user: User,
    is_new_user: bool,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Step 1: Force language selection on first /start; otherwise open control panel."""
    await state.clear()
    if is_new_user or not db_user.has_selected_lang:
        await message.answer(
            text=t("choose_language"),
            reply_markup=language_keyboard(t, include_back=False),
            parse_mode="HTML",
        )
        return

    await message.answer(
        text=build_welcome_text(t, db_user, settings),
        reply_markup=main_menu_keyboard(t, is_admin=is_admin),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.message(Command("language"))
async def cmd_language(message: Message, state: FSMContext, t: TranslateFn) -> None:
    """Handle /language command."""
    await state.clear()
    await message.answer(
        text=t("choose_language"),
        reply_markup=language_keyboard(t, include_back=True),
        parse_mode="HTML",
    )


@router.message(Command("invite"))
async def cmd_invite(
    message: Message,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
    bot_username: str | None = None,
) -> None:
    """Open Invite Friends & Boost Limits screen."""
    if not db_user.has_selected_lang:
        await message.answer(
            text=t("choose_language"),
            reply_markup=language_keyboard(t, include_back=False),
            parse_mode="HTML",
        )
        return
    text, markup = build_invite_card(t, db_user, settings, bot_username=bot_username)
    await message.answer(
        text=text,
        reply_markup=markup,
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.callback_query(F.data == "menu:invite")
async def cb_invite(
    callback: CallbackQuery,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
    bot_username: str | None = None,
) -> None:
    """Open Invite Friends & Boost Limits card from Main Menu or Profile."""
    await callback.answer()
    if not db_user.has_selected_lang:
        await safe_edit_message(callback, t("choose_language"), language_keyboard(t, include_back=False))
        return
    text, markup = build_invite_card(t, db_user, settings, bot_username=bot_username)
    await safe_edit_message(callback, text, markup)


@router.message(Command("help"))
async def cmd_help(message: Message, t: TranslateFn, settings: Settings, is_admin: bool) -> None:
    """Handle /help command."""
    text = t(
        "help_message",
        min_score=settings.MIN_CONFLUENCE_SCORE,
        vip_min=f"{settings.VIP_MIN_DEPOSIT_USD:.0f}",
        trial_total=settings.FREE_TRIALS_COUNT,
        reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
        vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        promo_code=escape(settings.PROMO_CODE),
        promo_min=f"{settings.PROMO_MIN_DEPOSIT:.0f}",
    )
    await message.answer(
        text=text,
        reply_markup=main_menu_keyboard(t, is_admin=is_admin),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.callback_query(F.data == "menu:home")
async def cb_home(
    callback: CallbackQuery,
    state: FSMContext,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Return to main menu (or Step 1 if language not selected)."""
    await state.clear()
    await callback.answer()
    if not db_user.has_selected_lang:
        await safe_edit_message(callback, t("choose_language"), language_keyboard(t, include_back=False))
        return
    await safe_edit_message(
        callback,
        build_welcome_text(t, db_user, settings),
        main_menu_keyboard(t, is_admin=is_admin),
    )


@router.callback_query(F.data == "menu:language")
async def cb_language_menu(callback: CallbackQuery, t: TranslateFn) -> None:
    """Open language selection menu."""
    await callback.answer()
    await safe_edit_message(callback, t("choose_language"), language_keyboard(t, include_back=True))


@router.callback_query(F.data == "menu:help")
async def cb_help(
    callback: CallbackQuery, t: TranslateFn, settings: Settings, is_admin: bool
) -> None:
    """Show quantitative strategy & 5-tier limit instructions."""
    await callback.answer()
    text = t(
        "help_message",
        min_score=settings.MIN_CONFLUENCE_SCORE,
        vip_min=f"{settings.VIP_MIN_DEPOSIT_USD:.0f}",
        trial_total=settings.FREE_TRIALS_COUNT,
        reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
        vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
        promo_code=escape(settings.PROMO_CODE),
        promo_min=f"{settings.PROMO_MIN_DEPOSIT:.0f}",
    )
    await safe_edit_message(callback, text, main_menu_keyboard(t, is_admin=is_admin))


@router.callback_query(F.data.startswith("lang:"))
async def cb_set_language(
    callback: CallbackQuery,
    db: DatabaseManager,
    db_user: User,
    translator: Translator,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Persist language (`has_selected_lang = True`) and open localized Main Menu."""
    code = (callback.data or "").split(":", 1)[1].lower()
    if code not in SUPPORTED_LANGUAGES:
        await callback.answer("Unsupported language", show_alert=True)
        return

    async with db.session() as session:
        updated_user = await update_user_language(
            session, db_user.telegram_id, code, mark_selected=True
        )
    active_user = updated_user or db_user
    active_user.language = code
    active_user.has_selected_lang = True

    def new_t(key: str, **kwargs: object) -> str:
        return translator.t(code, key, **kwargs)

    lang_name, flag = SUPPORTED_LANGUAGES[code]
    await callback.answer(new_t("language_updated", language=f"{flag} {lang_name}"))
    await safe_edit_message(
        callback,
        build_welcome_text(new_t, active_user, settings),
        main_menu_keyboard(new_t, is_admin=is_admin),
    )
