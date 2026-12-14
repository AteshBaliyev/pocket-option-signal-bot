"""Handlers for user profile, anti-theft Trader ID verification, referrals & notifications."""

from __future__ import annotations

import re
from collections.abc import Callable
from html import escape

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from api.postback_server import notify_inviter_referral_reward
from bot.handlers.start import (
    _tier_badge,
    build_step2_registration_text,
    build_welcome_text,
    format_quota_status,
    safe_edit_message,
)
from bot.i18n import Translator
from bot.keyboards import (
    account_activation_keyboard,
    cancel_fsm_keyboard,
    main_menu_keyboard,
    profile_keyboard,
)
from bot.states import VerificationStates
from config import TRADING_PAIRS, Settings
from database.crud import (
    bind_trader_id,
    get_user_recent_signals,
    process_referral_qualification,
    toggle_user_auto_alerts,
)
from database.db import DatabaseManager
from database.models import User

router = Router(name="profile")
TranslateFn = Callable[..., str]

TRADER_ID_PATTERN = re.compile(r"^\d{5,15}$")


async def _render_profile(
    t: TranslateFn, user: User, settings: Settings
) -> tuple[str, object]:
    """Render profile overview including 5-tier quota, qualified referrals & alerts toggle."""
    lang = user.language or settings.DEFAULT_LANGUAGE
    decided = user.wins_count + user.losses_count
    winrate = round((user.wins_count / decided) * 100.0, 1) if decided > 0 else 0.0
    trader_id_display = escape(user.pocket_option_id) if user.pocket_option_id else t("not_linked")
    alerts_status = t("status_enabled") if user.auto_alerts_enabled else t("status_disabled")
    quota_text = format_quota_status(t, user, settings)

    text = t(
        "profile_message",
        telegram_id=user.telegram_id,
        tier_badge=_tier_badge(t, user, global_unlimited=settings.GLOBAL_UNLIMITED_MODE),
        trader_id=trader_id_display,
        deposit=f"{user.total_deposit_usd:.2f}",
        vip_min=f"{settings.VIP_MIN_DEPOSIT_USD:.0f}",
        quota_status=escape(quota_text),
        qualified=int(user.qualified_referrals),
        total_signals=user.total_signals_received,
        wins=user.wins_count,
        losses=user.losses_count,
        winrate=winrate,
        alerts_status=alerts_status,
    )
    markup = profile_keyboard(
        t,
        ref_url=settings.get_referral_url(lang),
        telegram_id=user.telegram_id,
        is_vip=(user.is_vip or user.is_admin_unlimited or settings.GLOBAL_UNLIMITED_MODE),
        alerts_enabled=user.auto_alerts_enabled,
        promo_code=settings.PROMO_CODE,
    )
    return text, markup


@router.message(Command("profile"))
async def cmd_profile(
    message: Message,
    state: FSMContext,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
) -> None:
    """Show user profile via /profile."""
    await state.clear()
    text, markup = await _render_profile(t, db_user, settings)
    await message.answer(
        text=text,
        reply_markup=markup,  # type: ignore[arg-type]
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.callback_query(F.data == "menu:profile")
async def cb_profile(
    callback: CallbackQuery,
    state: FSMContext,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
) -> None:
    """Open user profile & affiliate verification status."""
    await state.clear()
    await callback.answer()
    text, markup = await _render_profile(t, db_user, settings)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data == "profile:verify_id")
async def cb_start_verify_id(
    callback: CallbackQuery, state: FSMContext, t: TranslateFn
) -> None:
    """Enter FSM state asking user for their Pocket Option numeric Trader ID."""
    await callback.answer()
    await state.set_state(VerificationStates.waiting_for_trader_id)
    await safe_edit_message(callback, t("enter_trader_id_prompt"), cancel_fsm_keyboard(t))


@router.callback_query(F.data == "fsm:cancel")
async def cb_cancel_fsm(
    callback: CallbackQuery,
    state: FSMContext,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Cancel active FSM flow and return cleanly to main menu."""
    await state.clear()
    await callback.answer(t("action_cancelled"))
    await safe_edit_message(
        callback,
        build_welcome_text(t, db_user, settings),
        main_menu_keyboard(t, is_admin=is_admin),
    )


@router.message(Command("cancel"))
async def cmd_cancel(
    message: Message,
    state: FSMContext,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Cancel any active FSM flow via /cancel."""
    await state.clear()
    await message.answer(
        text=f"{t('action_cancelled')}\n\n{build_welcome_text(t, db_user, settings)}",
        reply_markup=main_menu_keyboard(t, is_admin=is_admin),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.message(VerificationStates.waiting_for_trader_id)
async def handle_trader_id_input(
    message: Message,
    state: FSMContext,
    db: DatabaseManager,
    db_user: User,
    lang: str,
    t: TranslateFn,
    translator: Translator,
    settings: Settings,
    is_admin: bool,
) -> None:
    """Enforce strict 1-to-1 anti-theft verification and credit inviter referrals on proof."""
    raw_input = (message.text or "").strip()
    if not TRADER_ID_PATTERN.fullmatch(raw_input):
        await message.answer(
            text=t("invalid_trader_id_format"),
            reply_markup=cancel_fsm_keyboard(t),
            parse_mode="HTML",
        )
        return

    inviter: User | None = None
    reg_credited = False
    dep_credited = False
    async with db.session() as session:
        status, updated_user = await bind_trader_id(
            session,
            telegram_id=db_user.telegram_id,
            trader_id=raw_input,
            vip_min_deposit_usd=settings.VIP_MIN_DEPOSIT_USD,
            free_trials_count=settings.FREE_TRIALS_COUNT,
        )
        if updated_user is not None and status in {"verified_vip", "verified_registered"}:
            inviter, reg_credited, dep_credited = await process_referral_qualification(
                session, updated_user, min_deposit_usd=settings.MIN_DEPOSIT_USD
            )

    ref_url = settings.get_referral_url(lang)

    if status == "already_taken":
        await message.answer(
            text=t("trader_id_already_taken"),
            reply_markup=cancel_fsm_keyboard(t),
            parse_mode="HTML",
        )
        return

    if status == "not_registered_via_link":
        await state.clear()
        await message.answer(
            text=t("trader_id_not_in_postbacks"),
            reply_markup=account_activation_keyboard(
                t,
                ref_url=ref_url,
                telegram_id=db_user.telegram_id,
                promo_code=settings.PROMO_CODE,
            ),
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
        return

    if status == "wrong_referral_owner":
        await state.clear()
        await message.answer(
            text=t("trader_id_wrong_ref_owner"),
            reply_markup=account_activation_keyboard(
                t,
                ref_url=ref_url,
                telegram_id=db_user.telegram_id,
                promo_code=settings.PROMO_CODE,
            ),
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
        return

    await state.clear()
    active_user = updated_user or db_user
    if inviter is not None and (reg_credited or dep_credited) and message.bot is not None:
        await notify_inviter_referral_reward(
            bot=message.bot,
            translator=translator,
            inviter=inviter,
            tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
            reg_credited=reg_credited,
            dep_credited=dep_credited,
        )

    if status == "verified_vip":
        msg = t(
            "trader_id_verified_vip",
            trader_id=escape(raw_input),
            deposit=f"{active_user.total_deposit_usd:.2f}",
            vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
        )
    else:
        msg = t(
            "trader_id_verified_registered",
            trader_id=escape(raw_input),
            reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
            vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
            vip_min=f"{settings.VIP_MIN_DEPOSIT_USD:.0f}",
            promo_code=escape(settings.PROMO_CODE),
        )

    await message.answer(
        text=msg,
        reply_markup=main_menu_keyboard(t, is_admin=is_admin),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@router.callback_query(F.data == "profile:toggle_alerts")
async def cb_toggle_alerts(
    callback: CallbackQuery,
    db: DatabaseManager,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
) -> None:
    """Allow any user to mute/unmute automated Market Stability & funnel notifications."""
    async with db.session() as session:
        new_state = await toggle_user_auto_alerts(session, db_user.telegram_id)
    if new_state is not None:
        db_user.auto_alerts_enabled = new_state

    status_label = t("status_enabled") if db_user.auto_alerts_enabled else t("status_disabled")
    await callback.answer(t("alerts_toggled", status=status_label))
    text, markup = await _render_profile(t, db_user, settings)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]


@router.callback_query(F.data == "profile:history")
async def cb_signal_history(
    callback: CallbackQuery,
    db: DatabaseManager,
    db_user: User,
    t: TranslateFn,
    settings: Settings,
) -> None:
    """Show the user's last 10 signals and their outcomes."""
    await callback.answer()
    async with db.session() as session:
        signals = await get_user_recent_signals(session, db_user.id, limit=10)

    if not signals:
        text = f"{t('signal_history_header')}\n\n{t('signal_history_empty')}"
    else:
        lines = []
        for s in signals:
            pair_spec = TRADING_PAIRS.get(s.pair)
            decimals = pair_spec.price_decimals if pair_spec else 5
            entry_str = f"{s.entry_price:.{decimals}f}"
            close_str = f"{s.close_price:.{decimals}f}" if s.close_price is not None else "..."
            exp_sec = getattr(s, "expiry_seconds", None) or (s.expiry_minutes * 60)
            exp_txt = f"{exp_sec}s" if exp_sec < 60 else f"{exp_sec // 60}m"
            lines.append(
                t(
                    "signal_history_item",
                    pair=escape(s.pair),
                    direction=escape(s.direction),
                    expiry=exp_txt,
                    score=s.confluence_score,
                    status=escape(s.status),
                    entry=entry_str,
                    close=close_str,
                )
            )
        text = f"{t('signal_history_header')}\n\n" + "\n".join(lines)

    _, markup = await _render_profile(t, db_user, settings)
    await safe_edit_message(callback, text, markup)  # type: ignore[arg-type]
