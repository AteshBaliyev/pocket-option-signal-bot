"""Inline keyboards builder with 4 Expiry modes, Forex-first grid, funnel CTAs & alerts toggle."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder

from config import SUPPORTED_LANGUAGES, TRADING_PAIRS
from engine.confluence import EXPIRY_MODES, SignalEvaluation

TranslateFn = Callable[..., str]


def build_affiliate_url(base_url: str, telegram_id: int) -> str:
    """Append `click_id=<telegram_id>` cleanly while preserving partner campaign params."""
    parsed = urlparse(base_url)
    query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query_items["click_id"] = str(telegram_id)
    updated_query = urlencode(query_items)
    return urlunparse(parsed._replace(query=updated_query))


def language_keyboard(t: TranslateFn, include_back: bool = True) -> InlineKeyboardMarkup:
    """Build 2-column language selector keyboard across all 7 supported locales."""
    builder = InlineKeyboardBuilder()
    for code, (name, flag) in SUPPORTED_LANGUAGES.items():
        builder.button(text=f"{flag} {name}", callback_data=f"lang:{code}")
    builder.adjust(2)
    if include_back:
        builder.row(InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"))
    return builder.as_markup()


def build_referral_invite_url(bot_username: str, telegram_id: int) -> str:
    """Build personal Telegram referral link `?start=ref_<tg_id>`."""
    clean_username = bot_username.lstrip("@").strip() or "TrendSignalAI_Bot"
    return f"https://t.me/{clean_username}?start=ref_{telegram_id}"


def main_menu_keyboard(t: TranslateFn, is_admin: bool = False) -> InlineKeyboardMarkup:
    """Build clean main navigation control panel with Invite Friends CTA."""
    builder = InlineKeyboardBuilder()
    builder.button(text=t("btn_get_signal"), callback_data="menu:signals")
    builder.button(text=t("btn_top_pairs"), callback_data="menu:top_pairs")
    builder.button(text=t("btn_profile"), callback_data="menu:profile")
    builder.button(text=t("btn_stats"), callback_data="menu:stats")
    builder.button(text=t("btn_language"), callback_data="menu:language")
    builder.button(text=t("btn_help"), callback_data="menu:help")
    builder.adjust(2)
    builder.row(InlineKeyboardButton(text=t("btn_invite_friends"), callback_data="menu:invite"))
    if is_admin:
        builder.row(InlineKeyboardButton(text=t("btn_admin_panel"), callback_data="admin:panel"))
    return builder.as_markup()


def invite_friends_keyboard(
    t: TranslateFn, *, invite_url: str, share_text: str
) -> InlineKeyboardMarkup:
    """Build referral share & back navigation keyboard."""
    builder = InlineKeyboardBuilder()
    share_url = f"https://t.me/share/url?url={quote(invite_url)}&text={quote(share_text)}"
    builder.row(InlineKeyboardButton(text=t("btn_share_invite"), url=share_url))
    builder.row(
        InlineKeyboardButton(text=t("btn_profile"), callback_data="menu:profile"),
        InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"),
    )
    return builder.as_markup()


def daily_limit_reached_keyboard(
    t: TranslateFn,
    *,
    ref_url: str,
    telegram_id: int,
    promo_code: str,
    show_deposit_btn: bool = True,
) -> InlineKeyboardMarkup:
    """Build upgrade CTAs when registered/VIP daily quota hits 0."""
    builder = InlineKeyboardBuilder()
    builder.row(InlineKeyboardButton(text=t("btn_invite_friends"), callback_data="menu:invite"))
    if show_deposit_btn:
        builder.row(
            InlineKeyboardButton(
                text=t("btn_deposit_promo", promo=promo_code),
                url=build_affiliate_url(ref_url, telegram_id),
            )
        )
    builder.row(
        InlineKeyboardButton(text=t("btn_check_status"), callback_data="menu:profile"),
        InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"),
    )
    return builder.as_markup()


def account_activation_keyboard(
    t: TranslateFn,
    *,
    ref_url: str,
    telegram_id: int,
    promo_code: str,
) -> InlineKeyboardMarkup:
    """Build Step 2 mandatory registration + Trader ID verification keyboard."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(
            text=t("btn_open_account_promo", promo=promo_code),
            url=build_affiliate_url(ref_url, telegram_id),
        )
    )
    builder.row(
        InlineKeyboardButton(
            text=t("btn_verify_trader_id"),
            callback_data="profile:verify_id",
        )
    )
    return builder.as_markup()


def vip_deposit_keyboard(
    t: TranslateFn,
    *,
    ref_url: str,
    telegram_id: int,
    promo_code: str,
) -> InlineKeyboardMarkup:
    """Build VIP Unlimited unlock keyboard when free trials are exhausted."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(
            text=t("btn_deposit_promo", promo=promo_code),
            url=build_affiliate_url(ref_url, telegram_id),
        )
    )
    builder.row(
        InlineKeyboardButton(text=t("btn_check_status"), callback_data="menu:profile"),
        InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"),
    )
    return builder.as_markup()


def pairs_selection_keyboard(
    t: TranslateFn,
    pairs: list[str],
    eval_map: dict[str, SignalEvaluation],
    selected_expiry_sec: int = 60,
    best_pair: SignalEvaluation | None = None,
    is_weekend: bool = False,
    page: int = 0,
    active_category: str = "all",
) -> InlineKeyboardMarkup:
    """Build Forex-First Market Control Panel (Forex & Gold on top, paginated 24/7 Crypto below)."""
    builder = InlineKeyboardBuilder()

    # Row 1: 4 Expiry Modes (S30, M1, M3, M5)
    exp_buttons: list[InlineKeyboardButton] = []
    for sec, code in EXPIRY_MODES.items():
        label = f"● {code}" if sec == selected_expiry_sec else f"⏱ {code}"
        exp_buttons.append(InlineKeyboardButton(text=label, callback_data=f"exp:set:{sec}"))
    builder.row(*exp_buttons)

    # Row 2: Dynamic AI Recommendation CTA
    if best_pair is not None:
        ai_text = t("btn_best_signal_dynamic", pair=best_pair.pair, score=best_pair.score)
    else:
        ai_text = t("btn_best_signal")
    builder.row(InlineKeyboardButton(text=ai_text, callback_data="sig:best"))

    forex_pairs: list[str] = []
    crypto_pairs: list[str] = []
    for symbol in pairs:
        spec = TRADING_PAIRS.get(symbol)
        if spec is None:
            continue
        if spec.asset_class in {"forex", "commodity"}:
            forex_pairs.append(symbol)
        elif spec.asset_class == "crypto":
            crypto_pairs.append(symbol)

    def _pair_button(symbol: str, force_fx_lock: bool = False) -> InlineKeyboardButton:
        ev = eval_map.get(symbol)
        if force_fx_lock or (ev is not None and ev.reason_key == "reason_market_closed"):
            return InlineKeyboardButton(text=f"🔒 {symbol}", callback_data=f"sig:pair:{symbol}")
        if ev is None:
            badge = "⚪"
            score_txt = "--"
        elif ev.news_locked or ev.reason_key == "reason_news_lock":
            badge = "🔴"
            score_txt = "LOCK"
        elif ev.score >= 78:
            badge = "🔥"
            score_txt = f"{ev.score}%"
        elif ev.score >= 66:
            badge = "🟢"
            score_txt = f"{ev.score}%"
        elif ev.score >= 58:
            badge = "🟡"
            score_txt = f"{ev.score}%"
        else:
            badge = "⚪"
            score_txt = f"{ev.score}%"
        return InlineKeyboardButton(
            text=f"{badge} {symbol} ({score_txt})", callback_data=f"sig:pair:{symbol}"
        )

    # Section 1 (Top): Forex & Gold
    if forex_pairs:
        builder.row(InlineKeyboardButton(text=t("section_forex_gold"), callback_data="fb:noop"))
        fx_buttons = [_pair_button(sym, force_fx_lock=is_weekend) for sym in forex_pairs]
        for i in range(0, len(fx_buttons), 2):
            builder.row(*fx_buttons[i : i + 2])

    # Section 2 (Below Forex): 24/7 Crypto (12 coins per page)
    if crypto_pairs:
        page_size = 12
        total_pages = max(1, (len(crypto_pairs) + page_size - 1) // page_size)
        current_page = max(0, min(page, total_pages - 1))
        visible_crypto = crypto_pairs[current_page * page_size : (current_page + 1) * page_size]

        builder.row(
            InlineKeyboardButton(
                text=t("section_crypto_247", page=current_page + 1, total_pages=total_pages),
                callback_data="fb:noop",
            )
        )
        cr_buttons = [_pair_button(sym) for sym in visible_crypto]
        for i in range(0, len(cr_buttons), 2):
            builder.row(*cr_buttons[i : i + 2])

        if total_pages > 1:
            prev_page = (current_page - 1) % total_pages
            next_page = (current_page + 1) % total_pages
            builder.row(
                InlineKeyboardButton(text="◀️", callback_data=f"signals:page:{prev_page}"),
                InlineKeyboardButton(
                    text=f"📄 {current_page + 1}/{total_pages}", callback_data="fb:noop"
                ),
                InlineKeyboardButton(text="▶️", callback_data=f"signals:page:{next_page}"),
            )
    else:
        current_page = 0

    builder.row(
        InlineKeyboardButton(text=t("btn_refresh"), callback_data=f"signals:page:{current_page}"),
        InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"),
    )
    return builder.as_markup()


def signal_action_keyboard(
    t: TranslateFn,
    *,
    pair: str,
    ref_url: str,
    telegram_id: int,
    promo_code: str,
    signal_id: int | None = None,
    feedback_recorded: str | None = None,
    stronger_alternative: tuple[str, int] | None = None,
    show_cta: bool = True,
    is_auto_scan: bool = False,
) -> InlineKeyboardMarkup:
    """Build inline feedback buttons + stronger-pair switch + scan actions + conversion CTA."""
    builder = InlineKeyboardBuilder()

    if stronger_alternative is not None:
        alt_pair, alt_score = stronger_alternative
        builder.row(
            InlineKeyboardButton(
                text=t("btn_switch_stronger", pair=alt_pair, score=alt_score),
                callback_data=f"sig:pair:{alt_pair}",
            )
        )

    if signal_id is not None:
        if feedback_recorded in {"WIN", "LOSS"}:
            recorded_text = (
                t("btn_feedback_recorded_win")
                if feedback_recorded == "WIN"
                else t("btn_feedback_recorded_loss")
            )
            builder.row(InlineKeyboardButton(text=recorded_text, callback_data="fb:noop"))
        else:
            builder.row(
                InlineKeyboardButton(text=t("btn_feedback_win"), callback_data=f"fb:win:{signal_id}"),
                InlineKeyboardButton(text=t("btn_feedback_loss"), callback_data=f"fb:loss:{signal_id}"),
            )

    scan_cb = "sig:best" if is_auto_scan else f"sig:pair:{pair}"
    builder.row(
        InlineKeyboardButton(text=t("btn_new_scan"), callback_data=scan_cb),
        InlineKeyboardButton(text=t("btn_choose_other_pair"), callback_data="menu:signals"),
    )
    if show_cta:
        builder.row(
            InlineKeyboardButton(
                text=t("btn_trade_with_promo", promo=promo_code),
                url=build_affiliate_url(ref_url, telegram_id),
            )
        )
    builder.row(InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"))
    return builder.as_markup()


def no_trade_keyboard(
    t: TranslateFn,
    current_pair: str,
    recommended: list[SignalEvaluation],
) -> InlineKeyboardMarkup:
    """Build inline buttons for indecisive/closed pairs with immediate 1-tap switch to #1 active coin."""
    builder = InlineKeyboardBuilder()
    if recommended:
        top = recommended[0]
        builder.row(
            InlineKeyboardButton(
                text=t("btn_get_top_now", pair=top.pair, score=top.score),
                callback_data=f"sig:pair:{top.pair}",
            )
        )
        for ev in recommended[1:3]:
            icon = "🔥" if ev.score >= 78 else ("🟢" if ev.score >= 66 else "🟡")
            builder.row(
                InlineKeyboardButton(
                    text=f"{icon} {ev.pair} • {ev.score}%",
                    callback_data=f"sig:pair:{ev.pair}",
                )
            )
    builder.row(
        InlineKeyboardButton(text=t("btn_new_scan"), callback_data="sig:best"),
        InlineKeyboardButton(text=t("btn_choose_other_pair"), callback_data="menu:signals"),
    )
    builder.row(InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"))
    return builder.as_markup()


def affiliate_gate_keyboard(
    t: TranslateFn,
    ref_url: str,
    telegram_id: int,
    promo_code: str = "WELCOME50",
) -> InlineKeyboardMarkup:
    """Build affiliate registration & Trader ID verification keyboard."""
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(
            text=t("btn_open_account_promo", promo=promo_code),
            url=build_affiliate_url(ref_url, telegram_id),
        )
    )
    builder.row(
        InlineKeyboardButton(text=t("btn_verify_trader_id"), callback_data="profile:verify_id"),
        InlineKeyboardButton(text=t("btn_check_status"), callback_data="menu:profile"),
    )
    builder.row(InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"))
    return builder.as_markup()


def profile_keyboard(
    t: TranslateFn,
    *,
    ref_url: str,
    telegram_id: int,
    is_vip: bool,
    alerts_enabled: bool,
    promo_code: str = "WELCOME50",
) -> InlineKeyboardMarkup:
    """Build profile keyboard with VIP deposit CTA, ID verification, history, and notifications toggle."""
    builder = InlineKeyboardBuilder()
    if not is_vip:
        builder.row(
            InlineKeyboardButton(
                text=t("btn_open_account_promo", promo=promo_code),
                url=build_affiliate_url(ref_url, telegram_id),
            )
        )
    builder.row(
        InlineKeyboardButton(text=t("btn_verify_trader_id"), callback_data="profile:verify_id"),
        InlineKeyboardButton(text=t("btn_signal_history"), callback_data="profile:history"),
    )
    builder.row(InlineKeyboardButton(text=t("btn_invite_friends"), callback_data="menu:invite"))
    alert_label = t("btn_toggle_alerts_off") if alerts_enabled else t("btn_toggle_alerts_on")
    builder.row(InlineKeyboardButton(text=alert_label, callback_data="profile:toggle_alerts"))
    builder.row(
        InlineKeyboardButton(text=t("btn_refresh"), callback_data="menu:profile"),
        InlineKeyboardButton(text=t("btn_back_menu"), callback_data="menu:home"),
    )
    return builder.as_markup()


def cancel_fsm_keyboard(t: TranslateFn) -> InlineKeyboardMarkup:
    """Build simple cancel button for FSM prompts."""
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text=t("btn_cancel"), callback_data="fsm:cancel")]]
    )


def admin_panel_keyboard(t: TranslateFn) -> InlineKeyboardMarkup:
    """Build administrator control panel keyboard."""
    builder = InlineKeyboardBuilder()
    builder.button(text=t("btn_admin_stats"), callback_data="admin:stats")
    builder.button(text=t("btn_admin_broadcast"), callback_data="admin:broadcast")
    builder.button(text=t("btn_admin_vip"), callback_data="admin:vip")
    builder.button(text=t("btn_admin_lookup"), callback_data="admin:lookup")
    builder.button(text=t("btn_admin_news"), callback_data="admin:news")
    builder.button(text=t("btn_back_menu"), callback_data="menu:home")
    builder.adjust(2)
    return builder.as_markup()
