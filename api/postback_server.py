"""FastAPI webhook server for Pocket Option affiliate postbacks and runtime health checks."""

from __future__ import annotations

import hmac
import logging
from typing import TYPE_CHECKING, Any

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from config import Settings
from database.crud import (
    get_global_signal_stats,
    process_affiliate_postback,
    process_referral_qualification,
)
from database.db import DatabaseManager
from database.models import User
from engine.market_worker import MarketCache

if TYPE_CHECKING:
    from bot.i18n import Translator

logger = logging.getLogger(__name__)


def _verify_secret(provided: str | None, expected: str) -> bool:
    """Constant-time verification of the postback webhook secret."""
    if not expected:
        return False
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _first_present(mapping: dict[str, Any], *keys: str) -> str | None:
    """Return the first non-empty string value matching any alias key."""
    for key in keys:
        val = mapping.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return None


def _parse_float(raw: str | None, default: float = 0.0) -> float:
    if not raw:
        return default
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return default


def create_postback_app(
    *,
    settings: Settings,
    db: DatabaseManager,
    cache: MarketCache,
    translator: Translator,
    bot: Bot | None = None,
) -> FastAPI:
    """Build FastAPI app handling Pocket Option affiliate postbacks and health probes."""
    app = FastAPI(
        title="Pocket Option Signal Bot Postback API",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.db = db
    app.state.cache = cache
    app.state.translator = translator
    app.state.bot = bot

    @app.get("/health")
    async def health_check() -> JSONResponse:
        summary = await cache.get_health_summary()
        return JSONResponse(status_code=status.HTTP_200_OK, content=summary)

    @app.get("/api/stats")
    async def system_stats(
        secret: str | None = Query(default=None),
        x_postback_secret: str | None = Header(default=None),
    ) -> JSONResponse:
        provided = x_postback_secret or secret
        if not _verify_secret(provided, settings.POSTBACK_SECRET):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid secret")

        async with db.session() as session:
            sig_stats = await get_global_signal_stats(session)
        evals = await cache.get_all_evaluations()
        pair_scores = [
            {
                "pair": ev.pair,
                "decision": ev.decision,
                "score": ev.score,
                "session": ev.session_name,
                "news_locked": ev.news_locked,
            }
            for ev in evals
        ]
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"signals": sig_stats, "market": pair_scores},
        )

    @app.api_route("/webhook/pocket", methods=["GET", "POST"])
    @app.api_route("/api/postback/pocket-option", methods=["GET", "POST"])
    async def handle_pocket_option_postback(
        request: Request,
        x_postback_secret: str | None = Header(default=None),
    ) -> JSONResponse:
        """Accept Pocket Option affiliate postbacks via /webhook/pocket or /api/postback/pocket-option."""
        payload: dict[str, Any] = dict(request.query_params)
        if request.method == "POST":
            content_type = request.headers.get("content-type", "").lower()
            try:
                if "application/json" in content_type:
                    body = await request.json()
                    if isinstance(body, dict):
                        payload.update(body)
                elif "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
                    form = await request.form()
                    payload.update(dict(form))
            except Exception as exc:
                logger.warning("Failed parsing POST postback body: %s", exc)

        provided_secret = x_postback_secret or _first_present(payload, "secret", "token", "key")
        if not _verify_secret(provided_secret, settings.POSTBACK_SECRET):
            logger.warning("Rejected unauthorized postback attempt from %s", request.client)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid postback secret")

        trader_id = _first_present(payload, "trader_id", "uid", "user_id", "trader")
        if not trader_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Missing trader_id parameter",
            )

        event_type = _first_present(payload, "event", "event_type", "type", "status") or "reg"
        amount_usd = _parse_float(
            _first_present(payload, "sumdep", "amount", "sum", "deposit", "payout"),
            default=0.0,
        )
        currency = _first_present(payload, "currency", "curr") or "USD"
        country = _first_present(payload, "country", "geo")
        click_id = _first_present(payload, "click_id", "sub_id1", "sub_id", "sub1")
        if click_id is None:
            cid_fallback = _first_present(payload, "cid")
            if cid_fallback and cid_fallback != "999909":
                click_id = cid_fallback

        async with db.session() as session:
            postback, user, newly_registered, newly_vip = await process_affiliate_postback(
                session,
                trader_id=trader_id,
                event_type=event_type,
                amount_usd=amount_usd,
                currency=currency,
                country=country,
                click_id=click_id,
                raw_payload=payload,
                vip_min_deposit_usd=settings.VIP_MIN_DEPOSIT_USD,
                free_trials_count=settings.FREE_TRIALS_COUNT,
            )
            inviter: User | None = None
            reg_credited_now = False
            dep_credited_now = False
            if user is not None:
                inviter, reg_credited_now, dep_credited_now = await process_referral_qualification(
                    session, user, min_deposit_usd=settings.MIN_DEPOSIT_USD
                )

        logger.info(
            "Processed PO postback #%d | event=%s | trader_id=%s | amount=%.2f | matched_user=%s | new_vip=%s",
            postback.id,
            postback.event_type,
            postback.trader_id,
            postback.amount_usd,
            user.telegram_id if user else None,
            newly_vip,
        )

        # Notify matched user, inviter (if qualified), and configured ADMIN_IDS
        active_bot: Bot | None = app.state.bot
        if active_bot is not None:
            if user is not None:
                await _notify_affiliate_upgrade(
                    bot=active_bot,
                    translator=translator,
                    telegram_id=user.telegram_id,
                    lang=user.language,
                    trader_id=trader_id,
                    total_deposit_usd=user.total_deposit_usd,
                    vip_min=settings.VIP_MIN_DEPOSIT_USD,
                    reg_daily_limit=settings.FREE_DAILY_SIGNAL_LIMIT,
                    vip_daily_limit=settings.VIP_DAILY_SIGNAL_LIMIT,
                    promo_code=settings.PROMO_CODE,
                    newly_registered=newly_registered,
                    newly_vip=newly_vip,
                    amount_usd=amount_usd,
                )
            if inviter is not None and (reg_credited_now or dep_credited_now):
                await notify_inviter_referral_reward(
                    bot=active_bot,
                    translator=translator,
                    inviter=inviter,
                    tier3_limit=settings.REFERRAL_TIER3_DAILY_LIMIT,
                    reg_credited=reg_credited_now,
                    dep_credited=dep_credited_now,
                )
            if settings.ADMIN_IDS:
                await _notify_admins_postback(
                    bot=active_bot,
                    admin_ids=settings.ADMIN_IDS,
                    event_type=postback.event_type,
                    trader_id=trader_id,
                    amount_usd=amount_usd,
                    matched_tg_id=user.telegram_id if user else None,
                    newly_vip=newly_vip,
                )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "ok": True,
                "postback_id": postback.id,
                "matched_telegram_id": user.telegram_id if user else None,
                "tier": user.tier if user else "unmatched",
                "newly_registered": newly_registered,
                "newly_vip": newly_vip,
            },
        )

    return app


async def _notify_affiliate_upgrade(
    *,
    bot: Bot,
    translator: Translator,
    telegram_id: int,
    lang: str,
    trader_id: str,
    total_deposit_usd: float,
    vip_min: float,
    reg_daily_limit: int,
    vip_daily_limit: int,
    promo_code: str,
    newly_registered: bool,
    newly_vip: bool,
    amount_usd: float,
) -> None:
    """Push instant Telegram confirmation when postback verifies registration or upgrades tier."""
    text: str | None = None
    if newly_vip:
        text = translator.t(
            lang,
            "postback_vip_unlocked",
            trader_id=trader_id,
            deposit=f"{total_deposit_usd:.2f}",
            vip_daily_limit=vip_daily_limit,
        )
    elif newly_registered:
        text = translator.t(
            lang,
            "postback_registered_verified",
            trader_id=trader_id,
            reg_daily_limit=reg_daily_limit,
            vip_daily_limit=vip_daily_limit,
            vip_min=f"{vip_min:.0f}",
            promo_code=promo_code,
        )
    elif amount_usd > 0:
        remaining = max(0.0, vip_min - total_deposit_usd)
        text = translator.t(
            lang,
            "postback_deposit_received",
            amount=f"{amount_usd:.2f}",
            total=f"{total_deposit_usd:.2f}",
            remaining=f"{remaining:.2f}",
        )

    if not text:
        return

    try:
        await bot.send_message(chat_id=telegram_id, text=text, parse_mode="HTML")
    except (TelegramForbiddenError, TelegramBadRequest) as exc:
        logger.debug("Could not send postback notice to %s: %s", telegram_id, exc)
    except Exception as exc:
        logger.warning("Unexpected error sending postback notice to %s: %s", telegram_id, exc)


async def notify_inviter_referral_reward(
    *,
    bot: Bot,
    translator: Translator,
    inviter: User,
    tier3_limit: int = 50,
    reg_credited: bool = False,
    dep_credited: bool = False,
) -> None:
    """Notify inviter immediately when an invited friend qualifies or makes a deposit."""
    lang = inviter.language or "en"
    if dep_credited:
        text = translator.t(lang, "referral_deposit_unlimited_notice")
    elif reg_credited:
        cnt = int(inviter.qualified_referrals)
        if cnt >= 3 or inviter.has_depositing_referral or inviter.is_admin_unlimited:
            new_limit = translator.t(lang, "vip_unlimited_label")
        else:
            new_limit = translator.t(lang, "daily_limit_fmt", limit=tier3_limit)
        text = translator.t(
            lang,
            "referral_registered_progress_notice",
            count=cnt,
            new_limit=new_limit,
        )
    else:
        return

    try:
        await bot.send_message(chat_id=inviter.telegram_id, text=text, parse_mode="HTML")
    except (TelegramForbiddenError, TelegramBadRequest):
        logger.debug("Could not deliver referral reward notice to %s", inviter.telegram_id)
    except Exception as exc:
        logger.warning("Error notifying inviter %s: %s", inviter.telegram_id, exc)


async def _notify_admins_postback(
    *,
    bot: Bot,
    admin_ids: list[int],
    event_type: str,
    trader_id: str,
    amount_usd: float,
    matched_tg_id: int | None,
    newly_vip: bool,
) -> None:
    """Alert admins in Telegram whenever an affiliate registration/deposit postback fires."""
    status_tag = "VIP UNLOCKED" if newly_vip else event_type.upper()
    msg = (
        f"🔔 <b>Pocket Option Postback [{status_tag}]</b>\n"
        f"• Trader ID: <code>{trader_id}</code>\n"
        f"• Matched TG ID: <code>{matched_tg_id if matched_tg_id else 'Unbound yet'}</code>\n"
        f"• Deposit: <b>${amount_usd:.2f}</b>"
    )
    for admin_id in admin_ids:
        try:
            await bot.send_message(chat_id=admin_id, text=msg, parse_mode="HTML")
        except (TelegramForbiddenError, TelegramBadRequest):
            continue
        except Exception as exc:
            logger.debug("Could not send admin postback alert to %s: %s", admin_id, exc)
