"""Async database CRUD operations for users, signals, quotas, and affiliate postbacks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import AffiliatePostback, BotSetting, Signal, User, utcnow


def ensure_utc(dt: datetime) -> datetime:
    """Normalize SQLite naive datetimes or aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(slots=True)
class QuotaCheckResult:
    """Outcome of computing or consuming a user's tiered signal quota."""

    allowed: bool
    tier: str  # "unlimited" | "tier3_ref" | "tier2_vip" | "tier1_reg" | "tier0_trial"
    used_today: int
    daily_limit: int
    remaining: int
    is_unlimited: bool = False
    free_trials_left: int = 0
    requires_registration: bool = False
    requires_vip_deposit: bool = False
    daily_limit_reached: bool = False


def get_user_signal_quota(
    user: User,
    *,
    now_utc: datetime | None = None,
    trial_total: int = 3,
    tier1_limit: int = 15,
    tier2_limit: int = 25,
    tier3_limit: int = 50,
    global_unlimited: bool = False,
) -> QuotaCheckResult:
    """Compute user's active tier quota in strict priority order, resetting UTC counters on rollover."""
    today_str = (now_utc or utcnow()).strftime("%Y-%m-%d")
    if user.last_reset_date != today_str:
        user.daily_signals_used = 0
        user.last_reset_date = today_str

    used_today = max(0, int(user.daily_signals_used or 0))
    qual_refs = max(0, int(user.qualified_referrals or 0))

    # Priority 1: Unlimited (Global promo toggle OR Admin /grant_vip OR >=3 referrals OR >=1 depositor)
    if (
        bool(global_unlimited)
        or bool(user.is_admin_unlimited)
        or qual_refs >= 3
        or bool(user.has_depositing_referral)
    ):
        return QuotaCheckResult(
            allowed=True,
            tier="unlimited",
            used_today=used_today,
            daily_limit=0,
            remaining=999999,
            is_unlimited=True,
            free_trials_left=max(0, int(user.free_trials_left or 0)),
        )

    # Priority 2: Tier 3 (50 / day) — >= 1 qualified registered referral
    if qual_refs >= 1:
        rem = max(0, tier3_limit - used_today)
        return QuotaCheckResult(
            allowed=rem > 0,
            tier="tier3_ref",
            used_today=used_today,
            daily_limit=tier3_limit,
            remaining=rem,
            daily_limit_reached=(rem <= 0),
        )

    # Priority 3: Tier 2 (25 / day) — Deposited >= MIN_DEPOSIT_USD (VIP)
    if bool(user.is_vip) or user.tier == "vip":
        rem = max(0, tier2_limit - used_today)
        return QuotaCheckResult(
            allowed=rem > 0,
            tier="tier2_vip",
            used_today=used_today,
            daily_limit=tier2_limit,
            remaining=rem,
            daily_limit_reached=(rem <= 0),
        )

    # Priority 4: Tier 1 (15 / day) — Registered via bot link & verified Trader ID
    if bool(user.is_registered) or user.tier == "registered":
        rem = max(0, tier1_limit - used_today)
        return QuotaCheckResult(
            allowed=rem > 0,
            tier="tier1_reg",
            used_today=used_today,
            daily_limit=tier1_limit,
            remaining=rem,
            daily_limit_reached=(rem <= 0),
        )

    # Priority 5: Tier 0 (3 total free preview signals for unregistered users; never resets daily)
    total_used = max(0, int(user.total_signals_received or 0))
    rem_trial = max(0, trial_total - total_used)
    return QuotaCheckResult(
        allowed=rem_trial > 0,
        tier="tier0_trial",
        used_today=min(trial_total, total_used),
        daily_limit=trial_total,
        remaining=rem_trial,
        free_trials_left=rem_trial,
        requires_registration=(rem_trial <= 0),
    )


async def get_user_by_tg_id(session: AsyncSession, telegram_id: int) -> User | None:
    """Fetch a user by Telegram ID."""
    stmt = select(User).where(User.telegram_id == telegram_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_user_by_trader_id(session: AsyncSession, trader_id: str) -> User | None:
    """Fetch a user by Pocket Option Trader ID."""
    stmt = select(User).where(User.pocket_option_id == trader_id.strip())
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_or_create_user(
    session: AsyncSession,
    telegram_id: int,
    username: str | None = None,
    first_name: str | None = None,
    default_language: str = "en",
    referred_by_tg_id: int | None = None,
    free_trials_count: int = 3,
) -> tuple[User, bool]:
    """Retrieve existing user or create a new one, storing `invited_by` on first creation only."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is not None:
        changed = False
        if username != user.username:
            user.username = username
            changed = True
        if first_name != user.first_name:
            user.first_name = first_name
            changed = True
        if changed:
            user.updated_at = utcnow()
            await session.commit()
            await session.refresh(user)
        return user, False

    ref_id = referred_by_tg_id if (referred_by_tg_id and referred_by_tg_id != telegram_id) else None
    user = User(
        telegram_id=telegram_id,
        username=username,
        first_name=first_name,
        language=default_language,
        has_selected_lang=False,
        free_trials_left=free_trials_count,
        auto_alerts_enabled=True,
        selected_pair="EUR/USD",
        invited_by=ref_id,
        referred_by_tg_id=ref_id,
        last_reset_date=utcnow().strftime("%Y-%m-%d"),
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user, True


async def update_user_language(
    session: AsyncSession,
    telegram_id: int,
    language: str,
    *,
    mark_selected: bool = True,
) -> User | None:
    """Update a user's UI language preference and record mandatory language selection."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.language = language
    if mark_selected:
        user.has_selected_lang = True
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def update_user_expiry(session: AsyncSession, telegram_id: int, expiry_sec: int) -> User | None:
    """Persist user's preferred expiry duration (30, 60, 180, or 300 seconds)."""
    valid_sec = expiry_sec if expiry_sec in {30, 60, 180, 300} else 60
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.selected_expiry_sec = valid_sec
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def update_user_selected_pair(
    session: AsyncSession, telegram_id: int, pair: str
) -> User | None:
    """Persist user's currently selected default trading pair."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.selected_pair = pair
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def set_user_alerts_enabled(
    session: AsyncSession, telegram_id: int, enabled: bool
) -> None:
    """Explicitly enable or mute notifications without triggering `updated_at` onupdate."""
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(auto_alerts_enabled=bool(enabled))
    )
    await session.commit()


async def toggle_user_auto_alerts(session: AsyncSession, telegram_id: int) -> bool | None:
    """Toggle alert notifications setting and return new state."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.auto_alerts_enabled = not user.auto_alerts_enabled
    user.updated_at = utcnow()
    await session.commit()
    return user.auto_alerts_enabled


async def bind_trader_id(
    session: AsyncSession,
    telegram_id: int,
    trader_id: str,
    vip_min_deposit_usd: float,
    free_trials_count: int = 5,
) -> tuple[str, User | None]:
    """Bind a Pocket Option Trader ID with strict 1-to-1 anti-theft verification.

    Returns a tuple `(status, user)` where `status` is one of:
    - "verified_vip": valid affiliate Trader ID + total deposits >= MIN_DEPOSIT_USD
    - "verified_registered": valid affiliate Trader ID + grants free test signals
    - "already_taken": Rule A — Trader ID already linked to another Telegram account
    - "not_registered_via_link": Rule B — Trader ID does not exist in AffiliatePostback log
    - "wrong_referral_owner": Rule B — Trader ID recorded under a different user's click_id
    - "user_not_found": Telegram user record does not exist
    """
    clean_id = trader_id.strip()
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return "user_not_found", None

    # Rule A: Strict 1-to-1 uniqueness — never allow claiming another user's Trader ID
    existing_owner = await get_user_by_trader_id(session, clean_id)
    if existing_owner is not None and existing_owner.telegram_id != telegram_id:
        return "already_taken", None

    stmt = select(AffiliatePostback).where(AffiliatePostback.trader_id == clean_id)
    result = await session.execute(stmt)
    postbacks = list(result.scalars().all())

    # Rule B1: Trader ID MUST exist in our partner Postback log
    if not postbacks:
        return "not_registered_via_link", None

    # Rule B2: Check ownership of recorded click_id and matched_user_id
    for pb in postbacks:
        if pb.matched_user_id is not None and pb.matched_user_id != user.id:
            return "already_taken", None
        if pb.click_id and pb.click_id.strip() != "" and pb.click_id.strip() != str(telegram_id):
            return "wrong_referral_owner", None

    # Rule C: Bind Trader ID, grant free trials if newly registered, and sum logged deposits
    was_registered = user.is_registered
    user.pocket_option_id = clean_id

    total_dep = 0.0
    for pb in postbacks:
        pb.matched_user_id = user.id
        pb.processed = True
        ev = pb.event_type.lower()
        if ev in {"ftd", "dep", "deposit"} and pb.amount_usd > 0:
            total_dep += pb.amount_usd

    if total_dep > user.total_deposit_usd:
        user.total_deposit_usd = total_dep

    user.is_registered = True
    if not was_registered:
        user.daily_signals_used = 0
        user.last_reset_date = utcnow().strftime("%Y-%m-%d")
        if user.tier == "unverified":
            user.tier = "registered"

    if user.total_deposit_usd >= vip_min_deposit_usd:
        user.is_vip = True
        user.tier = "vip"
        status = "verified_vip"
    else:
        status = "verified_registered"

    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return status, user


async def process_affiliate_postback(
    session: AsyncSession,
    *,
    trader_id: str,
    event_type: str,
    amount_usd: float,
    currency: str,
    country: str | None,
    click_id: str | None,
    raw_payload: dict[str, object],
    vip_min_deposit_usd: float,
    free_trials_count: int = 3,
) -> tuple[AffiliatePostback, User | None, bool, bool]:
    """Record an affiliate postback and auto-upgrade matching user account when eligible.

    If `click_id` is absent (e.g., subsequent `dep`/`ftd`), resolves owner by `pocket_option_id`.
    Returns `(postback, matched_user, newly_registered, newly_vip)`.
    """
    clean_trader_id = trader_id.strip()
    clean_event = event_type.strip().lower()
    clean_click_id = click_id.strip() if click_id and click_id.strip() else None

    user = await get_user_by_trader_id(session, clean_trader_id)
    if user is None and clean_click_id and clean_click_id.isdigit():
        candidate = await get_user_by_tg_id(session, int(clean_click_id))
        if candidate is not None and (
            candidate.pocket_option_id is None or candidate.pocket_option_id == clean_trader_id
        ):
            candidate.pocket_option_id = clean_trader_id
            user = candidate

    postback = AffiliatePostback(
        click_id=clean_click_id,
        trader_id=clean_trader_id,
        event_type=clean_event,
        amount_usd=max(0.0, float(amount_usd)),
        currency=(currency or "USD").upper()[:16],
        country=country[:16] if country else None,
        raw_payload=json.dumps(raw_payload, default=str),
        matched_user_id=user.id if user is not None else None,
        processed=user is not None,
    )
    session.add(postback)

    newly_registered = False
    newly_vip = False

    if user is not None:
        was_registered = user.is_registered
        was_vip = user.is_vip

        if clean_event in {"reg", "registration", "conf", "verified", "ftd", "dep", "deposit"}:
            user.is_registered = True
            if not was_registered:
                user.daily_signals_used = 0
                user.last_reset_date = utcnow().strftime("%Y-%m-%d")
            if user.tier == "unverified":
                user.tier = "registered"

        if clean_event in {"ftd", "dep", "deposit"} and amount_usd > 0:
            user.total_deposit_usd += float(amount_usd)

        if user.total_deposit_usd >= vip_min_deposit_usd:
            user.is_registered = True
            user.is_vip = True
            user.tier = "vip"

        newly_registered = (not was_registered) and user.is_registered
        newly_vip = (not was_vip) and user.is_vip
        user.updated_at = utcnow()

    await session.commit()
    await session.refresh(postback)
    if user is not None:
        await session.refresh(user)
    return postback, user, newly_registered, newly_vip


async def process_referral_qualification(
    session: AsyncSession,
    friend: User,
    *,
    min_deposit_usd: float,
) -> tuple[User | None, bool, bool]:
    """Anti-cheat referral qualification triggered ONLY after friend's Pocket Option ID is verified.

    Returns `(inviter_user, reg_credited_now, dep_credited_now)`.
    """
    inviter_tg_id = friend.invited_by or friend.referred_by_tg_id
    if not inviter_tg_id or inviter_tg_id == friend.telegram_id:
        return None, False, False

    if not friend.is_registered or not friend.pocket_option_id:
        return None, False, False

    inviter = await get_user_by_tg_id(session, inviter_tg_id)
    if inviter is None:
        return None, False, False

    # Verify PostbackLog proof linking friend's Telegram click_id and unclaimed/own trader_id
    pb_stmt = select(AffiliatePostback).where(
        AffiliatePostback.trader_id == friend.pocket_option_id
    )
    postbacks = list((await session.execute(pb_stmt)).scalars().all())
    valid_postback_proof = any(
        (pb.matched_user_id in {None, friend.id})
        and (not pb.click_id or pb.click_id.strip() == str(friend.telegram_id))
        for pb in postbacks
    )
    if not valid_postback_proof:
        return None, False, False

    reg_credited_now = False
    dep_credited_now = False

    if not friend.referral_credited:
        friend.referral_credited = True
        inviter.qualified_referrals += 1
        inviter.updated_at = utcnow()
        reg_credited_now = True

    if friend.referral_credited and friend.total_deposit_usd >= min_deposit_usd:
        if not inviter.has_depositing_referral:
            inviter.has_depositing_referral = True
            inviter.updated_at = utcnow()
            dep_credited_now = True

    if reg_credited_now or dep_credited_now:
        await session.commit()
        await session.refresh(inviter)
        await session.refresh(friend)

    return inviter, reg_credited_now, dep_credited_now


async def check_and_consume_quota(
    session: AsyncSession,
    telegram_id: int,
    *,
    unverified_limit: int = 3,
    free_limit: int = 15,
    vip_limit: int = 25,
    tier3_limit: int = 50,
    global_unlimited: bool = False,
    consume: bool = True,
) -> QuotaCheckResult:
    """Check UTC-resetting 5-tier quota and decrement only when a real signal is delivered."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        if global_unlimited:
            return QuotaCheckResult(
                allowed=True,
                tier="unlimited",
                used_today=0,
                daily_limit=0,
                remaining=999999,
                is_unlimited=True,
                free_trials_left=unverified_limit,
            )
        return QuotaCheckResult(
            allowed=False,
            tier="tier0_trial",
            used_today=0,
            daily_limit=unverified_limit,
            remaining=0,
            free_trials_left=0,
            requires_registration=True,
        )

    quota = get_user_signal_quota(
        user,
        trial_total=unverified_limit,
        tier1_limit=free_limit,
        tier2_limit=vip_limit,
        tier3_limit=tier3_limit,
        global_unlimited=global_unlimited,
    )

    if quota.allowed and consume:
        user.daily_signals_used += 1
        user.total_signals_received += 1
        user.last_signal_date = utcnow().date()
        user.updated_at = utcnow()
        if not user.is_registered and not global_unlimited:
            user.free_trials_left = max(0, unverified_limit - int(user.total_signals_received))
        updated_quota = get_user_signal_quota(
            user,
            trial_total=unverified_limit,
            tier1_limit=free_limit,
            tier2_limit=vip_limit,
            tier3_limit=tier3_limit,
            global_unlimited=global_unlimited,
        )
        # Preserve allowed=True for the request that just consumed the final unit
        updated_quota.allowed = True
        quota = updated_quota

    await session.commit()
    return quota


async def create_signal(
    session: AsyncSession,
    *,
    user_id: int,
    pair: str,
    direction: str,
    timeframe: str,
    expiry_minutes: int | None = None,
    expiry_seconds: int | None = None,
    confluence_score: int,
    entry_price: float,
    session_name: str,
    factors_summary: dict[str, object],
    telegram_message_id: int | None = None,
) -> Signal:
    """Persist an issued signal with exact UTC expiry timestamp (supports 30s, 60s, 180s, 300s)."""
    now = utcnow()
    if expiry_seconds is not None:
        exp_sec = int(expiry_seconds)
        exp_min = expiry_minutes if expiry_minutes is not None else max(1, (exp_sec + 59) // 60)
    else:
        exp_min = int(expiry_minutes or 3)
        exp_sec = exp_min * 60

    signal = Signal(
        user_id=user_id,
        pair=pair,
        direction=direction,
        timeframe=timeframe,
        expiry_minutes=exp_min,
        expiry_seconds=exp_sec,
        confluence_score=confluence_score,
        entry_price=entry_price,
        status="PENDING",
        session_name=session_name,
        factors_summary=json.dumps(factors_summary, default=str),
        telegram_message_id=telegram_message_id,
        created_at=now,
        expires_at=now + timedelta(seconds=exp_sec),
    )
    session.add(signal)
    await session.commit()
    await session.refresh(signal)
    return signal


async def get_pending_expired_signals(
    session: AsyncSession,
    as_of: datetime | None = None,
    limit: int = 100,
) -> list[tuple[Signal, User]]:
    """Fetch signals that are still PENDING past their expiry time along with owning users."""
    cutoff = as_of or utcnow()
    stmt = (
        select(Signal, User)
        .join(User, Signal.user_id == User.id)
        .where(Signal.status == "PENDING", Signal.expires_at <= cutoff)
        .order_by(Signal.expires_at.asc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [(row[0], row[1]) for row in result.all()]


async def settle_signal(
    session: AsyncSession,
    signal_id: int,
    *,
    close_price: float | None,
    status: str,
) -> Signal | None:
    """Settle a pending signal outcome and update user's win/loss counters."""
    stmt = select(Signal).where(Signal.id == signal_id)
    result = await session.execute(stmt)
    signal = result.scalar_one_or_none()
    if signal is None or signal.status != "PENDING":
        return signal

    signal.close_price = close_price
    signal.status = status
    signal.settled_at = utcnow()

    user_stmt = select(User).where(User.id == signal.user_id)
    user_res = await session.execute(user_stmt)
    user = user_res.scalar_one_or_none()
    if user is not None:
        if status == "WIN":
            user.wins_count += 1
        elif status == "LOSS":
            user.losses_count += 1
        user.updated_at = utcnow()

    await session.commit()
    await session.refresh(signal)
    return signal


async def record_signal_feedback(
    session: AsyncSession,
    *,
    signal_id: int,
    telegram_id: int,
    feedback: str,
) -> Signal | None:
    """Persist user's self-reported trade feedback ('WIN' or 'LOSS') on their own signal."""
    stmt = (
        select(Signal)
        .join(User, Signal.user_id == User.id)
        .where(Signal.id == signal_id, User.telegram_id == telegram_id)
    )
    result = await session.execute(stmt)
    signal = result.scalar_one_or_none()
    if signal is None:
        return None
    signal.user_feedback = feedback.upper().strip()[:16]
    await session.commit()
    await session.refresh(signal)
    return signal


async def get_user_recent_signals(
    session: AsyncSession, user_id: int, limit: int = 10
) -> list[Signal]:
    """Return a user's most recent signals."""
    stmt = (
        select(Signal)
        .where(Signal.user_id == user_id)
        .order_by(Signal.created_at.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_global_signal_stats(session: AsyncSession) -> dict[str, object]:
    """Compute overall bot signal performance metrics across settled signals."""
    total_stmt = select(func.count(Signal.id))
    wins_stmt = select(func.count(Signal.id)).where(Signal.status == "WIN")
    losses_stmt = select(func.count(Signal.id)).where(Signal.status == "LOSS")
    ties_stmt = select(func.count(Signal.id)).where(Signal.status == "TIE")
    pending_stmt = select(func.count(Signal.id)).where(Signal.status == "PENDING")

    since_24h = utcnow() - timedelta(hours=24)
    day_wins_stmt = select(func.count(Signal.id)).where(
        Signal.status == "WIN", Signal.created_at >= since_24h
    )
    day_losses_stmt = select(func.count(Signal.id)).where(
        Signal.status == "LOSS", Signal.created_at >= since_24h
    )

    total = int((await session.execute(total_stmt)).scalar() or 0)
    wins = int((await session.execute(wins_stmt)).scalar() or 0)
    losses = int((await session.execute(losses_stmt)).scalar() or 0)
    ties = int((await session.execute(ties_stmt)).scalar() or 0)
    pending = int((await session.execute(pending_stmt)).scalar() or 0)
    day_wins = int((await session.execute(day_wins_stmt)).scalar() or 0)
    day_losses = int((await session.execute(day_losses_stmt)).scalar() or 0)

    decided = wins + losses
    winrate = round((wins / decided) * 100.0, 1) if decided > 0 else 0.0
    day_decided = day_wins + day_losses
    day_winrate = round((day_wins / day_decided) * 100.0, 1) if day_decided > 0 else 0.0

    # Top pair winrates
    pair_stmt = (
        select(Signal.pair, Signal.status, func.count(Signal.id))
        .where(Signal.status.in_(["WIN", "LOSS"]))
        .group_by(Signal.pair, Signal.status)
    )
    pair_rows = (await session.execute(pair_stmt)).all()
    pair_agg: dict[str, dict[str, int]] = {}
    for pair, status, count in pair_rows:
        bucket = pair_agg.setdefault(pair, {"WIN": 0, "LOSS": 0})
        bucket[status] = int(count)

    top_pairs = []
    for pair, counts in pair_agg.items():
        w, l = counts["WIN"], counts["LOSS"]
        d = w + l
        if d > 0:
            top_pairs.append({"pair": pair, "wins": w, "losses": l, "winrate": round(w / d * 100.0, 1)})
    top_pairs.sort(key=lambda x: (x["winrate"], x["wins"]), reverse=True)

    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "pending": pending,
        "winrate": winrate,
        "day_wins": day_wins,
        "day_losses": day_losses,
        "day_winrate": day_winrate,
        "top_pairs": top_pairs[:5],
    }


async def get_admin_dashboard_stats(session: AsyncSession) -> dict[str, object]:
    """Return user, affiliate revenue, and signal analytics for the admin panel."""
    total_users = int((await session.execute(select(func.count(User.id)))).scalar() or 0)
    registered_users = int(
        (await session.execute(select(func.count(User.id)).where(User.is_registered.is_(True)))).scalar()
        or 0
    )
    vip_users = int(
        (await session.execute(select(func.count(User.id)).where(User.is_vip.is_(True)))).scalar() or 0
    )
    banned_users = int(
        (await session.execute(select(func.count(User.id)).where(User.is_banned.is_(True)))).scalar()
        or 0
    )
    total_deposits = float(
        (await session.execute(select(func.coalesce(func.sum(User.total_deposit_usd), 0.0)))).scalar()
        or 0.0
    )
    postbacks_count = int(
        (await session.execute(select(func.count(AffiliatePostback.id)))).scalar() or 0
    )
    signal_stats = await get_global_signal_stats(session)

    return {
        "total_users": total_users,
        "registered_users": registered_users,
        "vip_users": vip_users,
        "banned_users": banned_users,
        "total_deposits_usd": round(total_deposits, 2),
        "postbacks_count": postbacks_count,
        "signals": signal_stats,
    }


async def set_user_tier(
    session: AsyncSession, telegram_id: int, tier: str, free_trials_count: int = 3
) -> User | None:
    """Manually set user tier ('unlimited', 'vip', 'registered', 'unverified') by admin."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    clean_tier = tier.lower().strip()
    if clean_tier == "unlimited":
        user.tier = "vip"
        user.is_registered = True
        user.is_vip = True
        user.is_admin_unlimited = True
    elif clean_tier == "vip":
        user.tier = "vip"
        user.is_registered = True
        user.is_vip = True
        user.is_admin_unlimited = False
    elif clean_tier == "registered":
        user.tier = "registered"
        user.is_registered = True
        user.is_vip = False
        user.is_admin_unlimited = False
    else:
        user.tier = "unverified"
        user.is_registered = False
        user.is_vip = False
        user.is_admin_unlimited = False
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def set_admin_unlimited(
    session: AsyncSession, telegram_id: int, unlimited: bool = True
) -> User | None:
    """Grant or revoke `is_admin_unlimited` via `/grant_vip`."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.is_admin_unlimited = bool(unlimited)
    if unlimited:
        user.is_vip = True
        user.is_registered = True
        user.tier = "vip"
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def set_user_ban(session: AsyncSession, telegram_id: int, is_banned: bool) -> User | None:
    """Ban or unban a user."""
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    user.is_banned = is_banned
    user.updated_at = utcnow()
    await session.commit()
    await session.refresh(user)
    return user


async def get_all_active_user_tg_ids(session: AsyncSession) -> list[int]:
    """Return Telegram IDs of all non-banned users for broadcasts."""
    stmt = select(User.telegram_id).where(User.is_banned.is_(False))
    result = await session.execute(stmt)
    return [int(row[0]) for row in result.all()]


async def get_vip_auto_alert_tg_ids(session: AsyncSession) -> list[tuple[int, str]]:
    """Return `(telegram_id, language)` for VIP users who opted into auto signal alerts."""
    stmt = select(User.telegram_id, User.language).where(
        User.is_vip.is_(True),
        User.is_banned.is_(False),
        User.auto_alerts_enabled.is_(True),
    )
    result = await session.execute(stmt)
    return [(int(row[0]), str(row[1])) for row in result.all()]


async def get_alert_eligible_users(
    session: AsyncSession, cooldown_hours: int = 3
) -> list[User]:
    """Return non-banned opted-in registered/VIP users outside the 3-hour alert cooldown."""
    cutoff = utcnow() - timedelta(hours=cooldown_hours)
    stmt = select(User).where(
        User.is_banned.is_(False),
        User.auto_alerts_enabled.is_(True),
        (User.is_vip.is_(True)) | (User.is_registered.is_(True)),
        (User.last_alert_sent_at.is_(None)) | (User.last_alert_sent_at <= cutoff),
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def mark_user_alert_sent(session: AsyncSession, telegram_id: int) -> None:
    """Stamp `last_alert_sent_at` cleanly without triggering `updated_at` onupdate."""
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(last_alert_sent_at=utcnow())
    )
    await session.commit()


async def get_users_for_reg_reminder(
    session: AsyncSession, older_than_hours: int = 6
) -> list[User]:
    """Return users who selected a language >=6h ago but never registered via affiliate link."""
    cutoff = utcnow() - timedelta(hours=older_than_hours)
    stmt = select(User).where(
        User.is_banned.is_(False),
        User.auto_alerts_enabled.is_(True),
        User.has_selected_lang.is_(True),
        User.is_registered.is_(False),
        User.is_vip.is_(False),
        User.reg_reminder_sent.is_(False),
        User.created_at <= cutoff,
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def mark_reg_reminder_sent(session: AsyncSession, telegram_id: int) -> None:
    """Mark one-time 6h registration reminder as sent without disturbing `updated_at`."""
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(reg_reminder_sent=True)
    )
    await session.commit()


async def get_users_for_dep_reminder(
    session: AsyncSession, older_than_hours: int = 12
) -> list[User]:
    """Return non-VIP registered/trial-exhausted users eligible for one-time 12h deposit reminder."""
    cutoff = utcnow() - timedelta(hours=older_than_hours)
    stmt = select(User).where(
        User.is_banned.is_(False),
        User.auto_alerts_enabled.is_(True),
        User.is_vip.is_(False),
        User.dep_reminder_sent.is_(False),
        (User.is_registered.is_(True)) | (User.free_trials_left <= 0),
        User.updated_at <= cutoff,
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def mark_dep_reminder_sent(session: AsyncSession, telegram_id: int) -> None:
    """Mark one-time 12h deposit reminder as sent without disturbing `updated_at`."""
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(dep_reminder_sent=True)
    )
    await session.commit()


async def get_market_alert_recipients(
    session: AsyncSession,
    *,
    cooldown_hours: int = 5,
    max_daily: int = 2,
    now_utc: datetime | None = None,
) -> list[User]:
    """Return opted-in non-banned users eligible for a Smart Stable Market alert."""
    now = now_utc or utcnow()
    cutoff = now - timedelta(hours=cooldown_hours)
    today_str = now.strftime("%Y-%m-%d")

    stmt = select(User).where(
        User.is_banned.is_(False),
        User.auto_alerts_enabled.is_(True),
        User.has_selected_lang.is_(True),
        (User.last_market_alert_at.is_(None)) | (User.last_market_alert_at <= cutoff),
    )
    candidates = list((await session.execute(stmt)).scalars().all())
    eligible: list[User] = []
    for u in candidates:
        daily_cnt = int(u.daily_market_alerts_count) if u.last_market_alert_date == today_str else 0
        if daily_cnt < max_daily:
            eligible.append(u)
    return eligible


async def mark_market_alert_sent(
    session: AsyncSession,
    telegram_id: int,
    now_utc: datetime | None = None,
) -> None:
    """Record Smart Market alert delivery with automatic UTC daily counter reset."""
    now = now_utc or utcnow()
    today_str = now.strftime("%Y-%m-%d")
    user = await get_user_by_tg_id(session, telegram_id)
    if user is None:
        return None
    prev_cnt = int(user.daily_market_alerts_count) if user.last_market_alert_date == today_str else 0
    await session.execute(
        update(User)
        .where(User.telegram_id == telegram_id)
        .values(
            last_market_alert_at=now,
            last_market_alert_date=today_str,
            daily_market_alerts_count=prev_cnt + 1,
        )
    )
    await session.commit()


async def get_bot_setting(session: AsyncSession, key: str, default: str = "") -> str:
    """Fetch a persistent operational setting value."""
    stmt = select(BotSetting).where(BotSetting.key == key)
    result = await session.execute(stmt)
    setting = result.scalar_one_or_none()
    return setting.value if setting is not None else default


async def set_bot_setting(session: AsyncSession, key: str, value: str) -> None:
    """Upsert a persistent operational setting value."""
    stmt = select(BotSetting).where(BotSetting.key == key)
    result = await session.execute(stmt)
    setting = result.scalar_one_or_none()
    if setting is None:
        setting = BotSetting(key=key, value=value)
        session.add(setting)
    else:
        setting.value = value
        setting.updated_at = utcnow()
    await session.commit()
