"""SQLAlchemy 2.x ORM models compatible with both SQLite (aiosqlite) and PostgreSQL (asyncpg)."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Return current UTC timezone-aware timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


class User(Base):
    """Telegram user account, Pocket Option affiliate status, and signal quota tracking."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, unique=True, index=True, nullable=False)
    username: Mapped[str | None] = mapped_column(String(64), nullable=True)
    first_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    language: Mapped[str] = mapped_column(String(8), default="en", nullable=False)

    pocket_option_id: Mapped[str | None] = mapped_column(
        String(64), unique=True, index=True, nullable=True
    )
    tier: Mapped[str] = mapped_column(
        String(16), default="unverified", nullable=False
    )  # "unverified" | "registered" | "vip"
    has_selected_lang: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_registered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_vip: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    total_deposit_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    free_trials_left: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    daily_signals_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_signal_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    last_reset_date: Mapped[str | None] = mapped_column(String(16), nullable=True)
    total_signals_received: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    wins_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    losses_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    is_admin_unlimited: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_banned: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auto_alerts_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    selected_expiry_sec: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    selected_pair: Mapped[str] = mapped_column(String(24), default="EUR/USD", nullable=False)
    reg_reminder_sent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    dep_reminder_sent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_alert_sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_market_alert_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    daily_market_alerts_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_market_alert_date: Mapped[str | None] = mapped_column(String(16), nullable=True)

    invited_by: Mapped[int | None] = mapped_column(BigInteger, index=True, nullable=True)
    referred_by_tg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    qualified_referrals: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    has_depositing_referral: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    referral_credited: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    signals: Mapped[list[Signal]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    postbacks: Mapped[list[AffiliatePostback]] = relationship(back_populates="matched_user")

    @property
    def pocket_trader_id(self) -> str | None:
        """Canonical alias for `pocket_option_id`."""
        return self.pocket_option_id

    @pocket_trader_id.setter
    def pocket_trader_id(self, value: str | None) -> None:
        self.pocket_option_id = value

    @property
    def alerts_enabled(self) -> bool:
        """Canonical alias for `auto_alerts_enabled`."""
        return self.auto_alerts_enabled

    @alerts_enabled.setter
    def alerts_enabled(self, value: bool) -> None:
        self.auto_alerts_enabled = bool(value)


class Signal(Base):
    """Issued quantitative trading signal with lifecycle tracking until expiry settlement."""

    __tablename__ = "signals"
    __table_args__ = (
        Index("ix_signals_status_expires_at", "status", "expires_at"),
        Index("ix_signals_user_created_at", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    pair: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    direction: Mapped[str] = mapped_column(String(8), nullable=False)  # "CALL" | "PUT"
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)  # "S30" | "1m" | "5m"
    expiry_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    expiry_seconds: Mapped[int] = mapped_column(Integer, default=180, nullable=False)
    confluence_score: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    close_price: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[str] = mapped_column(
        String(24), default="PENDING", index=True, nullable=False
    )  # "PENDING" | "WIN" | "LOSS" | "TIE" | "EXPIRED_NO_DATA"
    session_name: Mapped[str] = mapped_column(String(48), default="Global", nullable=False)
    factors_summary: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    user_feedback: Mapped[str | None] = mapped_column(String(16), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User] = relationship(back_populates="signals")


class AffiliatePostback(Base):
    """Audit log and reconciliation table for Pocket Option affiliate postback webhooks."""

    __tablename__ = "affiliate_postbacks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    click_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    trader_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(
        String(32), index=True, nullable=False
    )  # "reg" | "ftd" | "dep" | "conf" | "wdr"
    amount_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    currency: Mapped[str] = mapped_column(String(16), default="USD", nullable=False)
    country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    raw_payload: Mapped[str] = mapped_column(Text, default="{}", nullable=False)

    matched_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    processed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    matched_user: Mapped[User | None] = relationship(back_populates="postbacks")


PostbackLog = AffiliatePostback


class BotSetting(Base):
    """Persistent key-value operational settings managed by administrators."""

    __tablename__ = "bot_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
