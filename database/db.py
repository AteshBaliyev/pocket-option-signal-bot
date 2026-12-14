"""Async SQLAlchemy 2.x database engine and session lifecycle management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config import Settings
from database.models import Base


class DatabaseManager:
    """Manages async SQLAlchemy engine, schema initialization, and sessions."""

    def __init__(self, settings: Settings) -> None:
        self.database_url = settings.DATABASE_URL
        self.is_sqlite = self.database_url.startswith("sqlite")

        engine_kwargs: dict[str, object] = {
            "echo": settings.DB_ECHO,
            "future": True,
        }
        if self.is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        else:
            engine_kwargs["pool_size"] = settings.DB_POOL_SIZE
            engine_kwargs["max_overflow"] = settings.DB_MAX_OVERFLOW
            engine_kwargs["pool_pre_ping"] = True

        self.engine: AsyncEngine = create_async_engine(self.database_url, **engine_kwargs)

        if self.is_sqlite:
            @event.listens_for(self.engine.sync_engine, "connect")
            def _configure_sqlite_pragmas(dbapi_connection: object, _record: object) -> None:
                cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA busy_timeout=15000;")
                cursor.close()

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    async def init_db(self) -> None:
        """Create database tables and apply safe additive column and index migrations."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            if self.is_sqlite:
                res_u = await conn.exec_driver_sql("PRAGMA table_info(users)")
                u_cols = {row[1] for row in res_u.fetchall()}
                user_migrations = {
                    "selected_expiry_sec": "INTEGER NOT NULL DEFAULT 60",
                    "has_selected_lang": "BOOLEAN NOT NULL DEFAULT 0",
                    "free_trials_left": "INTEGER NOT NULL DEFAULT 3",
                    "selected_pair": "VARCHAR(24) NOT NULL DEFAULT 'EUR/USD'",
                    "reg_reminder_sent": "BOOLEAN NOT NULL DEFAULT 0",
                    "dep_reminder_sent": "BOOLEAN NOT NULL DEFAULT 0",
                    "last_alert_sent_at": "DATETIME",
                    "invited_by": "BIGINT",
                    "qualified_referrals": "INTEGER NOT NULL DEFAULT 0",
                    "has_depositing_referral": "BOOLEAN NOT NULL DEFAULT 0",
                    "referral_credited": "BOOLEAN NOT NULL DEFAULT 0",
                    "last_reset_date": "VARCHAR(16)",
                    "is_admin_unlimited": "BOOLEAN NOT NULL DEFAULT 0",
                    "last_market_alert_at": "DATETIME",
                    "daily_market_alerts_count": "INTEGER NOT NULL DEFAULT 0",
                    "last_market_alert_date": "VARCHAR(16)",
                }
                for col_name, col_ddl in user_migrations.items():
                    if col_name not in u_cols:
                        await conn.exec_driver_sql(
                            f"ALTER TABLE users ADD COLUMN {col_name} {col_ddl}"
                        )

                await conn.exec_driver_sql(
                    "CREATE INDEX IF NOT EXISTS ix_users_invited_by ON users (invited_by)"
                )
                # Enforce strict 1-to-1 uniqueness on Pocket Option Trader ID even on legacy tables
                await conn.exec_driver_sql(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_users_pocket_trader_id "
                    "ON users (pocket_option_id) WHERE pocket_option_id IS NOT NULL"
                )

                res_s = await conn.exec_driver_sql("PRAGMA table_info(signals)")
                s_cols = {row[1] for row in res_s.fetchall()}
                if "user_feedback" not in s_cols:
                    await conn.exec_driver_sql("ALTER TABLE signals ADD COLUMN user_feedback VARCHAR(16)")
                if "expiry_seconds" not in s_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE signals ADD COLUMN expiry_seconds INTEGER NOT NULL DEFAULT 180"
                    )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a managed AsyncSession with automatic rollback on failure."""
        async with self.session_factory() as db_session:
            try:
                yield db_session
            except Exception:
                await db_session.rollback()
                raise

    async def close(self) -> None:
        """Dispose connection pool and close database connections."""
        await self.engine.dispose()


def create_db_manager(settings: Settings) -> DatabaseManager:
    """Factory function returning a configured DatabaseManager."""
    return DatabaseManager(settings)
