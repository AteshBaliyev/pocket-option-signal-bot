"""Centralized configuration and trading pair definitions for the Institutional Signal Engine."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


@dataclass(frozen=True, slots=True)
class PairSpec:
    """Specification mapping a trading symbol to live market data providers."""

    symbol: str
    asset_class: str  # "forex", "commodity", "crypto"
    base_currency: str
    quote_currency: str
    yahoo_symbol: str
    twelvedata_symbol: str
    binance_symbol: str | None
    price_decimals: int
    preferred_sessions: tuple[str, ...]


def _crypto_pair(base: str, decimals: int) -> PairSpec:
    symbol = f"{base}/USDT"
    return PairSpec(
        symbol=symbol,
        asset_class="crypto",
        base_currency=base,
        quote_currency="USD",
        yahoo_symbol=f"{base}-USD",
        twelvedata_symbol=f"{base}/USD",
        binance_symbol=f"{base}USDT",
        price_decimals=decimals,
        preferred_sessions=("London", "New York", "Tokyo", "Sydney"),
    )


CRYPTO_PAIR_SPECS: list[PairSpec] = [
    _crypto_pair("BTC", 2),
    _crypto_pair("ETH", 2),
    _crypto_pair("SOL", 3),
    _crypto_pair("XRP", 4),
    _crypto_pair("BNB", 2),
    _crypto_pair("DOGE", 5),
    _crypto_pair("ADA", 4),
    _crypto_pair("AVAX", 3),
    _crypto_pair("LINK", 3),
    _crypto_pair("DOT", 3),
    _crypto_pair("SUI", 4),
    _crypto_pair("BCH", 2),
    _crypto_pair("LTC", 2),
    _crypto_pair("TRX", 5),
    _crypto_pair("NEAR", 4),
    _crypto_pair("APT", 3),
    _crypto_pair("OP", 4),
    _crypto_pair("ARB", 4),
    _crypto_pair("ATOM", 3),
    _crypto_pair("UNI", 3),
    # Extended Pocket Option Live Crypto Roster (16 high-liquidity pairs -> 36 total)
    _crypto_pair("DASH", 2),
    _crypto_pair("ETC", 2),
    _crypto_pair("XLM", 4),
    _crypto_pair("ZEC", 2),
    _crypto_pair("AAVE", 2),
    _crypto_pair("PEPE", 8),
    _crypto_pair("SHIB", 8),
    _crypto_pair("POL", 5),
    _crypto_pair("ALGO", 4),
    _crypto_pair("HBAR", 5),
    _crypto_pair("FIL", 4),
    _crypto_pair("INJ", 3),
    _crypto_pair("ICP", 3),
    _crypto_pair("FET", 4),
    _crypto_pair("TAO", 2),
    _crypto_pair("ENA", 4),
]

FOREX_AND_COMMODITY_SPECS: list[PairSpec] = [
    PairSpec(
        symbol="EUR/USD",
        asset_class="forex",
        base_currency="EUR",
        quote_currency="USD",
        yahoo_symbol="EURUSD=X",
        twelvedata_symbol="EUR/USD",
        binance_symbol=None,
        price_decimals=5,
        preferred_sessions=("London", "New York"),
    ),
    PairSpec(
        symbol="GBP/USD",
        asset_class="forex",
        base_currency="GBP",
        quote_currency="USD",
        yahoo_symbol="GBPUSD=X",
        twelvedata_symbol="GBP/USD",
        binance_symbol=None,
        price_decimals=5,
        preferred_sessions=("London", "New York"),
    ),
    PairSpec(
        symbol="USD/JPY",
        asset_class="forex",
        base_currency="USD",
        quote_currency="JPY",
        yahoo_symbol="USDJPY=X",
        twelvedata_symbol="USD/JPY",
        binance_symbol=None,
        price_decimals=3,
        preferred_sessions=("Tokyo", "London", "New York"),
    ),
    PairSpec(
        symbol="XAU/USD",
        asset_class="commodity",
        base_currency="XAU",
        quote_currency="USD",
        yahoo_symbol="GC=F",
        twelvedata_symbol="XAU/USD",
        binance_symbol=None,
        price_decimals=2,
        preferred_sessions=("London", "New York"),
    ),
    PairSpec(
        symbol="AUD/USD",
        asset_class="forex",
        base_currency="AUD",
        quote_currency="USD",
        yahoo_symbol="AUDUSD=X",
        twelvedata_symbol="AUD/USD",
        binance_symbol=None,
        price_decimals=5,
        preferred_sessions=("Sydney", "Tokyo", "New York"),
    ),
    PairSpec(
        symbol="USD/CAD",
        asset_class="forex",
        base_currency="USD",
        quote_currency="CAD",
        yahoo_symbol="USDCAD=X",
        twelvedata_symbol="USD/CAD",
        binance_symbol=None,
        price_decimals=5,
        preferred_sessions=("New York", "London"),
    ),
    PairSpec(
        symbol="EUR/GBP",
        asset_class="forex",
        base_currency="EUR",
        quote_currency="GBP",
        yahoo_symbol="EURGBP=X",
        twelvedata_symbol="EUR/GBP",
        binance_symbol=None,
        price_decimals=5,
        preferred_sessions=("London",),
    ),
    PairSpec(
        symbol="EUR/JPY",
        asset_class="forex",
        base_currency="EUR",
        quote_currency="JPY",
        yahoo_symbol="EURJPY=X",
        twelvedata_symbol="EUR/JPY",
        binance_symbol=None,
        price_decimals=3,
        preferred_sessions=("Tokyo", "London"),
    ),
    PairSpec(
        symbol="GBP/JPY",
        asset_class="forex",
        base_currency="GBP",
        quote_currency="JPY",
        yahoo_symbol="GBPJPY=X",
        twelvedata_symbol="GBP/JPY",
        binance_symbol=None,
        price_decimals=3,
        preferred_sessions=("Tokyo", "London"),
    ),
]

TRADING_PAIRS: dict[str, PairSpec] = {
    spec.symbol: spec for spec in (FOREX_AND_COMMODITY_SPECS + CRYPTO_PAIR_SPECS)
}

SUPPORTED_LANGUAGES: dict[str, tuple[str, str]] = {
    "az": ("Azərbaycan", "🇦🇿"),
    "en": ("English", "🇬🇧"),
    "tr": ("Türkçe", "🇹🇷"),
    "ru": ("Русский", "🇷🇺"),
    "es": ("Español", "🇪🇸"),
    "pt": ("Português", "🇵🇹"),
    "hi": ("हिन्दी", "🇮🇳"),
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Telegram Bot
    BOT_TOKEN: str = Field(default="", description="Telegram Bot API token from @BotFather")
    BOT_USERNAME: str = Field(default="TrendSignalAI_Bot", description="Telegram bot username without @")
    ADMIN_IDS: Annotated[list[int], NoDecode] = Field(
        default_factory=list,
        description="Comma-separated Telegram user IDs with admin access",
    )
    DEFAULT_LANGUAGE: str = Field(default="en")

    # Database (SQLite aiosqlite default; swap to postgresql+asyncpg://... for Postgres)
    DATABASE_URL: str = Field(default="sqlite+aiosqlite:///./bot_data.db")
    DB_ECHO: bool = Field(default=False)
    DB_POOL_SIZE: int = Field(default=10, ge=1, le=100)
    DB_MAX_OVERFLOW: int = Field(default=20, ge=0, le=100)

    # Pocket Option Affiliate & Tiers
    REFERRAL_BASE_URL: str = Field(
        default="https://u3.shortink.io/register?utm_campaign=880593&utm_source=affiliate&utm_medium=sr&a=xIxIgvu6tdlAge&al=1822151&ac=trendsignalbot&cid=999909&code=WELCOME50",
        validation_alias=AliasChoices("REFERRAL_BASE_URL", "POCKET_OPTION_REF_URL"),
    )
    REFERRAL_RU_URL: str = Field(
        default="https://po-ru4.click/register?utm_campaign=880593&utm_source=affiliate&utm_medium=sr&a=xIxIgvu6tdlAge&al=1822151&ac=trendsignalbot&cid=999909&code=WELCOME50"
    )
    PROMO_CODE: str = Field(default="WELCOME50")
    PROMO_MIN_DEPOSIT: float = Field(default=10.0, ge=1.0)
    DISPLAY_TIMEZONE: str = Field(default="")
    MIN_DEPOSIT_USD: float = Field(
        default=10.0,
        ge=1.0,
        validation_alias=AliasChoices("MIN_DEPOSIT_USD", "VIP_MIN_DEPOSIT_USD"),
    )
    FREE_TRIALS_COUNT: int = Field(default=3, ge=0, le=100)
    UNVERIFIED_DAILY_SIGNAL_LIMIT: int = Field(default=3, ge=0)
    FREE_DAILY_SIGNAL_LIMIT: int = Field(default=15, ge=1)
    VIP_DAILY_SIGNAL_LIMIT: int = Field(default=25, ge=1)
    REFERRAL_TIER3_DAILY_LIMIT: int = Field(default=50, ge=1)
    GLOBAL_UNLIMITED_MODE: bool = Field(
        default=True,
        description="Temporary toggle: True grants all users unlimited signals; set False to restore 5-tier limits.",
    )

    @property
    def POCKET_OPTION_REF_URL(self) -> str:
        """Backward-compatible alias for REFERRAL_BASE_URL."""
        return self.REFERRAL_BASE_URL

    def get_referral_url(self, lang: str | None = None) -> str:
        """Return localized affiliate URL (uses REFERRAL_RU_URL when language is Russian)."""
        if (lang or "").strip().lower() == "ru":
            return self.REFERRAL_RU_URL
        return self.REFERRAL_BASE_URL

    @property
    def VIP_MIN_DEPOSIT_USD(self) -> float:
        """Backward-compatible alias for MIN_DEPOSIT_USD."""
        return self.MIN_DEPOSIT_USD

    # FastAPI Postback Server
    POSTBACK_HOST: str = Field(default="0.0.0.0")
    POSTBACK_PORT: int = Field(default=8080, ge=1, le=65535)
    POSTBACK_SECRET: str = Field(default="change-this-to-a-strong-random-secret")

    # Market Data & Quantitative Engine
    TWELVE_DATA_API_KEY: str = Field(default="")
    ACTIVE_PAIRS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(TRADING_PAIRS.keys())
    )
    MIN_CONFLUENCE_SCORE: int = Field(default=66, ge=50, le=95)
    STRONG_SIGNAL_SCORE: int = Field(default=78, ge=60, le=98)
    MARKET_POLL_INTERVAL_SECONDS: int = Field(default=15, ge=10, le=300)
    ORDERBOOK_REFRESH_SECONDS: int = Field(default=15, ge=5, le=120)
    DATA_STALE_SECONDS: int = Field(default=150, ge=30, le=900)
    SIGNAL_COOLDOWN_SECONDS: int = Field(default=180, ge=30, le=3600)
    HTTP_TIMEOUT_SECONDS: float = Field(default=12.0, ge=3.0, le=60.0)

    # Economic News Filter
    ECONOMIC_CALENDAR_URL: str = Field(
        default="https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    )
    NEWS_POLL_INTERVAL_SECONDS: int = Field(default=900, ge=60, le=7200)
    NEWS_LOCK_BEFORE_MINUTES: int = Field(default=12, ge=0, le=120)
    NEWS_LOCK_AFTER_MINUTES: int = Field(default=12, ge=0, le=120)

    # Rate Limiting & Settlement
    USER_RATE_LIMIT_MAX_REQUESTS: int = Field(default=8, ge=2, le=60)
    USER_RATE_LIMIT_WINDOW_SECONDS: int = Field(default=10, ge=2, le=120)
    RESULT_TRACKER_INTERVAL_SECONDS: int = Field(default=5, ge=3, le=60)

    # Logging
    LOG_LEVEL: str = Field(default="INFO")

    @field_validator("ADMIN_IDS", mode="before")
    @classmethod
    def _parse_admin_ids(cls, value: object) -> list[int]:
        if value is None or value == "":
            return []
        if isinstance(value, int):
            return [value]
        if isinstance(value, (list, tuple, set)):
            return [int(v) for v in value]
        if isinstance(value, str):
            cleaned = value.strip().strip("[]")
            if not cleaned:
                return []
            return [int(item.strip()) for item in cleaned.split(",") if item.strip()]
        raise ValueError("ADMIN_IDS must be a list or comma-separated integers")

    @field_validator("ACTIVE_PAIRS", mode="before")
    @classmethod
    def _parse_active_pairs(cls, value: object) -> list[str]:
        if value is None or value == "":
            return list(TRADING_PAIRS.keys())
        if isinstance(value, (list, tuple)):
            pairs = [str(p).strip().upper() for p in value if str(p).strip()]
        elif isinstance(value, str):
            pairs = [p.strip().upper() for p in value.split(",") if p.strip()]
        else:
            raise ValueError("ACTIVE_PAIRS must be a list or comma-separated pair names")
        valid = [p for p in pairs if p in TRADING_PAIRS]
        return valid or list(TRADING_PAIRS.keys())

    @field_validator("DEFAULT_LANGUAGE")
    @classmethod
    def _validate_default_lang(cls, value: str) -> str:
        lang = value.strip().lower()
        return lang if lang in SUPPORTED_LANGUAGES else "en"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
