"""Global trading session liquidity manager and weekend/rollover market filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from config import PairSpec


@dataclass(frozen=True, slots=True)
class SessionAssessment:
    """Market session status and liquidity adjustment for a trading pair."""

    is_market_open: bool
    is_rollover_danger: bool
    active_sessions: tuple[str, ...]
    primary_session_name: str
    is_peak_overlap: bool
    liquidity_grade: str  # "PEAK" | "HIGH" | "MEDIUM" | "LOW" | "CLOSED"
    score_bonus: int  # 0..7 pts contributed to quantitative confluence
    reason: str


def get_active_utc_sessions(now_utc: datetime | None = None) -> tuple[str, ...]:
    """Return active global FX trading sessions at a given UTC timestamp."""
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    hour = dt.hour
    active: list[str] = []

    # Sydney: 22:00 - 07:00 UTC
    if hour >= 22 or hour < 7:
        active.append("Sydney")
    # Tokyo: 00:00 - 09:00 UTC
    if 0 <= hour < 9:
        active.append("Tokyo")
    # London: 08:00 - 17:00 UTC
    if 8 <= hour < 17:
        active.append("London")
    # New York: 13:00 - 22:00 UTC
    if 13 <= hour < 22:
        active.append("New York")

    return tuple(active)


def is_fx_weekend_closed(now_utc: datetime | None = None) -> bool:
    """Return True when global spot FX and metals markets are closed for the weekend.

    FX closes Friday 22:00 UTC and reopens Sunday 22:00 UTC.
    """
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    weekday = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    if weekday == 4 and dt.hour >= 22:
        return True
    if weekday == 5:
        return True
    if weekday == 6 and dt.hour < 22:
        return True
    return False


def is_daily_rollover_window(now_utc: datetime | None = None) -> bool:
    """Return True during daily FX rollover spread widening (21:55 - 22:15 UTC)."""
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    minutes_of_day = dt.hour * 60 + dt.minute
    return (21 * 60 + 55) <= minutes_of_day <= (22 * 60 + 15)


class SessionManager:
    """Evaluates liquidity quality and tradability of pairs across UTC trading sessions."""

    def assess_pair(self, pair: PairSpec, now_utc: datetime | None = None) -> SessionAssessment:
        """Compute SessionAssessment for a PairSpec at the given UTC time."""
        dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        active = get_active_utc_sessions(dt)
        london_ny_overlap = "London" in active and "New York" in active
        tokyo_london_overlap = "Tokyo" in active and "London" in active
        is_overlap = london_ny_overlap or tokyo_london_overlap

        if pair.asset_class == "crypto":
            if london_ny_overlap:
                return SessionAssessment(
                    is_market_open=True,
                    is_rollover_danger=False,
                    active_sessions=active,
                    primary_session_name="24/7 Crypto (US/EU Overlap)",
                    is_peak_overlap=True,
                    liquidity_grade="PEAK",
                    score_bonus=7,
                    reason="active_crypto_peak",
                )
            if "New York" in active or "London" in active:
                return SessionAssessment(
                    is_market_open=True,
                    is_rollover_danger=False,
                    active_sessions=active,
                    primary_session_name=f"24/7 Crypto ({active[-1] if active else 'Global'})",
                    is_peak_overlap=False,
                    liquidity_grade="HIGH",
                    score_bonus=6,
                    reason="active_crypto",
                )
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name="24/7 Crypto (Asian/Off-Peak)",
                is_peak_overlap=False,
                liquidity_grade="MEDIUM",
                score_bonus=5,
                reason="active_crypto_offpeak",
            )

        # Forex & Commodities (XAU/USD)
        if is_fx_weekend_closed(dt):
            return SessionAssessment(
                is_market_open=False,
                is_rollover_danger=False,
                active_sessions=(),
                primary_session_name="Weekend Closed",
                is_peak_overlap=False,
                liquidity_grade="CLOSED",
                score_bonus=0,
                reason="market_closed",
            )

        if is_daily_rollover_window(dt):
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=True,
                active_sessions=active,
                primary_session_name="Daily Rollover",
                is_peak_overlap=False,
                liquidity_grade="LOW",
                score_bonus=0,
                reason="rollover_spread",
            )

        matching_preferred = [s for s in active if s in pair.preferred_sessions]
        if london_ny_overlap and ("London" in pair.preferred_sessions or "New York" in pair.preferred_sessions):
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name="London/NY Overlap",
                is_peak_overlap=True,
                liquidity_grade="PEAK",
                score_bonus=7,
                reason="peak_overlap",
            )

        if tokyo_london_overlap and ("Tokyo" in pair.preferred_sessions or "London" in pair.preferred_sessions):
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name="Tokyo/London Overlap",
                is_peak_overlap=True,
                liquidity_grade="HIGH",
                score_bonus=6,
                reason="session_overlap",
            )

        if matching_preferred:
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name=" + ".join(matching_preferred),
                is_peak_overlap=False,
                liquidity_grade="HIGH",
                score_bonus=5,
                reason="preferred_session",
            )

        if active:
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name=" + ".join(active),
                is_peak_overlap=is_overlap,
                liquidity_grade="LOW",
                score_bonus=2,
                reason="off_session",
            )

        return SessionAssessment(
            is_market_open=True,
            is_rollover_danger=False,
            active_sessions=("Interbank",),
            primary_session_name="Interbank Low Liquidity",
            is_peak_overlap=False,
            liquidity_grade="LOW",
            score_bonus=1,
            reason="low_liquidity",
        )
