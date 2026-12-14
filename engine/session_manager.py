"""Global trading session liquidity manager and weekend/rollover market filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from config import PairSpec


@dataclass(frozen=True, slots=True)
class SessionAssessment:
    """Market session, Day-of-Week calibration, and Killzone liquidity assessment."""

    is_market_open: bool
    is_rollover_danger: bool
    active_sessions: tuple[str, ...]
    primary_session_name: str
    is_peak_overlap: bool
    liquidity_grade: str  # "PEAK" | "HIGH" | "MEDIUM" | "LOW" | "CLOSED"
    score_bonus: int  # 0..7 pts contributed symmetrically to liquidity quality
    reason: str
    day_profile: str = "MIDWEEK_PEAK"  # "MONDAY_HUNT" | "MIDWEEK_PEAK" | "FRIDAY_PROFIT" | "WEEKEND_CRYPTO"
    killzone: str = "OFF_PEAK"  # "LONDON_KZ" | "NY_KZ" | "ASIAN_RANGE" | "OFF_PEAK" | "CRYPTO_24_7" | "CLOSED"
    manipulation_weight_mult: float = 1.0
    trend_weight_mult: float = 1.0
    min_rvol_required: float = 0.65
    session_display_label: str = "Active Market"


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
    """Evaluates Day-of-Week behavior, Session Killzones, and liquidity quality."""

    @staticmethod
    def _day_and_killzone(
        dt: datetime, is_crypto: bool
    ) -> tuple[str, str, float, float, float]:
        """Return `(day_profile, killzone, manip_mult, trend_mult, min_rvol)`."""
        wd = dt.weekday()  # Mon=0 .. Sun=6
        hr = dt.hour

        # Session Killzones
        if 7 <= hr < 11:
            killzone = "LONDON_KZ"
        elif 12 <= hr < 16:
            killzone = "NY_KZ"
        elif 0 <= hr < 8:
            killzone = "ASIAN_RANGE"
        else:
            killzone = "CRYPTO_24_7" if is_crypto else "OFF_PEAK"

        # Day-of-Week Calibration
        if wd in {5, 6}:
            day_profile = "WEEKEND_CRYPTO"
            return day_profile, ("CRYPTO_24_7" if is_crypto else "CLOSED"), 1.12, 0.96, 0.65
        if wd == 0 and hr < 8:
            # Monday early gap/stop-hunt phase: boost manipulation sweeps & require RVOL >= 0.85
            return "MONDAY_HUNT", killzone, 1.25, 0.85, 0.85
        if wd == 4 and hr >= 16:
            # Friday late profit-taking: favor S/R bounces & sweeps, tighten trend breakouts
            return "FRIDAY_PROFIT", killzone, 1.20, 0.85, 0.65

        # Tuesday - Thursday (or Mon >=08 / Fri <16)
        day_profile = "MIDWEEK_PEAK"
        if killzone == "ASIAN_RANGE":
            return day_profile, killzone, 1.18, 0.88, 0.65
        if killzone in {"LONDON_KZ", "NY_KZ"}:
            return day_profile, killzone, 1.10, 1.12, 0.65
        return day_profile, killzone, 1.05, 1.00, 0.65

    def assess_pair(self, pair: PairSpec, now_utc: datetime | None = None) -> SessionAssessment:
        """Compute SessionAssessment with Day-of-Week & Killzone multipliers."""
        dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        active = get_active_utc_sessions(dt)
        london_ny_overlap = "London" in active and "New York" in active
        tokyo_london_overlap = "Tokyo" in active and "London" in active
        is_overlap = london_ny_overlap or tokyo_london_overlap
        day_profile, killzone, manip_mult, trend_mult, min_rvol = self._day_and_killzone(
            dt, pair.asset_class == "crypto"
        )

        kz_human = {
            "LONDON_KZ": "London Killzone",
            "NY_KZ": "NY Killzone",
            "ASIAN_RANGE": "Asian Range",
            "CRYPTO_24_7": "24/7 Crypto",
            "OFF_PEAK": "Global Session",
            "CLOSED": "Closed",
        }.get(killzone, "Active")

        if pair.asset_class == "crypto":
            if day_profile == "WEEKEND_CRYPTO":
                return SessionAssessment(
                    is_market_open=True,
                    is_rollover_danger=False,
                    active_sessions=active,
                    primary_session_name="24/7 Crypto (Weekend)",
                    is_peak_overlap=False,
                    liquidity_grade="HIGH",
                    score_bonus=6,
                    reason="weekend_crypto_active",
                    day_profile=day_profile,
                    killzone="CRYPTO_24_7",
                    manipulation_weight_mult=manip_mult,
                    trend_weight_mult=trend_mult,
                    min_rvol_required=min_rvol,
                    session_display_label="24/7 Crypto • Weekend Liquidity",
                )
            if london_ny_overlap or killzone in {"LONDON_KZ", "NY_KZ"}:
                return SessionAssessment(
                    is_market_open=True,
                    is_rollover_danger=False,
                    active_sessions=active,
                    primary_session_name=f"Crypto ({kz_human})",
                    is_peak_overlap=True,
                    liquidity_grade="PEAK",
                    score_bonus=7,
                    reason="active_crypto_peak",
                    day_profile=day_profile,
                    killzone=killzone,
                    manipulation_weight_mult=manip_mult,
                    trend_weight_mult=trend_mult,
                    min_rvol_required=min_rvol,
                    session_display_label=f"{kz_human} • Peak Liquidity",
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
                    day_profile=day_profile,
                    killzone=killzone,
                    manipulation_weight_mult=manip_mult,
                    trend_weight_mult=trend_mult,
                    min_rvol_required=min_rvol,
                    session_display_label=f"{active[-1] if active else 'Crypto'} • Active",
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
                day_profile=day_profile,
                killzone=killzone,
                manipulation_weight_mult=manip_mult,
                trend_weight_mult=trend_mult,
                min_rvol_required=min_rvol,
                session_display_label=f"{kz_human} • Sweep Mode",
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
                day_profile="WEEKEND_CRYPTO",
                killzone="CLOSED",
                manipulation_weight_mult=1.0,
                trend_weight_mult=1.0,
                min_rvol_required=0.65,
                session_display_label="Weekend Closed",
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
                day_profile=day_profile,
                killzone="OFF_PEAK",
                manipulation_weight_mult=0.9,
                trend_weight_mult=0.8,
                min_rvol_required=0.85,
                session_display_label="Rollover Dead Zone",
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
                day_profile=day_profile,
                killzone=killzone,
                manipulation_weight_mult=manip_mult,
                trend_weight_mult=trend_mult,
                min_rvol_required=min_rvol,
                session_display_label=f"{kz_human} • Peak Liquidity",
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
                day_profile=day_profile,
                killzone=killzone,
                manipulation_weight_mult=manip_mult,
                trend_weight_mult=trend_mult,
                min_rvol_required=min_rvol,
                session_display_label="Tokyo/London • Active Liquidity",
            )

        if matching_preferred:
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name=" + ".join(matching_preferred),
                is_peak_overlap=(killzone in {"LONDON_KZ", "NY_KZ"}),
                liquidity_grade="HIGH",
                score_bonus=6 if killzone in {"LONDON_KZ", "NY_KZ"} else 5,
                reason="preferred_session",
                day_profile=day_profile,
                killzone=killzone,
                manipulation_weight_mult=manip_mult,
                trend_weight_mult=trend_mult,
                min_rvol_required=min_rvol,
                session_display_label=f"{kz_human} • Active",
            )

        if active:
            return SessionAssessment(
                is_market_open=True,
                is_rollover_danger=False,
                active_sessions=active,
                primary_session_name=" + ".join(active),
                is_peak_overlap=is_overlap,
                liquidity_grade="MEDIUM" if killzone != "OFF_PEAK" else "LOW",
                score_bonus=4 if killzone in {"LONDON_KZ", "NY_KZ"} else 2,
                reason="off_session",
                day_profile=day_profile,
                killzone=killzone,
                manipulation_weight_mult=manip_mult,
                trend_weight_mult=trend_mult,
                min_rvol_required=min_rvol,
                session_display_label=f"{kz_human} • Normal",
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
            day_profile=day_profile,
            killzone=killzone,
            manipulation_weight_mult=manip_mult,
            trend_weight_mult=trend_mult,
            min_rvol_required=min_rvol,
            session_display_label="Interbank • Thin",
        )
