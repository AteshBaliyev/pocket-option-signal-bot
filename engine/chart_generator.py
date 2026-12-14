"""Dynamic dark-mode real-candle PNG chart generator using Matplotlib (Agg) and Pillow."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

_BG_BUY = "#06130D"
_BG_SELL = "#16070B"
_GRID_BUY = "#143022"
_GRID_SELL = "#36161E"
_BULL_COLOR = "#00E676"
_BEAR_COLOR = "#FF3D57"
_EMA_BUY = "#34D399"
_EMA_SELL = "#FB7185"
_TEXT_PRIMARY = "#F8FAFC"
_TEXT_MUTED = "#94A3B8"

_MPL_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _load_font(filename: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _MPL_FONT_DIR / filename
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _render_chart_sync(
    df: pd.DataFrame,
    *,
    pair: str,
    direction: str,
    score: int,
    expiry_minutes: int | None = None,
    expiry_seconds: int | None = None,
    entry_price: float,
    price_decimals: int,
    timeframe: str,
    regime: str = "",
    poc_price: float | None = None,
) -> bytes:
    """Render a crisp dark-mode real candlestick chart PNG in memory (thread-safe, zero disk I/O)."""
    clean = df.dropna(subset=["open", "high", "low", "close"]).copy()
    if clean.empty:
        raise ValueError("Cannot render chart from empty DataFrame")

    ema20_full = clean["close"].astype(float).ewm(span=20, adjust=False).mean()
    window = clean.tail(38).copy()
    ema20 = ema20_full.tail(len(window)).to_numpy(dtype=float)

    n = len(window)
    x = np.arange(n, dtype=float)
    o = window["open"].to_numpy(dtype=float)
    h = window["high"].to_numpy(dtype=float)
    l = window["low"].to_numpy(dtype=float)
    c = window["close"].to_numpy(dtype=float)
    v = window["volume"].to_numpy(dtype=float) if "volume" in window.columns else np.zeros(n)

    bull_mask = c >= o
    bear_mask = ~bull_mask

    is_call = direction.upper() == "CALL"
    bg_color = _BG_BUY if is_call else _BG_SELL
    grid_color = _GRID_BUY if is_call else _GRID_SELL
    ema_color = _EMA_BUY if is_call else _EMA_SELL
    entry_accent = _BULL_COLOR if is_call else _BEAR_COLOR
    entry_text_color = "#05100B" if is_call else "#FFFFFF"

    fig = Figure(figsize=(9.0, 5.2), dpi=130, facecolor=bg_color)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.035, 0.09, 0.83, 0.74], facecolor=bg_color)

    # Subtle volume bars along bottom 16%
    if np.any(v > 0.0):
        ax_vol = ax.twinx()
        ax_vol.set_facecolor("none")
        ax_vol.set_ylim(0.0, float(np.max(v)) * 5.8)
        ax_vol.bar(x[bull_mask], v[bull_mask], width=0.58, color=_BULL_COLOR, alpha=0.14, zorder=1)
        ax_vol.bar(x[bear_mask], v[bear_mask], width=0.58, color=_BEAR_COLOR, alpha=0.14, zorder=1)
        ax_vol.set_yticks([])
        for spine in ax_vol.spines.values():
            spine.set_visible(False)

    # Subtle grid
    ax.grid(True, linestyle="--", linewidth=0.7, color=grid_color, alpha=0.80, zorder=0)

    # Candle wicks
    ax.vlines(x[bull_mask], l[bull_mask], h[bull_mask], color=_BULL_COLOR, linewidth=1.35, zorder=3)
    ax.vlines(x[bear_mask], l[bear_mask], h[bear_mask], color=_BEAR_COLOR, linewidth=1.35, zorder=3)

    # Candle bodies (ensure tiny sliver for dojis so every candle stays crisp)
    min_body = max((float(np.max(h)) - float(np.min(l))) * 0.004, 1e-12)
    body_bottoms = np.minimum(o, c)
    body_heights = np.maximum(np.abs(c - o), min_body)
    ax.bar(
        x[bull_mask],
        body_heights[bull_mask],
        bottom=body_bottoms[bull_mask],
        width=0.58,
        color=_BULL_COLOR,
        edgecolor=_BULL_COLOR,
        linewidth=0.6,
        zorder=4,
    )
    ax.bar(
        x[bear_mask],
        body_heights[bear_mask],
        bottom=body_bottoms[bear_mask],
        width=0.58,
        color=_BEAR_COLOR,
        edgecolor=_BEAR_COLOR,
        linewidth=0.6,
        zorder=4,
    )

    # Direction-themed EMA(20) trendline
    ax.plot(x, ema20, color=ema_color, linewidth=2.0, alpha=0.95, zorder=5)

    # Price bounds cleanly framed inside the lowered plot axes (header banner sits cleanly above)
    p_low = float(np.min(l))
    p_high = float(np.max(h))
    span = max(p_high - p_low, max(entry_price * 0.0005, 1e-8))
    y_min = min(p_low, entry_price) - span * 0.14
    y_max = max(p_high, entry_price) + span * 0.22
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.8, n - 0.1)

    # Optional Volume Profile POC dotted reference
    if poc_price is not None and y_min < poc_price < y_max:
        ax.axhline(poc_price, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.65, zorder=2)

    # Entry price horizontal dashed line + direction-colored right-axis pill
    ax.axhline(entry_price, color=entry_accent, linestyle="--", linewidth=1.35, alpha=0.95, zorder=6)

    entry_str = f"{entry_price:.{price_decimals}f}"
    ax.annotate(
        f" {entry_str} ",
        xy=(1.0, entry_price),
        xycoords=("axes fraction", "data"),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color=entry_text_color,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": entry_accent, "edgecolor": "none"},
        zorder=8,
    )

    # Axis styling: right price ticks, clean bottom time labels
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=_TEXT_MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", colors="#64748B", labelsize=8.0, length=0)
    ax.yaxis.set_major_formatter(lambda val, _pos: f"{val:.{price_decimals}f}")

    if isinstance(window.index, pd.DatetimeIndex):
        step = max(1, n // 6)
        tick_idx = list(range(0, n, step))
        tick_labels = [window.index[i].strftime("%H:%M") for i in tick_idx]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_labels)
    else:
        ax.set_xticks([])

    for side in ("top", "left"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "right"):
        ax.spines[side].set_color(grid_color)
        ax.spines[side].set_linewidth(0.8)

    # Subtle corner metadata & EMA legend
    if expiry_seconds is not None and expiry_seconds < 60:
        exp_tag = f"EXP {expiry_seconds}s"
    else:
        exp_m = (expiry_seconds // 60) if expiry_seconds is not None else int(expiry_minutes or 3)
        exp_tag = f"EXP {exp_m}m"
    regime_tag = f"  •  {regime}" if regime else ""
    ax.text(
        0.015,
        0.955,
        f"{pair}  •  {timeframe.upper()}  •  {exp_tag}{regime_tag}",
        transform=ax.transAxes,
        color="#E2E8F0",
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=7,
    )
    ax.text(
        0.015,
        0.895,
        "EMA(20)",
        transform=ax.transAxes,
        color=ema_color,
        fontsize=8.0,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=7,
    )
    ax.text(
        0.985,
        0.025,
        "TREND SIGNAL AI",
        transform=ax.transAxes,
        color="#334155",
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="right",
        zorder=7,
    )

    # Render Matplotlib figure directly to RGBA buffer and apply Pillow glowing BUY/SELL header banner
    canvas.draw()
    width, height = canvas.get_width_height()
    base_img = Image.frombuffer(
        "RGBA", (width, height), canvas.buffer_rgba(), "raw", "RGBA", 0, 1
    ).copy()
    fig.clear()

    title_text = "▲ BUY (YUXARI / CALL)" if is_call else "▼ SELL (AŞAĞI / PUT)"
    sub_text = f"{pair} • {exp_tag} • CONFIDENCE {score}%"
    glow_rgb = (0, 230, 118) if is_call else (255, 61, 87)
    fill_rgba = (6, 48, 30, 242) if is_call else (54, 11, 20, 242)
    border_rgba = (*glow_rgb, 255)

    badge_w, badge_h = 370, 72
    bx0 = (width - badge_w) // 2
    by0 = 14
    bx1 = bx0 + badge_w
    by1 = by0 + badge_h

    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)
    glow_draw.rounded_rectangle(
        [bx0 - 6, by0 - 6, bx1 + 6, by1 + 6],
        radius=16,
        fill=(*glow_rgb, 125),
    )
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))

    badge_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge_layer)
    draw.rounded_rectangle(
        [bx0, by0, bx1, by1],
        radius=14,
        fill=fill_rgba,
        outline=border_rgba,
        width=2,
    )

    font_title = _load_font("DejaVuSans-Bold.ttf", 22)
    font_sub = _load_font("DejaVuSans-Bold.ttf", 13)

    title_bbox = draw.textbbox((0, 0), title_text, font=font_title)
    sub_bbox = draw.textbbox((0, 0), sub_text, font=font_sub)
    title_w = title_bbox[2] - title_bbox[0]
    sub_w = sub_bbox[2] - sub_bbox[0]

    draw.text(
        (bx0 + (badge_w - title_w) // 2, by0 + 10),
        title_text,
        font=font_title,
        fill=(*glow_rgb, 255),
    )
    draw.text(
        (bx0 + (badge_w - sub_w) // 2, by0 + 44),
        sub_text,
        font=font_sub,
        fill=(241, 245, 249, 245),
    )

    composed = Image.alpha_composite(base_img, glow_layer)
    composed = Image.alpha_composite(composed, badge_layer).convert("RGB")

    out = BytesIO()
    composed.save(out, format="PNG")
    return out.getvalue()


async def generate_signal_chart(
    df: pd.DataFrame,
    *,
    pair: str,
    direction: str,
    score: int,
    expiry_minutes: int | None = None,
    expiry_seconds: int | None = None,
    entry_price: float,
    price_decimals: int,
    timeframe: str = "1m",
    regime: str = "",
    poc_price: float | None = None,
) -> bytes:
    """Asynchronously render real-candle signal chart PNG bytes in a worker thread."""
    return await asyncio.to_thread(
        _render_chart_sync,
        df,
        pair=pair,
        direction=direction,
        score=score,
        expiry_minutes=expiry_minutes,
        expiry_seconds=expiry_seconds,
        entry_price=entry_price,
        price_decimals=price_decimals,
        timeframe=timeframe,
        regime=regime,
        poc_price=poc_price,
    )
