# Trend Signal AI — Pocket Option Quantitative Telegram Bot

Production-ready, fully async Telegram Trading Signal Bot built with **Python 3.11+**, **aiogram 3.x**, **FastAPI**, **SQLAlchemy 2.x**, **Matplotlib/Pillow**, and a pure **NumPy/Pandas Dual-Regime (`TREND` + `RANGE`) Quantitative Engine** supporting **S30 / M1 / M3 / M5** expiries across 45 Forex, Gold, and Crypto markets.

---

## Core Architecture

- **Pure NumPy/Pandas Technical Engine (`engine/indicators.py`)**: Zero `TA-Lib` or `pandas-ta` dependencies. Evaluates strictly on closed candles (anti-repainting) for EMA (9/20/21/50), Wilder's RSI (14) + Divergences, Stochastic, ADX (14), ATR (14), Bollinger/Keltner Squeeze, Session VWAP, and candlestick price action.
- **Market Manipulation & Stop-Hunt Detector (`engine/manipulation.py`, `engine/smc_structure.py`)**: Mirror-symmetric ICT Liquidity Sweeps (Stop Hunts), Wyckoff Spring/Upthrust Bollinger Fakeouts, active Order Block & Fair Value Gap (FVG) reclaims, BOS/CHoCH, and 24-bucket Session Volume Profile POC.
- **Liquidity Fullness (`RVOL`), Order Flow & Depth (`engine/orderflow.py`, `engine/market_worker.py`)**: Tracks Relative Volume (`RVOL = Vol / SMA20`), top-10 distance-weighted Order Book Imbalance (`OBI`), taker volume delta/CVD divergence & institutional absorption, real-time `aggTrades` flow (`S30`/`M1`), and BTC Leader alignment.
- **Mirror-Symmetric Dual-Regime Engine (`engine/confluence.py`, `engine/session_manager.py`)**: Automatically switches between **TREND Mode** (`ADX >= 20`) and **RANGE Mode** (`ADX < 20`), applying Day-of-Week (`Monday Hunt`, `Midweek Peak`, `Friday Reversal`, `Weekend Crypto`) + Session Killzone (`London`/`NY`/`Asian`) calibration, flow-based tie-breaking, and `±12 min` High-Impact News Shock Shield (`engine/news_filter.py`).
- **Direction-Themed Live Candle Charts (`engine/chart_generator.py`)**: Renders in-memory dark-mode candlestick PNG charts (`BUY` green theme vs `SELL` red theme) with EMA(20), POC, and entry line markers.
- **4-Stage Live Scanning & Anti-Spam UX (`bot/handlers/signals.py`)**: Streams live telemetry step-by-step before sending the chart card, guarded by a strict 5-second per-user cooldown and rapid-fire discipline reminders.
- **Daily-Refreshing 5-Tier Quota & Anti-Cheat Referrals (`database/crud.py`, `bot/handlers/start.py`, `bot/handlers/profile.py`)**:
  - **Tier 0 (`3 total`)**: Unregistered preview signals.
  - **Tier 1 (`15/day`)**: Official link registration + 1-to-1 postback-verified Trader ID (`WELCOME50` promo code support).
  - **Tier 2 (`25/day`)**: Verified deposit `>= MIN_DEPOSIT_USD` (`$10`).
  - **Tier 3 (`50/day`)**: `1` qualified registered referral.
  - **Unlimited (`∞`)**: `3` qualified referrals, `1` depositing referral, or `/grant_vip` admin grant.
- **Smart Retention & Market Stability Monitor (`engine/notifier.py`)**: Runs every 15 minutes checking active liquid sessions, normal median ATR volatility, and `>= 3` pairs at `>= 78%` confluence, dispatching direction-masked alerts with a 5-hour cooldown and `< 2/day` cap.
- **Affiliate Postback Server (`api/postback_server.py`)**: FastAPI server supporting `/webhook/pocket` and `/api/postback/pocket-option` (`GET`/`POST`), constant-time secret verification, automatic user upgrades, referral rewards, and `/health`.
- **7 Complete Languages (`locales/`)**: Azerbaijani (`az`), English (`en`), Turkish (`tr`), Russian (`ru`), Spanish (`es`), Portuguese (`pt`), and Hindi (`hi`).

---

## Quick Start (Local / VPS)

```bash
# 1. Create virtual environment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and set BOT_TOKEN, ADMIN_IDS, REFERRAL_BASE_URL, REFERRAL_RU_URL, POSTBACK_SECRET

# 4. Run unified bot + FastAPI server + background workers
python main.py
```

---

## Docker Deployment

### Default (Zero-Dependency SQLite)
```bash
cp .env.example .env
# Edit .env with your BOT_TOKEN, ADMIN_IDS, POSTBACK_SECRET, and referral URLs
docker compose up -d --build
```

### Production PostgreSQL (`asyncpg`)
In `.env`, set:
```env
DATABASE_URL=postgresql+asyncpg://postgres:changeme@postgres:5432/signal_bot
POSTGRES_PASSWORD=changeme
```
Then run:
```bash
docker compose --profile postgres up -d --build
```

---

## Pocket Option Affiliate Postback Setup

Configure your Pocket Option Partners postback URLs (for Registration, First-Time Deposit, and Repeat Deposit events) behind HTTPS (Nginx/Caddy reverse proxy in front of port `8080`):

- **Registration (`reg`)**:
  `https://your-domain.com/webhook/pocket?event=reg&trader_id={trader_id}&click_id={click_id}&country={country}&secret=YOUR_POSTBACK_SECRET`
- **First Deposit (`ftd`)**:
  `https://your-domain.com/webhook/pocket?event=ftd&trader_id={trader_id}&sumdep={sumdep}&click_id={click_id}&secret=YOUR_POSTBACK_SECRET`
- **Repeat Deposit (`dep`)**:
  `https://your-domain.com/webhook/pocket?event=dep&trader_id={trader_id}&sumdep={sumdep}&click_id={click_id}&secret=YOUR_POSTBACK_SECRET`

Both `/webhook/pocket` and `/api/postback/pocket-option` endpoints are supported.
