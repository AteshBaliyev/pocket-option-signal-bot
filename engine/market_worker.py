"""Async MarketCache, Binance klines/depth/aggTrades fetcher, and background MarketWorker."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone

import httpx
import pandas as pd

from config import TRADING_PAIRS, PairSpec, Settings
from engine.confluence import EXPIRY_MODES, ConfluenceEngine, SignalEvaluation
from engine.news_filter import EconomicEvent
from engine.orderflow import (
    AggTradesSnapshot,
    OrderBookSnapshot,
    compute_agg_trades_snapshot,
    compute_weighted_obi,
)

logger = logging.getLogger(__name__)


class MarketCache:
    """Fast async in-memory store for OHLCV, OrderBook, AggTrades, multi-expiry scores, and rate limits."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._candles: dict[tuple[str, str], tuple[pd.DataFrame, datetime]] = {}
        self._orderbooks: dict[str, OrderBookSnapshot] = {}
        self._agg_trades: dict[str, AggTradesSnapshot] = {}
        self._evaluations: dict[tuple[str, int], SignalEvaluation] = {}
        self._news_events: list[EconomicEvent] = []
        self._news_updated_at: datetime | None = None
        self._rate_limits: dict[int, list[float]] = {}
        self._pair_cooldowns: dict[str, datetime] = {}
        self._started_at: datetime = datetime.now(timezone.utc)

    async def set_candles(
        self, pair: str, timeframe: str, df: pd.DataFrame, updated_at: datetime | None = None
    ) -> None:
        """Store or update OHLCV + Volume Delta DataFrame for `(pair, timeframe)`."""
        ts = (updated_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        async with self._lock:
            self._candles[(pair, timeframe)] = (df, ts)

    async def get_candles(
        self, pair: str, timeframe: str
    ) -> tuple[pd.DataFrame | None, datetime | None]:
        """Return `(DataFrame, updated_at)` for `(pair, timeframe)` if cached."""
        async with self._lock:
            entry = self._candles.get((pair, timeframe))
            if entry is None:
                return None, None
            return entry[0], entry[1]

    async def set_orderbook(self, pair: str, snapshot: OrderBookSnapshot) -> None:
        """Store latest distance-weighted OrderBookSnapshot."""
        async with self._lock:
            self._orderbooks[pair] = snapshot

    async def get_orderbook(self, pair: str) -> OrderBookSnapshot | None:
        """Return cached OrderBookSnapshot if available."""
        async with self._lock:
            return self._orderbooks.get(pair)

    async def set_agg_trades(self, pair: str, snapshot: AggTradesSnapshot) -> None:
        """Store latest Binance aggTrades tick pressure snapshot."""
        async with self._lock:
            self._agg_trades[pair] = snapshot

    async def get_agg_trades(self, pair: str) -> AggTradesSnapshot | None:
        """Return cached AggTradesSnapshot if available."""
        async with self._lock:
            return self._agg_trades.get(pair)

    async def get_btc_data(self) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        """Return cached BTC/USDT 1m and 5m DataFrames for the BTC Market Leader filter."""
        async with self._lock:
            e1 = self._candles.get(("BTC/USDT", "1m"))
            e5 = self._candles.get(("BTC/USDT", "5m"))
            return (e1[0] if e1 else None), (e5[0] if e5 else None)

    async def set_evaluation(self, evaluation: SignalEvaluation) -> None:
        """Cache latest SignalEvaluation keyed by `(pair, expiry_seconds)`."""
        async with self._lock:
            self._evaluations[(evaluation.pair, evaluation.expiry_seconds)] = evaluation

    async def get_evaluation(self, pair: str, expiry_sec: int = 60) -> SignalEvaluation | None:
        """Get cached SignalEvaluation for `(pair, expiry_sec)`."""
        async with self._lock:
            return self._evaluations.get((pair, expiry_sec))

    async def get_all_evaluations(self, expiry_sec: int = 60) -> list[SignalEvaluation]:
        """Return all cached evaluations for `expiry_sec` sorted by tradability and Confidence % descending."""
        async with self._lock:
            evals = [
                ev
                for (_, exp), ev in self._evaluations.items()
                if exp == expiry_sec
            ]
        evals.sort(key=lambda e: (e.is_tradable, e.score, abs(e.call_score - e.put_score)), reverse=True)
        return evals

    async def get_top_pairs(
        self,
        limit: int = 3,
        *,
        expiry_sec: int = 60,
        exclude_pair: str | None = None,
        tradable_only: bool = False,
        crypto_only: bool = False,
    ) -> list[SignalEvaluation]:
        """Return top-scoring active pairs for `expiry_sec`."""
        evals = await self.get_all_evaluations(expiry_sec=expiry_sec)
        filtered: list[SignalEvaluation] = []
        for ev in evals:
            if exclude_pair and ev.pair == exclude_pair:
                continue
            if tradable_only and not ev.is_tradable:
                continue
            if ev.reason_key in {"reason_market_closed", "reason_news_lock", "reason_volatility_spike"}:
                continue
            if crypto_only:
                spec = TRADING_PAIRS.get(ev.pair)
                if spec is None or spec.asset_class != "crypto":
                    continue
            filtered.append(ev)
        return filtered[:limit]

    async def get_latest_price(self, pair: str) -> tuple[float | None, datetime | None]:
        """Return latest cached close price and timestamp for `pair`."""
        async with self._lock:
            entry = self._candles.get((pair, "1m"))
            if entry is None or entry[0].empty:
                return None, None
            df, updated_at = entry
            return float(df["close"].iloc[-1]), updated_at

    async def update_news_state(self, events: list[EconomicEvent]) -> None:
        """Update cached upcoming/active high-impact economic news events."""
        async with self._lock:
            self._news_events = list(events)
            self._news_updated_at = datetime.now(timezone.utc)

    async def get_news_events(self) -> list[EconomicEvent]:
        """Return cached high-impact news events."""
        async with self._lock:
            return list(self._news_events)

    async def check_rate_limit(
        self, user_id: int, max_requests: int, window_seconds: int
    ) -> tuple[bool, int]:
        """Sliding window rate limiter. Returns `(allowed, retry_after_seconds)`."""
        now_mono = time.monotonic()
        cutoff = now_mono - window_seconds
        async with self._lock:
            timestamps = [t for t in self._rate_limits.get(user_id, []) if t > cutoff]
            if len(timestamps) >= max_requests:
                oldest = timestamps[0]
                retry_after = max(1, int(window_seconds - (now_mono - oldest)) + 1)
                self._rate_limits[user_id] = timestamps
                return False, retry_after
            timestamps.append(now_mono)
            self._rate_limits[user_id] = timestamps
            if len(self._rate_limits) > 5000:
                stale_keys = [
                    uid for uid, vals in self._rate_limits.items() if not vals or vals[-1] <= cutoff
                ]
                for uid in stale_keys:
                    del self._rate_limits[uid]
            return True, 0

    async def can_dispatch_auto_alert(self, pair: str, cooldown_seconds: int) -> bool:
        """Check and mark pair cooldown for VIP auto-signal pushes."""
        now = datetime.now(timezone.utc)
        async with self._lock:
            last_sent = self._pair_cooldowns.get(pair)
            if last_sent is not None and (now - last_sent).total_seconds() < cooldown_seconds:
                return False
            self._pair_cooldowns[pair] = now
            return True

    async def get_health_summary(self) -> dict[str, object]:
        """Return lightweight metrics for FastAPI /health and admin stats."""
        now = datetime.now(timezone.utc)
        async with self._lock:
            m1_evals = [ev for (_, exp), ev in self._evaluations.items() if exp == 60]
            cached_pairs = len(m1_evals)
            tradable_pairs = sum(1 for e in m1_evals if e.is_tradable)
            news_locked_pairs = sum(1 for e in m1_evals if e.news_locked)
            orderbooks_cached = len(self._orderbooks)
            agg_trades_cached = len(self._agg_trades)
            uptime = int((now - self._started_at).total_seconds())
        return {
            "status": "ok",
            "uptime_seconds": uptime,
            "cached_pairs": cached_pairs,
            "orderbooks_cached": orderbooks_cached,
            "agg_trades_cached": agg_trades_cached,
            "tradable_pairs": tradable_pairs,
            "news_locked_pairs": news_locked_pairs,
        }


class MarketDataFetcher:
    """Async multi-provider live OHLCV, OrderBook depth, and aggTrades fetcher."""

    _YAHOO_RANGE_BY_TF = {"1m": "1d", "5m": "5d", "15m": "5d"}
    _TD_INTERVAL_BY_TF = {"1m": "1min", "5m": "5min", "15m": "15min"}
    _BINANCE_HOSTS = ("https://api.binance.com", "https://data-api.binance.vision")

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._semaphore = asyncio.Semaphore(14)
        self._micro_semaphore = asyncio.Semaphore(16)
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.settings.HTTP_TIMEOUT_SECONDS,
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=80,
                    max_keepalive_connections=40,
                    keepalive_expiry=60.0,
                ),
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    "Accept": "application/json",
                },
            )
        return self._client

    async def close(self) -> None:
        """Close underlying async HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def fetch_ohlcv(self, pair: PairSpec, timeframe: str) -> pd.DataFrame | None:
        """Fetch real OHLCV candles (200 bars + taker delta for crypto)."""
        async with self._semaphore:
            if pair.binance_symbol:
                df = await self._fetch_binance(pair.binance_symbol, timeframe)
                if df is not None and not df.empty:
                    return df

            if self.settings.TWELVE_DATA_API_KEY:
                df = await self._fetch_twelvedata(pair.twelvedata_symbol, timeframe)
                if df is not None and not df.empty:
                    return df

            return await self._fetch_yahoo(pair.yahoo_symbol, timeframe)

    async def fetch_orderbook(self, pair: PairSpec) -> OrderBookSnapshot | None:
        """Fetch live Binance Order Book Depth (limit=20) with fallback host."""
        if not pair.binance_symbol:
            return None

        async with self._micro_semaphore:
            client = await self._get_client()
            for host in self._BINANCE_HOSTS:
                url = f"{host}/api/v3/depth"
                try:
                    resp = await client.get(url, params={"symbol": pair.binance_symbol, "limit": 20})
                    resp.raise_for_status()
                    payload = resp.json()
                    snap = compute_weighted_obi(
                        pair.symbol,
                        payload.get("bids") or [],
                        payload.get("asks") or [],
                        datetime.now(timezone.utc),
                    )
                    if snap is not None:
                        return snap
                except Exception as exc:
                    logger.debug("OrderBook fetch failed (%s) for %s: %s", host, pair.binance_symbol, exc)
                    continue
        return None

    async def fetch_agg_trades(self, pair: PairSpec) -> AggTradesSnapshot | None:
        """Fetch recent 60 Binance aggTrades and compute live tick buy pressure & velocity."""
        if not pair.binance_symbol:
            return None

        async with self._micro_semaphore:
            client = await self._get_client()
            for host in self._BINANCE_HOSTS:
                url = f"{host}/api/v3/aggTrades"
                try:
                    resp = await client.get(url, params={"symbol": pair.binance_symbol, "limit": 60})
                    resp.raise_for_status()
                    trades = resp.json()
                    if isinstance(trades, list) and trades:
                        snap = compute_agg_trades_snapshot(
                            pair.symbol, trades, datetime.now(timezone.utc)
                        )
                        if snap is not None:
                            return snap
                except Exception as exc:
                    logger.debug("aggTrades fetch failed (%s) for %s: %s", host, pair.binance_symbol, exc)
                    continue
        return None

    async def fetch_microstructure(
        self, pair: PairSpec
    ) -> tuple[OrderBookSnapshot | None, AggTradesSnapshot | None]:
        """Fetch live OrderBook depth and aggTrades in parallel (<250ms)."""
        if not pair.binance_symbol:
            return None, None
        ob_res, agg_res = await asyncio.gather(
            self.fetch_orderbook(pair),
            self.fetch_agg_trades(pair),
            return_exceptions=True,
        )
        ob = ob_res if isinstance(ob_res, OrderBookSnapshot) else None
        agg = agg_res if isinstance(agg_res, AggTradesSnapshot) else None
        return ob, agg

    async def fetch_latest_price(self, pair: PairSpec) -> float | None:
        """Fetch an immediate latest price quote (prefers aggTrades/ticker for sub-second accuracy)."""
        if pair.binance_symbol:
            client = await self._get_client()
            for host in self._BINANCE_HOSTS:
                try:
                    resp = await client.get(
                        f"{host}/api/v3/ticker/price", params={"symbol": pair.binance_symbol}
                    )
                    resp.raise_for_status()
                    price_val = resp.json().get("price")
                    if price_val is not None:
                        return float(price_val)
                except Exception:
                    continue

        df = await self.fetch_ohlcv(pair, "1m")
        if df is not None and not df.empty:
            return float(df["close"].iloc[-1])
        return None

    async def _fetch_binance(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        client = await self._get_client()
        params = {"symbol": symbol, "interval": timeframe, "limit": 200}

        for host in self._BINANCE_HOSTS:
            url = f"{host}/api/v3/klines"
            try:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                rows = resp.json()
                if not isinstance(rows, list) or not rows:
                    continue

                records = []
                for r in rows:
                    total_vol = float(r[5])
                    buy_vol = float(r[9])
                    sell_vol = max(0.0, total_vol - buy_vol)
                    delta = buy_vol - sell_vol
                    records.append(
                        {
                            "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                            "open": float(r[1]),
                            "high": float(r[2]),
                            "low": float(r[3]),
                            "close": float(r[4]),
                            "volume": total_vol,
                            "buy_vol": buy_vol,
                            "sell_vol": sell_vol,
                            "delta": delta,
                        }
                    )
                df = pd.DataFrame.from_records(records).set_index("timestamp").sort_index()
                df = df[~df.index.duplicated(keep="last")]
                df["cvd"] = df["delta"].cumsum()
                return df
            except Exception as exc:
                logger.debug("Binance klines fetch failed (%s) for %s (%s): %s", host, symbol, timeframe, exc)
                continue
        return None

    async def _fetch_twelvedata(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        client = await self._get_client()
        interval = self._TD_INTERVAL_BY_TF.get(timeframe, "1min")
        url = "https://api.twelvedata.com/time_series"
        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": 200,
            "timezone": "UTC",
            "apikey": self.settings.TWELVE_DATA_API_KEY,
        }
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            values = payload.get("values")
            if not isinstance(values, list) or not values:
                return None
            records = [
                {
                    "timestamp": pd.to_datetime(item["datetime"], utc=True),
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": float(item.get("volume") or 0.0),
                }
                for item in values
            ]
            df = pd.DataFrame.from_records(records).set_index("timestamp").sort_index()
            return df[~df.index.duplicated(keep="last")]
        except Exception as exc:
            logger.debug("TwelveData fetch failed for %s (%s): %s", symbol, timeframe, exc)
            return None

    async def _fetch_yahoo(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        client = await self._get_client()
        rng = self._YAHOO_RANGE_BY_TF.get(timeframe, "1d")
        params = {"interval": timeframe, "range": rng, "includePrePost": "false"}
        hosts = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")

        for host in hosts:
            url = f"https://{host}/v8/finance/chart/{symbol}"
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 429:
                    await asyncio.sleep(1.0)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                results = payload.get("chart", {}).get("result")
                if not results:
                    continue
                node = results[0]
                timestamps = node.get("timestamp") or []
                quotes = (node.get("indicators", {}).get("quote") or [{}])[0]
                opens = quotes.get("open") or []
                highs = quotes.get("high") or []
                lows = quotes.get("low") or []
                closes = quotes.get("close") or []
                volumes = quotes.get("volume") or [0.0] * len(timestamps)

                records = []
                for ts, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, volumes):
                    if o is None or h is None or l is None or c is None:
                        continue
                    if o <= 0 or h <= 0 or l <= 0 or c <= 0:
                        continue
                    records.append(
                        {
                            "timestamp": pd.to_datetime(int(ts), unit="s", utc=True),
                            "open": float(o),
                            "high": float(h),
                            "low": float(l),
                            "close": float(c),
                            "volume": float(v or 0.0),
                        }
                    )
                if not records:
                    continue
                df = pd.DataFrame.from_records(records).set_index("timestamp").sort_index()
                df = df[~df.index.duplicated(keep="last")]
                return df.tail(200)
            except Exception as exc:
                logger.debug("Yahoo fetch failed (%s) for %s (%s): %s", host, symbol, timeframe, exc)
                continue
        return None


AlertCallback = Callable[[SignalEvaluation], Awaitable[None]]


class MarketWorker:
    """Continuously updates OHLCV, OrderBook, aggTrades, and 4-Expiry Dual-Regime scores."""

    def __init__(
        self,
        settings: Settings,
        cache: MarketCache,
        fetcher: MarketDataFetcher,
        engine: ConfluenceEngine,
        on_strong_signal: AlertCallback | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache
        self.fetcher = fetcher
        self.engine = engine
        self.on_strong_signal = on_strong_signal
        self._stop_event = asyncio.Event()
        self._cycle_count = 0

    async def refresh_pair(
        self,
        pair: PairSpec,
        *,
        force_higher_tf: bool = False,
        force_microstructure: bool = False,
        evaluate_all_expiries: bool = True,
        target_expiry_sec: int = 60,
    ) -> SignalEvaluation:
        """Fetch OHLCV timeframes and microstructure for `pair`, then evaluate across expiry modes."""
        now = datetime.now(timezone.utc)
        session = self.engine.session_manager.assess_pair(pair, now)
        expiries_to_eval = list(EXPIRY_MODES.keys()) if evaluate_all_expiries else [target_expiry_sec]

        if not session.is_market_open:
            chosen_eval: SignalEvaluation | None = None
            for exp_sec in expiries_to_eval:
                ev = self.engine.evaluate_pair(
                    pair,
                    None,
                    None,
                    None,
                    expiry_sec=exp_sec,
                    scanned_pairs=self.settings.ACTIVE_PAIRS,
                    now_utc=now,
                )
                await self.cache.set_evaluation(ev)
                if exp_sec == target_expiry_sec or chosen_eval is None:
                    chosen_eval = ev
            assert chosen_eval is not None
            return chosen_eval

        df_1m = await self.fetcher.fetch_ohlcv(pair, "1m")
        if df_1m is not None and not df_1m.empty:
            await self.cache.set_candles(pair.symbol, "1m", df_1m, now)
            data_ts = now
        else:
            df_1m, data_ts = await self.cache.get_candles(pair.symbol, "1m")

        df_5m, ts_5m = await self.cache.get_candles(pair.symbol, "5m")
        need_5m = force_higher_tf or df_5m is None or ts_5m is None or (now - ts_5m) >= timedelta(seconds=55)
        if need_5m:
            fetched_5m = await self.fetcher.fetch_ohlcv(pair, "5m")
            if fetched_5m is not None and not fetched_5m.empty:
                df_5m = fetched_5m
                await self.cache.set_candles(pair.symbol, "5m", df_5m, now)

        df_15m, ts_15m = await self.cache.get_candles(pair.symbol, "15m")
        need_15m = force_higher_tf or df_15m is None or ts_15m is None or (now - ts_15m) >= timedelta(seconds=175)
        if need_15m:
            fetched_15m = await self.fetcher.fetch_ohlcv(pair, "15m")
            if fetched_15m is not None and not fetched_15m.empty:
                df_15m = fetched_15m
                await self.cache.set_candles(pair.symbol, "15m", df_15m, now)

        orderbook = await self.cache.get_orderbook(pair.symbol)
        agg_trades = await self.cache.get_agg_trades(pair.symbol)
        if pair.binance_symbol:
            ob_stale = (
                orderbook is None
                or (now - orderbook.updated_at).total_seconds() >= self.settings.ORDERBOOK_REFRESH_SECONDS
            )
            agg_stale = (
                agg_trades is None
                or (now - agg_trades.updated_at).total_seconds() >= self.settings.ORDERBOOK_REFRESH_SECONDS
            )
            if force_microstructure or ob_stale or agg_stale:
                fresh_ob, fresh_agg = await self.fetcher.fetch_microstructure(pair)
                if fresh_ob is not None:
                    orderbook = fresh_ob
                    await self.cache.set_orderbook(pair.symbol, orderbook)
                if fresh_agg is not None:
                    agg_trades = fresh_agg
                    await self.cache.set_agg_trades(pair.symbol, agg_trades)

        btc_1m, btc_5m = await self.cache.get_btc_data()

        chosen_eval = None
        for exp_sec in expiries_to_eval:
            ev = self.engine.evaluate_pair(
                pair,
                df_1m,
                df_5m,
                df_15m,
                expiry_sec=exp_sec,
                orderbook=orderbook,
                agg_trades=agg_trades,
                btc_1m=btc_1m,
                btc_5m=btc_5m,
                scanned_pairs=self.settings.ACTIVE_PAIRS,
                data_updated_at=data_ts,
                now_utc=now,
            )
            await self.cache.set_evaluation(ev)
            if exp_sec == target_expiry_sec or chosen_eval is None:
                chosen_eval = ev
        assert chosen_eval is not None
        return chosen_eval

    async def refresh_candidates_microstructure(
        self,
        pair_symbols: list[str],
        *,
        expiry_sec: int,
    ) -> list[SignalEvaluation]:
        """On-demand parallel fetch of depth + aggTrades (<250ms) and re-evaluation for top candidates."""
        now = datetime.now(timezone.utc)
        specs = [TRADING_PAIRS[s] for s in pair_symbols if s in TRADING_PAIRS]

        async def _refresh_one(spec: PairSpec) -> SignalEvaluation:
            df_1m, data_ts = await self.cache.get_candles(spec.symbol, "1m")
            df_5m, _ = await self.cache.get_candles(spec.symbol, "5m")
            df_15m, _ = await self.cache.get_candles(spec.symbol, "15m")

            if df_1m is None:
                return await self.refresh_pair(
                    spec,
                    force_higher_tf=True,
                    force_microstructure=True,
                    evaluate_all_expiries=False,
                    target_expiry_sec=expiry_sec,
                )

            orderbook = await self.cache.get_orderbook(spec.symbol)
            agg_trades = await self.cache.get_agg_trades(spec.symbol)
            if spec.binance_symbol:
                fresh_ob, fresh_agg = await self.fetcher.fetch_microstructure(spec)
                if fresh_ob is not None:
                    orderbook = fresh_ob
                    await self.cache.set_orderbook(spec.symbol, orderbook)
                if fresh_agg is not None:
                    agg_trades = fresh_agg
                    await self.cache.set_agg_trades(spec.symbol, agg_trades)

            btc_1m, btc_5m = await self.cache.get_btc_data()
            ev = self.engine.evaluate_pair(
                spec,
                df_1m,
                df_5m,
                df_15m,
                expiry_sec=expiry_sec,
                orderbook=orderbook,
                agg_trades=agg_trades,
                btc_1m=btc_1m,
                btc_5m=btc_5m,
                scanned_pairs=self.settings.ACTIVE_PAIRS,
                data_updated_at=data_ts,
                now_utc=now,
            )
            await self.cache.set_evaluation(ev)
            return ev

        results = await asyncio.gather(*(_refresh_one(s) for s in specs), return_exceptions=True)
        evals = [r for r in results if isinstance(r, SignalEvaluation)]
        evals.sort(key=lambda e: (e.is_tradable, e.score, abs(e.call_score - e.put_score)), reverse=True)
        return evals

    async def run_cycle(self) -> list[SignalEvaluation]:
        """Refresh BTC leader first, then evaluate all configured active pairs across all 4 expiries."""
        self._cycle_count += 1
        force_htf = self._cycle_count == 1

        pair_specs = [TRADING_PAIRS[sym] for sym in self.settings.ACTIVE_PAIRS if sym in TRADING_PAIRS]

        btc_spec = TRADING_PAIRS.get("BTC/USDT")
        evaluations: list[SignalEvaluation] = []
        if btc_spec and btc_spec in pair_specs:
            try:
                btc_eval = await self.refresh_pair(
                    btc_spec, force_higher_tf=force_htf, target_expiry_sec=60
                )
                evaluations.append(btc_eval)
            except Exception as exc:
                logger.warning("Error refreshing BTC/USDT leader: %s", exc)
            remaining_specs = [p for p in pair_specs if p.symbol != "BTC/USDT"]
        else:
            remaining_specs = pair_specs

        results = await asyncio.gather(
            *(self.refresh_pair(spec, force_higher_tf=force_htf, target_expiry_sec=60) for spec in remaining_specs),
            return_exceptions=True,
        )

        for item in results:
            if isinstance(item, SignalEvaluation):
                evaluations.append(item)
            elif isinstance(item, Exception):
                logger.warning("Error refreshing pair during MarketWorker cycle: %s", item)

        for item in evaluations:
            if (
                self.on_strong_signal is not None
                and item.is_tradable
                and item.score >= self.settings.STRONG_SIGNAL_SCORE
            ):
                can_send = await self.cache.can_dispatch_auto_alert(
                    item.pair, self.settings.SIGNAL_COOLDOWN_SECONDS
                )
                if can_send:
                    try:
                        await self.on_strong_signal(item)
                    except Exception as exc:
                        logger.warning("VIP auto-alert dispatch failed for %s: %s", item.pair, exc)

        return evaluations

    def stop(self) -> None:
        """Signal the MarketWorker loop to stop."""
        self._stop_event.set()

    async def run(self) -> None:
        """Background MarketWorker loop refreshing live klines, OBI, aggTrades, and scores every 15s."""
        self._stop_event.clear()
        logger.info(
            "MarketWorker started for %d active pairs (poll=%ds)",
            len(self.settings.ACTIVE_PAIRS),
            self.settings.MARKET_POLL_INTERVAL_SECONDS,
        )
        await self.run_cycle()

        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=float(self.settings.MARKET_POLL_INTERVAL_SECONDS),
                )
            except asyncio.TimeoutError:
                await self.run_cycle()

        await self.fetcher.close()
        logger.info("MarketWorker stopped")
