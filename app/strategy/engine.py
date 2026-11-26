"""Live strategy engine: 08:30 scan -> 09:30 regime -> 5-min evaluations -> exits -> 15:15 square-off."""
from __future__ import annotations

import asyncio
import logging
import time as pytime
from datetime import datetime, time, timezone

import pandas as pd

from ..core.events import hub, log_event
from ..core import watchlist
from ..core.state import get_params, get_runtime, update_runtime
from ..data.market_data import completed_5m, market_data, now_ist
from ..data.universe import NIFTY_INDEX, get_universe, refresh_fundamentals
from ..db import clean, db
from ..execution.order_manager import order_manager, today_str
from .evaluator import evaluate, prepare_day
from .filters import decide_regime, exit_signal_5m, month_extreme_flags, pick_candidates
from .params import StrategyParams

log = logging.getLogger("engine")


def _t(s: str) -> time:
    return datetime.strptime(s, "%H:%M").time()


def market_open_now() -> bool:
    n = now_ist()
    return n.weekday() < 5 and time(9, 15) <= n.time() <= time(15, 30)


def is_active(session: dict | None, side: str, p: StrategyParams) -> bool:
    """Is `side` tradable today? Watchlist mode: always (once started), unless that side is switched off in settings.
    Screener mode: only the side chosen by the Nifty regime."""
    regime = (session or {}).get("regime")
    if regime == "WATCHLIST":
        return side in p.sides_enabled
    return side == regime


def with_forming_bar(bars_all: pd.DataFrame, price: float, now: pd.Timestamp) -> pd.DataFrame:
    """Completed 5m bars + the still-forming bar updated with the latest tick (open/high/low from the provider's partial
    bar when it has one, else seeded by the tick; close = tick price)."""
    done = completed_5m(bars_all, now)
    t0 = now.floor("5min")
    if bars_all is not None and not bars_all.empty and t0 in bars_all.index:
        b = bars_all.loc[t0]
        o, h, l, v = float(b["open"]), float(b["high"]), float(b["low"]), float(b["volume"])
    else:
        o = h = l = price
        v = 0.0
    row = pd.DataFrame([{"open": o, "high": max(h, price), "low": min(l, price), "close": price, "volume": v}],
                       index=pd.DatetimeIndex([t0]))
    return pd.concat([done, row])


def tick_evaluate(daily: pd.DataFrame, bars_all: pd.DataFrame, price: float, now: pd.Timestamp, side: str | None,
                  open_side: str | None, p: StrategyParams, prep: dict | None,
                  reentry_after: pd.Timestamp | None = None, entry_ts: pd.Timestamp | None = None) -> dict:
    """Pure: F1/F2/F3 for candidate `side` and the exit flip for an open position.
    With filter3.wait_for_candle_close, both the F3 entry check and the exit flip use CLOSED 5m candles only, so a
    flip that disappears before the candle closes neither exits the trade nor lets it re-enter on the next tick."""
    hist = with_forming_bar(bars_all, price, now)
    closed = completed_5m(bars_all, now) if p.filter3.wait_for_candle_close else None
    out: dict = {"hist": hist, "res": None, "exit": False}
    if side and prep is not None:
        out["res"] = evaluate(daily, hist, now.date(), side, p, prep, closed, reentry_after)
    if open_side:
        xb = closed if closed is not None else hist
        flip, _ = exit_signal_5m(xb.iloc[-300:], open_side, p.filter3)
        # the flip must be on a candle that closed after the entry (never exit on the candle we entered from)
        fresh = entry_ts is None or (not xb.empty and xb.index[-1] + pd.Timedelta(minutes=5) > entry_ts)
        out["exit"] = bool(flip and fresh)
    return out


def _entry_ts(pos: dict) -> pd.Timestamp:
    et = pd.Timestamp(pos["entry_time"])
    return (et if et.tzinfo else et.tz_localize("UTC")).tz_convert("Asia/Kolkata")


class Engine:
    def __init__(self):
        self.ltps: dict[str, float] = {}
        self._prep: dict[str, dict] = {}          # symbol -> prepare_day result (today)
        self._prep_date: str | None = None
        self._busy = asyncio.Lock()
        self._ltp_task: asyncio.Task | None = None
        self.status = {"last_scan": None, "last_regime": None, "last_eval": None, "last_ltp": None,
                       "eval_mode": "tick", "tick_active": False, "last_tick_eval": None, "tick_evals": 0}
        # ---- per-tick evaluation state
        self._pcache: tuple[float, StrategyParams | None] = (0.0, None)
        self._scache: tuple[float, dict | None] = (0.0, None)
        self._tick_cands: dict[str, str] = {}      # symbol -> side (today's active candidates)
        self._tick_pos: set[str] = set()           # symbols with an open position
        self._tick_last: dict[str, float] = {}
        self._tick_busy: set[str] = set()
        self._tick_written: dict[str, tuple[float, tuple]] = {}

    # ------------------------------------------------------------------------------ session doc
    async def session(self, date: str | None = None) -> dict | None:
        return await db().daily_sessions.find_one({"date": date or today_str()})

    async def _save_session(self, **fields) -> dict:
        d = today_str()
        await db().daily_sessions.update_one({"date": d}, {"$set": {"date": d, **fields}}, upsert=True)
        s = await self.session(d)
        await hub.broadcast("session", clean(s))
        return s

    # ------------------------------------------------------------------------------ 08:30 scan
    async def pre_market_scan(self) -> dict:
        async with self._busy:
            p = await get_params()
            await log_event("info", "scan", "Pre-market scan started")
            universe = await get_universe()
            shares = await refresh_fundamentals()
            sem = asyncio.Semaphore(6)

            async def one(u):
                async with sem:
                    try:
                        d = await market_data.completed_daily(u["symbol"])
                        flags = month_extreme_flags(d, p.scan)
                        sh = shares.get(u["symbol"])
                        mcap = sh * flags["last_close"] if sh and flags.get("last_close") else None
                        return {"symbol": u["symbol"], "name": u.get("name"), "industry": u.get("industry"),
                                "market_cap": mcap, "market_cap_cr": round(mcap / 1e7) if mcap else None, **flags}
                    except Exception as e:  # noqa: BLE001
                        log.warning("scan %s failed: %s", u["symbol"], e)
                        return None
            rows = [r for r in await asyncio.gather(*[one(u) for u in universe]) if r]
            buys, sells = pick_candidates(rows, p.scan.top_n)
            for i, r in enumerate(buys):
                r.update(rank=i + 1, side="BUY")
            for i, r in enumerate(sells):
                r.update(rank=i + 1, side="SELL")
            s = await self._save_session(buy_candidates=buys, sell_candidates=sells, scanned_at=datetime.now(timezone.utc),
                                         scan_universe_size=len(rows),
                                         month_high_count=sum(r["month_high"] for r in rows),
                                         month_low_count=sum(r["month_low"] for r in rows))
            self._prep, self._prep_date = {}, None
            self.status["last_scan"] = datetime.now(timezone.utc)
            await log_event("info", "scan", f"Scan done: BUY {[r['symbol'] for r in buys]} | SELL {[r['symbol'] for r in sells]}")
            return s

    # ------------------------------------------------------------------------------ watchlist mode (no scan, no regime)
    async def sync_watchlist(self) -> dict:
        """Copy the manual watchlist into today's session as the BUY / SELL candidate lists (no regime is decided)."""
        items = await watchlist.list_items()

        def cand(i: dict) -> dict:
            return {"symbol": i["symbol"], "name": i.get("name"), "side": i["side"], "source": "watchlist"}
        buys = [cand(i) for i in items if i["side"] == "BUY"]
        sells = [cand(i) for i in items if i["side"] == "SELL"]
        return await self._save_session(buy_candidates=buys, sell_candidates=sells, mode="watchlist",
                                        watchlist_synced_at=datetime.now(timezone.utc))

    async def start_watchlist(self) -> dict:
        """The 09:30 start in watchlist mode: lock in today's watchlist and let the filters / entries run."""
        s = await self.sync_watchlist()
        now = datetime.now(timezone.utc)
        s = await self._save_session(regime="WATCHLIST", regime_at=now, started_at=now)
        self.status["last_regime"] = now
        buys = [c["symbol"] for c in s.get("buy_candidates", [])]
        sells = [c["symbol"] for c in s.get("sell_candidates", [])]
        if buys or sells:
            await log_event("info", "engine", f"Bot started - watching BUY {buys} | SELL {sells}")
        else:
            await log_event("warning", "engine", "Bot started but the watchlist is empty - add stocks on the Watchlist page")
        await hub.broadcast("regime_decided", {"regime": "WATCHLIST", "change": None})
        return s

    # ------------------------------------------------------------------------------ 09:30 regime
    async def decide_regime(self) -> dict:
        p = await get_params()
        s = await self.session() or await self.pre_market_scan()
        daily = await market_data.completed_daily(NIFTY_INDEX, force=True)
        prev_close = float(daily["close"].iloc[-1])
        bars = completed_5m(await market_data.intraday_5m(NIFTY_INDEX, days=3, ttl=0))
        today = bars[bars.index.date == now_ist().date()]
        cutoff = pd.Timestamp.combine(now_ist().date(), _t(p.regime.decision_time)).tz_localize("Asia/Kolkata")
        upto = today[today.index + pd.Timedelta(minutes=5) <= cutoff]
        if not upto.empty:
            price, src = float(upto["close"].iloc[-1]), f"5m close {upto.index[-1].strftime('%H:%M')}"
        else:
            ltp = (await market_data.ltp([NIFTY_INDEX])).get(NIFTY_INDEX)
            if ltp is None:
                await log_event("warning", "regime", "Nifty price unavailable — regime not decided")
                return s
            price, src = ltp, "LTP"
        change = round(price - prev_close, 2)
        regime = decide_regime(change, p.regime)
        if regime in ("BUY", "SELL") and regime not in p.sides_enabled:
            regime = "NO_TRADE"
        s = await self._save_session(nifty_prev_close=prev_close, nifty_price=price, nifty_change=change,
                                     nifty_price_source=src, regime=regime, regime_rule=p.regime.rule,
                                     regime_threshold=p.regime.threshold_points,
                                     regime_at=datetime.now(timezone.utc))
        self.status["last_regime"] = datetime.now(timezone.utc)
        await log_event("info", "regime", f"Nifty {price:.2f} vs prev {prev_close:.2f} = {change:+.2f} pts -> {regime} day")
        await hub.broadcast("regime_decided", {"regime": regime, "change": change})
        return s

    # ------------------------------------------------------------------------------ candidates
    async def active_candidates(self, s: dict | None = None, p: StrategyParams | None = None) -> list[dict]:
        s = s or await self.session()
        if not s:
            return []
        regime = s.get("regime")
        if regime == "WATCHLIST":
            p = p or await get_params()
            return [c for c in s.get("buy_candidates", []) + s.get("sell_candidates", []) if is_active(s, c["side"], p)]
        if regime == "BUY":
            return s.get("buy_candidates", [])
        if regime == "SELL":
            return s.get("sell_candidates", [])
        return []

    async def _prepare(self, symbol: str, side: str, p) -> dict:
        d = today_str()
        if self._prep_date != d:
            self._prep, self._prep_date = {}, d
        key = f"{symbol}|{side}"
        if key not in self._prep:
            daily = await market_data.completed_daily(symbol)
            bars = completed_5m(await market_data.intraday_5m(symbol, days=10))
            before = bars[bars.index.date < now_ist().date()]
            self._prep[key] = prepare_day(daily, before, side, p)
        return self._prep[key]

    # ------------------------------------------------------------------------------ evaluation
    async def evaluate_all(self, allow_orders: bool = True, include_inactive: bool = False) -> list[dict]:
        """Evaluate filters for today's active candidates (or all 6 with include_inactive)."""
        async with self._busy:
            p = await get_params()
            s = await self.session()
            if not s:
                return []
            cands = (s.get("buy_candidates", []) + s.get("sell_candidates", [])) if include_inactive \
                else await self.active_candidates(s, p)
            results = []
            for c in cands:
                sym, side = c["symbol"], c["side"]
                prep: dict = {}
                try:
                    prep = await self._prepare(sym, side, p)
                    daily = await market_data.completed_daily(sym)
                    bars = completed_5m(await market_data.intraday_5m(sym, days=10))
                    res = evaluate(daily, bars, now_ist().date(), side, p, prep,
                                   reentry_after=await self._reentry_after(sym))
                except Exception as e:  # noqa: BLE001
                    log.exception("evaluate %s", sym)
                    res = {"F1": {"status": "ERROR", "reason": str(e)}, "F2": {"status": "ERROR", "reason": str(e)},
                           "F3": {"status": "ERROR", "reason": str(e)}, "all_passed": False, "price": None}
                active = is_active(s, side, p)
                doc = {"date": today_str(), "symbol": sym, "side": side, "active": active, **res,
                       "setup": prep.get("setup"), "poc": prep.get("poc"),
                       "evaluated_at": datetime.now(timezone.utc)}
                await db().filter_states.update_one({"date": doc["date"], "symbol": sym}, {"$set": doc}, upsert=True)
                await db().filter_history.insert_one({k: doc[k] for k in ("date", "symbol", "side", "all_passed", "price")}
                                                     | {"ts": doc["evaluated_at"],
                                                        "F1": res["F1"]["status"], "F2": res["F2"]["status"],
                                                        "F3": res["F3"]["status"]})
                await hub.broadcast("filter_update", clean(doc))
                results.append(doc)

                if (allow_orders and active and res["all_passed"] and market_open_now()
                        and now_ist().time() < _t(p.risk.last_entry_time)):
                    price = self.ltps.get(sym) or res["price"]
                    await order_manager.enter(sym, side, price, context=res)
            await self._check_exits(p)
            self.status["last_eval"] = datetime.now(timezone.utc)
            return results

    async def _check_exits(self, p) -> None:
        for pos in await order_manager.open_positions():
            try:
                bars = completed_5m(await market_data.intraday_5m(pos["symbol"], days=10))
                flip, info = exit_signal_5m(bars.iloc[-300:], pos["side"], p.filter3)
                entry_ts = _entry_ts(pos)
                if flip and not bars.empty and bars.index[-1] + pd.Timedelta(minutes=5) > entry_ts:
                    price = self.ltps.get(pos["symbol"]) or float(bars["close"].iloc[-1])
                    await order_manager.exit(pos, price, f"Chandelier 5m {'SELL' if pos['side'] == 'BUY' else 'BUY'} signal")
            except Exception as e:  # noqa: BLE001
                log.warning("exit check %s failed: %s", pos["symbol"], e)

    async def _reentry_after(self, symbol: str) -> pd.Timestamp | None:
        """Last exit time of `symbol` today (IST) - F3 then needs a fresh signal after it before re-entering."""
        t = await order_manager.last_exit_time(symbol)
        return pd.Timestamp(t).tz_convert("Asia/Kolkata") if t else None

    # ------------------------------------------------------------------------------ LTP loop
    async def ltp_tick(self) -> None:
        s = await self.session()
        syms = {NIFTY_INDEX}
        if s:
            syms |= {c["symbol"] for c in s.get("buy_candidates", []) + s.get("sell_candidates", [])}
        syms |= {p["symbol"] for p in await order_manager.open_positions()}
        ltps = await market_data.ltp(sorted(syms))
        if not ltps:
            return
        self.ltps.update(ltps)
        self.status["last_ltp"] = datetime.now(timezone.utc)
        positions = await order_manager.mark_to_market(ltps)
        await self._refresh_tick_state(s, positions)
        p = await get_params()
        pnl = await order_manager.day_pnl()
        await hub.broadcast("tick", {"ltp": ltps, "pnl": pnl, "positions": clean(await order_manager.open_positions())})
        # daily loss limit
        if p.risk.daily_loss_limit > 0 and pnl["total"] <= -p.risk.daily_loss_limit:
            rt = await get_runtime()
            if rt.get("halted_date") != today_str():
                await update_runtime(halted_date=today_str())
                await log_event("warning", "risk", f"Daily loss limit hit ({pnl['total']}). Squaring off & halting.")
                await order_manager.square_off_all("Daily loss limit", self.ltps)

    async def snapshot_pnl(self) -> None:
        pnl = await order_manager.day_pnl()
        await db().pnl_snapshots.insert_one({"date": today_str(), "ts": datetime.now(timezone.utc), **pnl})

    async def ltp_loop(self, interval: float) -> None:
        last_snap = 0.0
        while True:
            try:
                if market_open_now() or await order_manager.open_positions():
                    await self.ltp_tick()
                    if asyncio.get_event_loop().time() - last_snap > 60 and market_open_now():
                        await self.snapshot_pnl()
                        last_snap = asyncio.get_event_loop().time()
            except Exception as e:  # noqa: BLE001
                log.warning("ltp loop: %s", e)
            await asyncio.sleep(interval if market_open_now() else 30)

    def start_ltp_loop(self, interval: float) -> None:
        if self._ltp_task is None or self._ltp_task.done():
            self._ltp_task = asyncio.create_task(self.ltp_loop(interval))

    # ------------------------------------------------------------------------------ per-tick evaluation
    async def _params_cached(self) -> StrategyParams:
        t, p = self._pcache
        if p is None or pytime.monotonic() - t > 5:
            p = await get_params()
            self._pcache = (pytime.monotonic(), p)
        return p

    async def _session_cached(self) -> dict | None:
        t, v = self._scache
        if pytime.monotonic() - t > 5:
            v = await self.session()
            self._scache = (pytime.monotonic(), v)
        return v

    def attach_tick_feed(self) -> None:
        """Hook the Angel WebSocket so every tick can trigger an evaluation."""
        from ..execution import angel
        angel.feed_ws.on_tick = self.on_tick

    async def _refresh_tick_state(self, session: dict | None, positions: list[dict]) -> None:
        p = await self._params_cached()
        from ..execution import angel
        active = p.eval_mode == "tick" and angel.feed_ws.connected
        self.status["eval_mode"] = p.eval_mode
        self.status["tick_active"] = active
        self._tick_cands = {c["symbol"]: c["side"] for c in await self.active_candidates(session, p)}
        self._tick_pos = {x["symbol"] for x in positions}
        self.attach_tick_feed()

    def on_tick(self, symbol: str, price: float) -> None:
        """Called by the WebSocket for every tick (sync, cheap). Spawns a throttled evaluation task."""
        self.ltps[symbol] = price
        if symbol not in self._tick_cands and symbol not in self._tick_pos:
            return
        if not self.status.get("tick_active") or symbol in self._tick_busy or not market_open_now():
            return
        now = pytime.monotonic()
        gap = self._pcache[1].tick_interval_sec if self._pcache[1] else 1.0
        if now - self._tick_last.get(symbol, 0.0) < gap:
            return
        self._tick_last[symbol] = now
        self._tick_busy.add(symbol)
        asyncio.get_running_loop().create_task(self._tick_eval(symbol, price))

    async def _tick_eval(self, symbol: str, price: float) -> None:
        try:
            p = await self._params_cached()
            if p.eval_mode != "tick":
                return
            s = await self._session_cached()
            side = self._tick_cands.get(symbol)
            open_pos = next((x for x in await order_manager.open_positions() if x["symbol"] == symbol), None)
            open_side = open_pos["side"] if open_pos else None
            if not side and not open_side:
                return
            now = now_ist()
            prep = await self._prepare(symbol, side, p) if side else None
            daily = await market_data.completed_daily(symbol)
            bars = await market_data.intraday_5m(symbol, days=10, ttl=30)
            reentry = await self._reentry_after(symbol) if side and not open_side else None
            out = await asyncio.to_thread(tick_evaluate, daily, bars, price, now, side, open_side, p, prep,
                                          reentry, _entry_ts(open_pos) if open_pos else None)
            res = out["res"]
            self.status["last_tick_eval"] = datetime.now(timezone.utc)
            self.status["tick_evals"] += 1

            if res is not None:
                active = is_active(s, side, p)
                await self._persist_tick(symbol, side, active, res, prep or {})
                if (active and res["all_passed"] and not open_side and now.time() < _t(p.risk.last_entry_time)
                        and now.time() >= _t(p.run_start_time)):
                    ok, _why = await order_manager.can_enter(symbol)   # silent pre-check (no log spam per tick)
                    if ok:
                        await log_event("info", "engine", f"{symbol}: all filters passed on tick @ {price:.2f}")
                        await order_manager.enter(symbol, side, price, context=res)
            if open_side and out["exit"]:
                pos = next((x for x in await order_manager.open_positions() if x["symbol"] == symbol), None)
                if pos:
                    await order_manager.exit(pos, price, f"Chandelier 5m {'SELL' if open_side == 'BUY' else 'BUY'} signal (tick)")
        except Exception as e:  # noqa: BLE001
            log.warning("tick eval %s failed: %s", symbol, e)
        finally:
            self._tick_busy.discard(symbol)

    async def _persist_tick(self, symbol: str, side: str, active: bool, res: dict, prep: dict) -> None:
        """Store + broadcast the latest filter state (on change, else at most every 3 s)."""
        sig = (res["F1"]["status"], res["F2"]["status"], res["F3"]["status"], res["all_passed"])
        last_t, last_sig = self._tick_written.get(symbol, (0.0, ()))
        now = pytime.monotonic()
        if sig == last_sig and now - last_t < 3:
            return
        self._tick_written[symbol] = (now, sig)
        doc = {"date": today_str(), "symbol": symbol, "side": side, "active": active, **res,
               "setup": prep.get("setup"), "poc": prep.get("poc"), "evaluated_at": datetime.now(timezone.utc),
               "source": "tick"}
        await db().filter_states.update_one({"date": doc["date"], "symbol": symbol}, {"$set": doc}, upsert=True)
        if sig != last_sig:
            await db().filter_history.insert_one(
                {k: doc[k] for k in ("date", "symbol", "side", "all_passed", "price")}
                | {"ts": doc["evaluated_at"], "F1": sig[0], "F2": sig[1], "F3": sig[2], "source": "tick"})
        await hub.broadcast("filter_update", clean(doc))

    # ------------------------------------------------------------------------------ square-off & EOD
    async def square_off(self, reason: str = "Time square-off") -> int:
        if not self.ltps:
            await self.ltp_tick()
        n = await order_manager.square_off_all(reason, self.ltps)
        await log_event("info", "engine", f"{reason}: closed {n} position(s)")
        return n

    async def end_of_day(self) -> None:
        pnl = await order_manager.day_pnl()
        await self._save_session(eod_pnl=pnl, eod_at=datetime.now(timezone.utc))
        await log_event("info", "engine", f"EOD: {pnl}")


engine = Engine()
