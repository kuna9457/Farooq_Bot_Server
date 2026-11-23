import asyncio

import pytest
from mongomock_motor import AsyncMongoMockClient

from app import db as dbmod
from app.core import watchlist as wl
from app.strategy.engine import Engine, is_active
from app.strategy.params import StrategyParams

FAKE_INSTRUMENTS = {"RELIANCE": ("2885", "RELIANCE-EQ"), "TCS": ("11536", "TCS-EQ"), "M&M": ("2031", "M&M-EQ"),
                    "BAJAJ-AUTO": ("16669", "BAJAJ-AUTO-EQ"), "NIFTY50": ("99926000", "Nifty 50")}


@pytest.fixture()
def mem_db(monkeypatch):
    monkeypatch.setattr(dbmod, "_db", AsyncMongoMockClient(tz_aware=True)["t"])

    async def fake():
        return FAKE_INSTRUMENTS
    monkeypatch.setattr(wl, "_instruments", fake)


def test_defaults_are_watchlist_mode_starting_0930():
    p = StrategyParams()
    assert p.selection_mode == "watchlist" and p.run_start_time == "09:30"
    s = StrategyParams(selection_mode="screener")
    assert s.run_start_time == s.regime.decision_time == "09:30"
    # params saved before this feature existed still load, and land in watchlist mode
    old = StrategyParams(**{k: v for k, v in StrategyParams().model_dump().items() if k not in ("selection_mode", "start_time")})
    assert old.selection_mode == "watchlist"


def test_normalize_symbol_and_side():
    assert wl.normalize_symbol(" nse:reliance.ns ") == "RELIANCE"
    assert wl.normalize_symbol("TCS-EQ") == "TCS"
    assert wl.normalize_symbol("m&m") == "M&M"
    assert wl.normalize_side("buy") == "BUY"
    with pytest.raises(wl.WatchlistError):
        wl.normalize_side("HOLD")


def test_add_validate_change_side_remove(mem_db):
    async def run():
        assert (await wl.add_item("reliance", "buy"))["symbol"] == "RELIANCE"
        await wl.add_item("M&M", "SELL")
        with pytest.raises(wl.WatchlistError):
            await wl.add_item("NOTASTOCK", "BUY")
        with pytest.raises(wl.WatchlistError):
            await wl.add_item("NIFTY50", "BUY")
        await wl.add_item("RELIANCE", "SELL")                      # same stock again -> side changes, no duplicate
        items = {i["symbol"]: i["side"] for i in await wl.list_items()}
        assert items == {"RELIANCE": "SELL", "M&M": "SELL"}
        assert await wl.remove_item("m&m") and not await wl.remove_item("M&M")
        assert [r["symbol"] for r in await wl.search("rel")] == ["RELIANCE"]
        assert [r["symbol"] for r in await wl.search("bajaj")] == ["BAJAJ-AUTO"]
        assert await wl.clear_items() == 1
    asyncio.run(run())


def test_engine_watchlist_start_activates_both_sides(mem_db):
    async def run():
        eng = Engine()
        await wl.add_item("RELIANCE", "BUY")
        await wl.add_item("TCS", "SELL")
        s = await eng.sync_watchlist()
        assert [c["symbol"] for c in s["buy_candidates"]] == ["RELIANCE"]
        assert [c["symbol"] for c in s["sell_candidates"]] == ["TCS"]
        assert not s.get("regime")                                  # nothing is tradable before the 09:30 start
        assert await eng.active_candidates(s, StrategyParams()) == []

        s = await eng.start_watchlist()
        assert s["regime"] == "WATCHLIST" and s["started_at"]
        p = StrategyParams()
        assert {c["symbol"] for c in await eng.active_candidates(s, p)} == {"RELIANCE", "TCS"}   # no Nifty-point rule
        # a stock added after the start is picked up straight away
        await wl.add_item("M&M", "BUY")
        s = await eng.sync_watchlist()
        assert s["regime"] == "WATCHLIST"
        assert {c["symbol"] for c in await eng.active_candidates(s, p)} == {"RELIANCE", "TCS", "M&M"}
        # the Settings switch that disables a side is still respected
        p_buy_only = StrategyParams(sides_enabled=["BUY"])
        assert {c["symbol"] for c in await eng.active_candidates(s, p_buy_only)} == {"RELIANCE", "M&M"}
    asyncio.run(run())


def test_is_active_screener_still_follows_regime():
    p = StrategyParams(selection_mode="screener")
    assert is_active({"regime": "BUY"}, "BUY", p) and not is_active({"regime": "BUY"}, "SELL", p)
    assert not is_active({"regime": "NO_TRADE"}, "BUY", p) and not is_active(None, "BUY", p)
    assert is_active({"regime": "WATCHLIST"}, "SELL", p)


# ---------------------------------------------------------------------------------------------- backtest
from datetime import date  # noqa: E402

import pandas as pd  # noqa: E402

from app.backtest.engine import Backtester  # noqa: E402
from tests.test_tick_mode import IST, _bars  # noqa: E402


def _bt(wl, **params):
    bt = Backtester("rid", StrategyParams(**params), date(2026, 11, 13), date(2026, 11, 16), 1_000_000, wl)
    bt.symbols = [w["symbol"] for w in wl]
    bt.shares, bt.nifty5 = {}, pd.DataFrame()
    bt.bars5 = {"RELIANCE": _bars(up=True), "TCS": _bars(up=False)}
    bt.daily = {}
    for s, b in bt.bars5.items():
        d = b.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        d.index = d.index.tz_localize(None).tz_localize(IST)
        bt.daily[s] = d
    return bt


def test_backtest_watchlist_mode_uses_each_stocks_own_side_and_no_nifty():
    bt = _bt([{"symbol": "RELIANCE", "side": "BUY"}, {"symbol": "TCS", "side": "SELL"}])
    assert bt.watch_mode
    plan = bt.plan_days_watchlist()
    assert [d.isoformat() for d, *_ in plan] == ["2026-11-13", "2026-11-16"]          # only days inside the range
    bt.simulate(plan)                                                                   # no Nifty data needed
    assert [d["regime"] for d in bt.days] == ["WATCHLIST", "WATCHLIST"]
    day = bt.days[-1]
    assert day["nifty_change"] is None
    assert [c for c in day["buy_candidates"]] == ["RELIANCE"] and day["sell_candidates"] == ["TCS"]
    recs = {(s["symbol"], s["side"]): s for s in day["stocks"]}
    assert recs[("RELIANCE", "BUY")]["active"] and recs[("TCS", "SELL")]["active"]       # both sides trade on the same day
    assert recs[("RELIANCE", "BUY")]["F3"] is not None and recs[("TCS", "SELL")]["F3"] is not None   # filters really ran
    assert recs[("RELIANCE", "BUY")]["rank"] is None
    assert bt.metrics()["selection_mode"] == "watchlist"


def test_backtest_watchlist_respects_disabled_side_and_start_time():
    bt = _bt([{"symbol": "RELIANCE", "side": "BUY"}, {"symbol": "TCS", "side": "SELL"}], sides_enabled=["BUY"])
    bt.simulate(bt.plan_days_watchlist())
    recs = {s["symbol"]: s for s in bt.days[-1]["stocks"]}
    assert recs["TCS"]["active"] is False and "switched off" in recs["TCS"]["note"] and recs["TCS"]["F3"] is None
    # nothing is evaluated before the 09:30 start: the first evaluated bar closes at/after 09:30
    first = {"RELIANCE": recs["RELIANCE"]["F3"]["first_pass"]}
    assert first["RELIANCE"] is None or first["RELIANCE"] >= "09:30"


def test_backtest_watchlist_empty_list_is_rejected():
    async def prog(*_a):
        return None
    bt = Backtester("rid", StrategyParams(), date(2026, 11, 13), date(2026, 11, 16), 1_000_000, [])
    with pytest.raises(RuntimeError, match="watchlist is empty"):
        asyncio.run(bt.load(prog))


def test_backtest_screener_mode_unchanged_regime_picks_the_day_side():
    bt = Backtester("rid", StrategyParams(selection_mode="screener"), date(2026, 11, 16), date(2026, 11, 16), 1_000_000)
    assert not bt.watch_mode
    wl_bt = _bt([{"symbol": "RELIANCE", "side": "BUY"}, {"symbol": "TCS", "side": "SELL"}])
    bt.symbols, bt.shares, bt.bars5, bt.daily = wl_bt.symbols, {}, wl_bt.bars5, dict(wl_bt.daily)
    bt.nifty5 = _bars(up=True)                                    # Nifty barely moves (< 50 pts) -> literal rule = SELL day
    nd = bt.nifty5.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    nd.index = nd.index.tz_localize(None).tz_localize(IST)
    bt.daily["NIFTY50"] = nd
    cand = lambda s: {"symbol": s, "market_cap": 1e12, "last_close": 100.0, "month_high_level": 101.0, "month_low_level": 99.0}  # noqa: E731
    bt.simulate([(date(2026, 11, 16), [cand("RELIANCE")], [cand("TCS")], {"scanned": 2})])
    day = bt.days[0]
    assert day["regime"] == "SELL" and day["nifty_change"] is not None
    recs = {s["symbol"]: s for s in day["stocks"]}
    assert recs["TCS"]["active"] and not recs["RELIANCE"]["active"] and "SELL day" in recs["RELIANCE"]["note"]
    assert recs["TCS"]["rank"] == 1 and recs["TCS"]["market_cap_cr"] > 0
