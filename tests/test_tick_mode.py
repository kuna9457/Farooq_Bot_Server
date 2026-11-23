import asyncio
import struct

import numpy as np
import pandas as pd

from app.execution.angel import AngelFeed
from app.strategy.engine import Engine, tick_evaluate, with_forming_bar
from app.strategy.evaluator import prepare_day
from app.strategy.params import StrategyParams

IST = "Asia/Kolkata"


def _bars(n_days=6, up=True):
    idx = []
    for d in pd.bdate_range("2026-11-09", periods=n_days, tz=IST):
        idx += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=15), d + pd.Timedelta(hours=15, minutes=25), freq="5min"))
    n = len(idx)
    base = 100 + (np.arange(n) * 0.05 if up else -np.arange(n) * 0.05) + np.sin(np.arange(n) / 7)
    return pd.DataFrame({"open": base - 0.1, "high": base + 0.4, "low": base - 0.4, "close": base, "volume": 1000.0}, index=pd.DatetimeIndex(idx))


def test_forming_bar_uses_tick_and_provider_partial():
    bars = _bars()
    now = pd.Timestamp("2026-11-16 10:12:30", tz=IST)           # inside the 10:10 bucket
    out = with_forming_bar(bars, 150.0, now)
    last = out.iloc[-1]
    assert out.index[-1] == pd.Timestamp("2026-11-16 10:10", tz=IST)
    assert last["close"] == 150.0 and last["high"] >= 150.0
    assert (out.index[:-1] < out.index[-1]).all() and out.index.is_unique
    # no provider bar for the bucket -> seeded from the tick
    out2 = with_forming_bar(bars[bars.index < pd.Timestamp("2026-11-16 10:10", tz=IST)], 77.0, now)
    assert out2.iloc[-1][["open", "high", "low", "close"]].tolist() == [77.0, 77.0, 77.0, 77.0]


def test_tick_evaluate_runs_filters_on_forming_candle():
    bars = _bars()
    daily = bars.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    daily.index = daily.index.tz_localize(None).tz_localize(IST)
    p = StrategyParams()
    day = pd.Timestamp("2026-11-16", tz=IST)
    prep = prepare_day(daily[daily.index < day], bars[bars.index < day], "BUY", p)
    now = pd.Timestamp("2026-11-16 11:02:10", tz=IST)
    out = tick_evaluate(daily[daily.index < day], bars[bars.index < now.floor("5min")], 123.4, now, "BUY", "BUY", p, prep)
    assert set(out["res"]) >= {"F1", "F2", "F3", "all_passed", "price"}
    assert out["res"]["price"] == 123.4                       # F2 sees the live tick price
    assert isinstance(out["exit"], bool) and out["hist"].iloc[-1]["close"] == 123.4


def test_angel_feed_fires_on_tick_callback():
    f = AngelFeed()
    f._by_token["3045"] = "SBIN"
    got = []
    f.on_tick = lambda s, px: got.append((s, px))
    f._on_binary(struct.pack("<bb25sqqq", 1, 1, b"3045", 7, 1700000000000, 81234))
    assert got == [("SBIN", 812.34)]


def test_engine_on_tick_throttle_and_filter(monkeypatch):
    async def run():
        e = Engine()
        calls = []

        async def fake(sym, px):
            calls.append((sym, px))
            e._tick_busy.discard(sym)
        monkeypatch.setattr(e, "_tick_eval", fake)
        monkeypatch.setattr("app.strategy.engine.market_open_now", lambda: True)
        e.status["tick_active"] = True
        e._tick_cands = {"SBIN": "BUY"}
        e._pcache = (0.0, StrategyParams(tick_interval_sec=1.0))
        e.on_tick("INFY", 10.0)        # not a candidate -> ignored
        e.on_tick("SBIN", 800.0)
        e.on_tick("SBIN", 801.0)       # inside throttle window -> dropped
        await asyncio.sleep(0.05)
        assert calls == [("SBIN", 800.0)]
        e.status["tick_active"] = False
        e._tick_last.clear()
        e.on_tick("SBIN", 802.0)       # tick mode inactive (no websocket) -> ignored
        await asyncio.sleep(0.05)
        assert len(calls) == 1
    asyncio.run(run())


def test_f3_waits_for_candle_close_even_in_tick_mode():
    bars = _bars()
    daily = bars.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    daily.index = daily.index.tz_localize(None).tz_localize(IST)
    day = pd.Timestamp("2026-11-16", tz=IST)
    now = pd.Timestamp("2026-11-16 11:02:10", tz=IST)           # the 11:00 candle is still forming
    seen = {}
    for wait in (True, False):
        p = StrategyParams(filter3={"wait_for_candle_close": wait})
        prep = prepare_day(daily[daily.index < day], bars[bars.index < day], "BUY", p)
        out = tick_evaluate(daily[daily.index < day], bars[bars.index < now.floor("5min")], 123.4, now, "BUY", None, p, prep)
        seen[wait] = out["res"]["F3"]["values"]["candle_time"]
        assert out["res"]["price"] == 123.4                     # F2 keeps using the live tick either way
    assert seen[True].startswith("2026-11-16T10:55")            # last COMPLETED candle
    assert seen[False].startswith("2026-11-16T11:00")           # the forming candle
