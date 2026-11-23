"""Manual watchlist: the stocks (and the side to trade them) that the user picked by hand.

Stored in Mongo `watchlist` (one doc per symbol). Used when `selection_mode == "watchlist"`: the bot skips the 08:30
screener and the Nifty regime, and runs the unchanged F1/F2/F3 filters on exactly these stocks from the start time.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal

from ..db import db

Side = Literal["BUY", "SELL"]


class WatchlistError(ValueError):
    """Bad input (unknown symbol, bad side ...). The API turns this into a 400."""


def normalize_symbol(raw: str) -> str:
    """'nse:reliance.ns' / 'RELIANCE-EQ' / ' reliance ' -> 'RELIANCE'."""
    s = (raw or "").strip().upper()
    s = re.sub(r"^(NSE|BSE)[:\s]+", "", s)
    s = re.sub(r"(\.NS|\.NSE|-EQ)$", "", s)
    return s.strip()


def normalize_side(raw: str) -> Side:
    s = (raw or "").strip().upper()
    if s not in ("BUY", "SELL"):
        raise WatchlistError("Side must be BUY or SELL")
    return s  # type: ignore[return-value]


async def _instruments() -> dict[str, tuple[str, str]]:
    from ..execution import angel
    try:
        return await angel.symbol_tokens()
    except Exception as e:  # noqa: BLE001
        raise WatchlistError(f"Could not load the NSE stock list to validate the symbol: {e}") from e


async def search(q: str, limit: int = 12) -> list[dict]:
    """Symbols matching `q`: exact match first, then prefix, then substring."""
    q = normalize_symbol(q)
    if not q:
        return []
    inst = await _instruments()
    exact, prefix, contains = [], [], []
    for sym in inst:
        if sym == "NIFTY50":
            continue
        if sym == q:
            exact.append(sym)
        elif sym.startswith(q):
            prefix.append(sym)
        elif q in sym:
            contains.append(sym)
    out = exact + sorted(prefix) + sorted(contains)
    return [{"symbol": s} for s in out[:limit]]


async def list_items() -> list[dict]:
    cur = db().watchlist.find({}).sort("added_at", 1)
    return [{"symbol": d["symbol"], "side": d["side"], "name": d.get("name"), "added_at": d.get("added_at")}
            async for d in cur]


async def validate_entry(symbol: str, side: str) -> tuple[str, Side]:
    """Normalise + check that `symbol` is a real NSE equity. Returns (symbol, side)."""
    sym, sd = normalize_symbol(symbol), normalize_side(side)
    if not sym:
        raise WatchlistError("Enter a stock symbol")
    inst = await _instruments()
    if sym == "NIFTY50" or sym not in inst:
        raise WatchlistError(f"'{sym}' is not a tradable NSE equity symbol (use the NSE symbol, e.g. RELIANCE, M&M, BAJAJ-AUTO)")
    return sym, sd


async def add_item(symbol: str, side: str) -> dict:
    """Add the stock, or change its side when it is already on the list."""
    sym, sd = await validate_entry(symbol, side)
    name = None
    try:
        from ..data.universe import get_universe
        name = next((u.get("name") for u in await get_universe() if u["symbol"] == sym), None)
    except Exception:  # noqa: BLE001
        pass
    await db().watchlist.update_one(
        {"symbol": sym},
        {"$set": {"symbol": sym, "side": sd, "name": name},
         "$setOnInsert": {"added_at": datetime.now(timezone.utc)}},
        upsert=True)
    return {"symbol": sym, "side": sd, "name": name}


async def remove_item(symbol: str) -> bool:
    res = await db().watchlist.delete_one({"symbol": normalize_symbol(symbol)})
    return res.deleted_count > 0


async def clear_items() -> int:
    res = await db().watchlist.delete_many({})
    return res.deleted_count
