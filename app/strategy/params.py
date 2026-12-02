"""All strategy parameters — editable from the Settings page, stored (versioned) in Mongo `strategy_config`."""
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class CEParams(BaseModel):
    length: int = 22
    mult: float = 3.0
    use_close: bool = True


class VPParams(BaseModel):
    # same inputs as TradingView's Fixed Range Volume Profile (FRVP)
    layout: Literal["rows", "ticks"] = "rows"      # Rows Layout: Number Of Rows | Ticks Per Row
    rows: int = 24                                 # Row Size (number of rows, or ticks per row when layout = "ticks")
    tick_size: float = 0.05                        # price value of one tick (NSE equities: 0.05)
    volume_mode: Literal["updown", "total", "delta"] = "updown"   # Volume: Up/Down | Total | Delta
    value_area_pct: float = 70.0                   # Value Area Volume


MASource = Literal["open", "high", "low", "close", "volume", "hl2", "hlc3", "ohlc4", "hlcc4"]
MAKind = Literal["SMA", "EMA", "SMMA", "RMA", "WMA", "VWMA"]


class MASpec(BaseModel):
    """One line of the TradingView "MA ribbon" indicator: on/off, type, source, length."""
    enabled: bool = True
    kind: MAKind = "SMA"
    source: MASource = "close"
    length: int = Field(default=20, ge=1, le=1000)


def _default_mas() -> list[MASpec]:
    return [MASpec(length=n) for n in (20, 50, 100, 200)]


class RibbonParams(BaseModel):
    mas: list[MASpec] = Field(default_factory=_default_mas)

    @model_validator(mode="before")
    @classmethod
    def _migrate_old(cls, v):
        # settings saved before per-MA options existed: {lengths, kind, source}
        if isinstance(v, dict) and "mas" not in v and any(k in v for k in ("lengths", "kind", "source")):
            return {"mas": [{"enabled": True, "kind": v.get("kind", "SMA"), "source": v.get("source", "close"),
                             "length": L} for L in v.get("lengths", [20, 50, 100, 200])]}
        return v

    @property
    def lengths(self) -> list[int]:
        return [m.length for m in self.mas if m.enabled]


class ScanParams(BaseModel):
    month_lookback_days: int = 20          # "new month high" = prev day's high >= highest high of last N sessions
    month_basis: Literal["high_low", "close"] = "high_low"
    top_n: int = 3


class RegimeParams(BaseModel):
    threshold_points: float = 50.0
    # literal  : change > +threshold -> BUY, else SELL           (client's wording)
    # symmetric: >= +threshold BUY, <= -threshold SELL, else NO_TRADE
    rule: Literal["literal", "symmetric"] = "literal"
    decision_time: str = "09:30"


class Filter1Params(BaseModel):
    enabled: bool = True
    timeframe: Literal["1W", "1D", "1M"] = "1W"
    years: int = 5
    ce: CEParams = Field(default_factory=CEParams)
    vp: VPParams = Field(default_factory=VPParams)
    use_heikin_ashi: bool = True


class Filter2Params(BaseModel):
    enabled: bool = True
    ce: CEParams = Field(default_factory=CEParams)
    ribbon: RibbonParams = Field(default_factory=RibbonParams)
    # candle values that must ALL be beyond the ribbon (above upper band for BUY / below lower band for SELL)
    candle_fields: list[Literal["open", "high", "low", "close"]] = Field(default_factory=lambda: ["open", "close"])
    setup_requires_fresh_signal: bool = False  # True: CE buy *signal* must print on the setup candle; False: CE BUY state
    setup_lookback_days: int = 10              # how old the setup candle may be
    use_heikin_ashi: bool = True


class Filter3Params(BaseModel):
    enabled: bool = True
    ce: CEParams = Field(default_factory=CEParams)
    vp: VPParams = Field(default_factory=VPParams)
    above_poc_rule: Literal["close", "open_close"] = "close"   # candle must close beyond POC ("close") or open AND close ("open_close")
    # True: F3 (5m Chandelier + POC) is judged only on COMPLETED 5-minute candles, even in tick mode; False: on the forming candle
    wait_for_candle_close: bool = True
    # after a trade in a stock exits, the next entry in that stock needs a NEW Chandelier signal in the trade direction
    # (printed after the exit) plus the POC close confirmation - not just the CE state still being on that side
    reentry_requires_new_signal: bool = True
    use_heikin_ashi: bool = True


class RiskParams(BaseModel):
    capital_per_trade: float = 100000.0
    max_open_positions: int = 3
    one_trade_per_stock_per_day: bool = False
    square_off_time: str = "15:15"
    last_entry_time: str = "14:45"
    daily_loss_limit: float = 5000.0          # stop new entries & square off when day P&L <= -limit (0 = off)
    slippage_pct: float = 0.02


class StrategyParams(BaseModel):
    # "watchlist": no 08:30 scan and no Nifty-regime rule - the user picks the stocks (and their side) by hand and the
    #              bot starts evaluating them at `start_time`.   "screener": the original scan + Nifty regime workflow.
    selection_mode: Literal["watchlist", "screener"] = "watchlist"
    start_time: str = "09:30"                  # watchlist mode: when the bot starts evaluating / allowing entries
    # "tick": re-run F1/F2/F3 + the exit check on every live WebSocket tick (forming 5m candle included; needs the Angel
    #         feed, otherwise the bot falls back to bar_close).  "bar_close": only when a 5-minute candle closes.
    eval_mode: Literal["tick", "bar_close"] = "tick"
    tick_interval_sec: float = Field(default=1.0, ge=0.2, le=30)   # min seconds between evaluations per stock
    scan: ScanParams = Field(default_factory=ScanParams)
    regime: RegimeParams = Field(default_factory=RegimeParams)
    filter1: Filter1Params = Field(default_factory=Filter1Params)
    filter2: Filter2Params = Field(default_factory=Filter2Params)
    filter3: Filter3Params = Field(default_factory=Filter3Params)
    risk: RiskParams = Field(default_factory=RiskParams)
    sides_enabled: list[Literal["BUY", "SELL"]] = Field(default_factory=lambda: ["BUY", "SELL"])

    @property
    def run_start_time(self) -> str:
        """HH:MM when the day's trading logic starts (watchlist start, or the regime decision in screener mode)."""
        return self.start_time if self.selection_mode == "watchlist" else self.regime.decision_time


def f3_only(p: StrategyParams) -> StrategyParams:
    """The product runs one setup: stocks from the manual watchlist, judged by Filter 3 only. Applied wherever params
    are loaded / saved, so older saved settings with F1 / F2 / screener switched on cannot bring them back."""
    return p.model_copy(update={"selection_mode": "watchlist",
                                "filter1": p.filter1.model_copy(update={"enabled": False}),
                                "filter2": p.filter2.model_copy(update={"enabled": False}),
                                "filter3": p.filter3.model_copy(update={"enabled": True})})
