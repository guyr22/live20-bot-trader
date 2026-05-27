"""TradingView -> Alpaca webhook receiver + trailing stop manager.

Implements the strategy in trading_bot_strategy_session.txt:
  1. /webhook receives BUY signals from the Pine scanner.
  2. Bot market-buys, waits for fill, then attaches a standalone stop-sell
     at the previous day's low (no take profit).
  3. Between 12:00 and 14:00 ET, the trail loop ratchets the stop up to
     `highest_seen - 0.5 * ATR` (never down).
  4. At 15:45 ET (mon-fri), if today's forming daily candle is a doji,
     the stop is tightened to `current_price - 0.2 * ATR`.
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, time
from typing import Literal
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (
    OrderClass,
    OrderSide,
    OrderStatus,
    QueryOrderStatus,
    TimeInForce,
)
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
)

load_dotenv()


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def _require(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


PASSPHRASE = _require("WEBHOOK_PASSPHRASE")
ALPACA_KEY = _require("ALPACA_API_KEY")
ALPACA_SECRET = _require("ALPACA_SECRET_KEY")
ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() != "false"

POSITION_QTY = int(os.getenv("POSITION_QTY", "10"))
TRAIL_MULT = float(os.getenv("TRAIL_MULT", "0.5"))
TIGHT_TRAIL_MULT = float(os.getenv("TIGHT_TRAIL_MULT", "0.2"))
DOJI_BODY_RATIO = float(os.getenv("DOJI_BODY_RATIO", "0.10"))
TRAIL_INTERVAL_SECONDS = int(os.getenv("TRAIL_INTERVAL_SECONDS", "30"))
FILL_TIMEOUT_SECONDS = int(os.getenv("FILL_TIMEOUT_SECONDS", "60"))

ET = ZoneInfo("America/New_York")
TRAIL_START = time(12, 0)
TRAIL_END = time(14, 0)
EOD_HOUR, EOD_MINUTE = 15, 45


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("trading-bot")

# APScheduler logs every 30s tick at INFO, which floods Railway's log retention
# and buries the webhook/order events we actually need. Quiet it so real events
# survive long enough to be diagnosable.
logging.getLogger("apscheduler").setLevel(logging.WARNING)


# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #
trading = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=ALPACA_PAPER)
data = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)


# --------------------------------------------------------------------------- #
# In-memory position state
# --------------------------------------------------------------------------- #
@dataclass
class TrackedPosition:
    symbol: str
    qty: int
    atr: float
    entry_price: float
    highest_seen: float
    stop_order_id: str
    current_stop: float
    tightened: bool = False  # EOD reversal-stop already applied today


positions: dict[str, TrackedPosition] = {}
positions_lock = asyncio.Lock()


# --------------------------------------------------------------------------- #
# Webhook payload
# --------------------------------------------------------------------------- #
class WebhookPayload(BaseModel):
    secret: str
    ticker: str = Field(min_length=1)
    action: Literal["BUY"]
    basket: str
    stop_loss: float = Field(gt=0)
    atr: float = Field(gt=0)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        return v.split(":")[-1].strip().upper()


# --------------------------------------------------------------------------- #
# Alpaca helpers (all sync-over-thread to keep the event loop responsive)
# --------------------------------------------------------------------------- #
async def get_latest_price(symbol: str) -> float | None:
    try:
        req = StockLatestTradeRequest(symbol_or_symbols=symbol)
        result = await asyncio.to_thread(data.get_stock_latest_trade, req)
        return float(result[symbol].price)
    except Exception:
        log.exception("get_latest_price failed | symbol=%s", symbol)
        return None


async def get_today_day_bar(symbol: str):
    try:
        today_open_et = datetime.now(ET).replace(hour=0, minute=0, second=0, microsecond=0)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=today_open_et,
        )
        result = await asyncio.to_thread(data.get_stock_bars, req)
        bars = result.data.get(symbol) if hasattr(result, "data") else result[symbol]
        return bars[-1] if bars else None
    except Exception:
        log.exception("get_today_day_bar failed | symbol=%s", symbol)
        return None


def is_doji(open_p: float, high: float, low: float, close: float) -> bool:
    rng = high - low
    if rng <= 0:
        return False
    return (abs(close - open_p) / rng) <= DOJI_BODY_RATIO


async def wait_for_fill(order_id: str) -> tuple[bool, float | None]:
    deadline = asyncio.get_running_loop().time() + FILL_TIMEOUT_SECONDS
    while asyncio.get_running_loop().time() < deadline:
        try:
            o = await asyncio.to_thread(trading.get_order_by_id, order_id)
            if o.status == OrderStatus.FILLED:
                return True, float(o.filled_avg_price)
            if o.status in {OrderStatus.CANCELED, OrderStatus.REJECTED, OrderStatus.EXPIRED}:
                log.warning("entry order ended without fill | id=%s status=%s", order_id, o.status)
                return False, None
        except Exception:
            log.exception("wait_for_fill poll error | id=%s", order_id)
        await asyncio.sleep(1.5)
    log.warning("entry order fill timeout | id=%s", order_id)
    return False, None


def _entry_oto_request(symbol: str, qty: int, stop_price: float) -> MarketOrderRequest:
    """Market BUY with a stop-loss leg attached (OTO).

    Alpaca places the stop the instant the entry fills, so the position is never
    left unprotected. GTC keeps the stop alive across the multi-day hold. Alpaca
    rejects the whole order at submission unless the stop is at least $0.01 below
    the current price — i.e. if price has already broken the intended stop, no
    position is opened at all.
    """
    return MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.GTC,
        order_class=OrderClass.OTO,
        stop_loss=StopLossRequest(stop_price=round(stop_price, 2)),
    )


def _stop_leg_id(order) -> str | None:
    """Pull the attached stop-sell child order id from an OTO entry response."""
    for leg in getattr(order, "legs", None) or []:
        if leg.side == OrderSide.SELL:
            return str(leg.id)
    return None


async def find_open_stop(symbol: str) -> str | None:
    """Fallback: locate an open stop-sell order for `symbol` (if legs were absent)."""
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        orders = await asyncio.to_thread(trading.get_orders, req)
    except Exception:
        log.exception("find_open_stop failed | symbol=%s", symbol)
        return None
    for o in orders:
        if o.side == OrderSide.SELL and "stop" in str(o.order_type).lower():
            return str(o.id)
    return None


async def stop_is_active(order_id: str) -> bool:
    """True unless the stop order is rejected/canceled/expired (i.e. gone)."""
    try:
        o = await asyncio.to_thread(trading.get_order_by_id, order_id)
    except Exception:
        log.exception("stop status check failed | id=%s", order_id)
        return False
    return o.status not in {OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED}


async def cancel_order(order_id: str) -> None:
    try:
        await asyncio.to_thread(trading.cancel_order_by_id, order_id)
        log.info("canceled working order | id=%s", order_id)
    except Exception:
        log.exception("cancel_order failed | id=%s", order_id)


async def has_open_position(symbol: str) -> bool:
    """True if the broker reports any open position in `symbol`.

    `positions` (in-memory) is empty after a redeploy, so the broker is the only
    reliable source of truth for whether we're already holding the stock.
    """
    try:
        pos = await asyncio.to_thread(trading.get_open_position, symbol)
    except Exception:
        return False  # Alpaca raises (404) when flat
    try:
        return abs(int(float(pos.qty))) > 0
    except Exception:
        return True  # position exists but qty unparseable — treat as held (don't buy)


async def cancel_stale_sells(symbol: str) -> int:
    """Cancel any working SELL orders for `symbol`, returning how many.

    A resting sell makes a fresh market BUY cross our own order (wash-trade
    block) so it never fills — the May-26 failure. Only call this when flat, so
    we never strip the protective stop off a position we still hold.
    """
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        orders = await asyncio.to_thread(trading.get_orders, req)
    except Exception:
        log.exception("cancel_stale_sells list failed | symbol=%s", symbol)
        return 0
    n = 0
    for o in orders:
        if o.side == OrderSide.SELL:
            await cancel_order(str(o.id))
            n += 1
    return n


async def emergency_exit(symbol: str) -> None:
    """Flatten any open long in `symbol` with a market sell. No-op if flat."""
    try:
        pos = await asyncio.to_thread(trading.get_open_position, symbol)
    except Exception:
        log.warning("emergency exit | no open position to flatten | symbol=%s", symbol)
        return
    qty = abs(int(float(pos.qty)))
    if qty <= 0:
        return
    req = MarketOrderRequest(
        symbol=symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
    )
    try:
        await asyncio.to_thread(trading.submit_order, req)
        log.warning("emergency exit submitted | symbol=%s qty=%d", symbol, qty)
    except Exception:
        log.exception("emergency exit FAILED | symbol=%s — MANUAL INTERVENTION", symbol)


async def replace_stop_price(order_id: str, new_stop: float) -> bool:
    try:
        req = ReplaceOrderRequest(stop_price=round(new_stop, 2))
        await asyncio.to_thread(trading.replace_order_by_id, order_id, req)
        return True
    except Exception:
        log.exception("replace_stop_price failed | id=%s", order_id)
        return False


# --------------------------------------------------------------------------- #
# Core flows
# --------------------------------------------------------------------------- #
async def execute_buy(payload: WebhookPayload) -> None:
    symbol = payload.ticker

    async with positions_lock:
        if symbol in positions:
            log.warning("already tracking | symbol=%s — ignoring duplicate signal", symbol)
            return

    log.info(
        "buy signal | symbol=%s basket=%s qty=%d initial_stop=%.2f atr=%.2f",
        symbol, payload.basket, POSITION_QTY, payload.stop_loss, payload.atr,
    )

    # Broker-side guards against the May-26 wash-trade collision. If we already
    # hold the stock (e.g. a position the current process isn't tracking after a
    # redeploy), don't stack another entry. Otherwise clear any stale resting
    # sell that would make the market BUY cross our own order and never fill.
    if await has_open_position(symbol):
        log.warning("already holding | symbol=%s — skipping buy signal", symbol)
        return
    cleared = await cancel_stale_sells(symbol)
    if cleared:
        log.info("cleared %d stale sell order(s) | symbol=%s before entry", cleared, symbol)

    # Market BUY with the stop attached (OTO). If price has already broken the
    # intended stop, Alpaca rejects the order at submission and no position opens.
    try:
        entry_order = await asyncio.to_thread(
            trading.submit_order, _entry_oto_request(symbol, POSITION_QTY, payload.stop_loss)
        )
    except Exception:
        log.exception(
            "entry rejected | symbol=%s stop=%.2f — likely price already at/below stop; no position opened",
            symbol, payload.stop_loss,
        )
        return

    stop_id = _stop_leg_id(entry_order)

    filled, fill_price = await wait_for_fill(entry_order.id)
    if not filled or fill_price is None:
        # The order is still working (GTC) — cancel it so it can't fill later
        # unattended. Cancelling the parent cancels the attached stop too.
        await cancel_order(entry_order.id)
        return

    # Entry filled — make sure the attached stop is actually live. If Alpaca
    # dropped the leg (e.g. price slipped below the stop between submit and fill),
    # exit immediately rather than hold an unprotected position.
    if stop_id is None:
        stop_id = await find_open_stop(symbol)
    if stop_id is None or not await stop_is_active(stop_id):
        log.error("entry filled but stop not active | symbol=%s — exiting immediately", symbol)
        await emergency_exit(symbol)
        return

    async with positions_lock:
        positions[symbol] = TrackedPosition(
            symbol=symbol,
            qty=POSITION_QTY,
            atr=payload.atr,
            entry_price=fill_price,
            highest_seen=fill_price,
            stop_order_id=stop_id,
            current_stop=round(payload.stop_loss, 2),
        )
    log.info("position armed | symbol=%s entry=%.2f stop=%.2f", symbol, fill_price, payload.stop_loss)


async def trail_step() -> None:
    """Ratchet stop to highest_seen - 0.5*ATR. Active only 12:00-14:00 ET."""
    now_et = datetime.now(ET).time()
    if not (TRAIL_START <= now_et < TRAIL_END):
        return

    async with positions_lock:
        symbols = list(positions.keys())

    for symbol in symbols:
        pos = positions.get(symbol)
        if pos is None:
            continue

        price = await get_latest_price(symbol)
        if price is None:
            continue

        if price > pos.highest_seen:
            pos.highest_seen = price

        candidate = pos.highest_seen - TRAIL_MULT * pos.atr
        # Ratchet only; never relax. 1c epsilon to skip no-op replaces.
        if candidate > pos.current_stop + 0.01:
            new_stop = round(candidate, 2)
            if await replace_stop_price(pos.stop_order_id, new_stop):
                log.info(
                    "trail up | symbol=%s high=%.2f new_stop=%.2f (was %.2f)",
                    symbol, pos.highest_seen, new_stop, pos.current_stop,
                )
                pos.current_stop = new_stop


async def eod_doji_check() -> None:
    """15:45 ET — if today's forming day candle is a doji, tighten to 0.2*ATR."""
    async with positions_lock:
        symbols = list(positions.keys())

    for symbol in symbols:
        pos = positions.get(symbol)
        if pos is None or pos.tightened:
            continue

        bar = await get_today_day_bar(symbol)
        if bar is None:
            continue

        if not is_doji(bar.open, bar.high, bar.low, bar.close):
            log.info("eod check | symbol=%s no doji — keeping 0.5*ATR trail", symbol)
            pos.tightened = True  # don't re-evaluate today
            continue

        price = await get_latest_price(symbol) or float(bar.close)
        candidate = price - TIGHT_TRAIL_MULT * pos.atr
        if candidate <= pos.current_stop:
            log.info(
                "eod doji | symbol=%s tighten candidate %.2f <= current %.2f, keeping current",
                symbol, candidate, pos.current_stop,
            )
            pos.tightened = True
            continue

        new_stop = round(candidate, 2)
        if await replace_stop_price(pos.stop_order_id, new_stop):
            log.info(
                "eod doji tighten | symbol=%s price=%.2f new_stop=%.2f (was %.2f)",
                symbol, price, new_stop, pos.current_stop,
            )
            pos.current_stop = new_stop
            pos.tightened = True


async def reconcile_closed_positions() -> None:
    """Drop tracking for any position whose stop has filled/canceled/expired."""
    async with positions_lock:
        snapshot = list(positions.items())

    closed_statuses = {OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED}
    for symbol, pos in snapshot:
        try:
            o = await asyncio.to_thread(trading.get_order_by_id, pos.stop_order_id)
        except Exception:
            log.exception("reconcile fetch failed | symbol=%s", symbol)
            continue
        if o.status in closed_statuses:
            log.info("position closed | symbol=%s stop_status=%s", symbol, o.status)
            async with positions_lock:
                positions.pop(symbol, None)


async def periodic_tick() -> None:
    await reconcile_closed_positions()
    await trail_step()


# --------------------------------------------------------------------------- #
# Scheduler + FastAPI app
# --------------------------------------------------------------------------- #
scheduler = AsyncIOScheduler(timezone=ET)


@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler.add_job(
        periodic_tick,
        IntervalTrigger(seconds=TRAIL_INTERVAL_SECONDS),
        id="periodic_tick",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        eod_doji_check,
        CronTrigger(hour=EOD_HOUR, minute=EOD_MINUTE, day_of_week="mon-fri", timezone=ET),
        id="eod_doji_check",
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    log.info(
        "scheduler started | tick every %ds (trail active %s-%s ET), eod check %02d:%02d ET",
        TRAIL_INTERVAL_SECONDS, TRAIL_START, TRAIL_END, EOD_HOUR, EOD_MINUTE,
    )
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)


app = FastAPI(title="Trading Bot Webhook", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    """Log the rejected payload so failed TradingView requests are diagnosable.

    A 422 here means the alert body didn't match the schema — most often a
    non-positive / NaN stop_loss or atr (e.g. Pine `str.tostring(na)`)."""
    body = await request.body()
    log.warning(
        "rejected webhook | 422 validation error | errors=%s | body=%s",
        exc.errors(), body.decode("utf-8", "replace"),
    )
    return JSONResponse(status_code=422, content={"detail": "invalid payload"})


@app.post("/webhook")
async def handle_webhook(payload: WebhookPayload, background_tasks: BackgroundTasks):
    if not hmac.compare_digest(payload.secret, PASSPHRASE):
        log.warning("rejected webhook | bad passphrase | ticker=%s", payload.ticker)
        raise HTTPException(status_code=401, detail="Invalid credential handshake.")
    log.info(
        "webhook accepted | ticker=%s basket=%s stop_loss=%s atr=%s",
        payload.ticker, payload.basket, payload.stop_loss, payload.atr,
    )
    background_tasks.add_task(execute_buy, payload)
    return {"status": "received", "ticker": payload.ticker}


@app.get("/health")
async def health():
    async with positions_lock:
        return {
            "status": "ok",
            "paper": ALPACA_PAPER,
            "tracked": [
                {
                    "symbol": p.symbol,
                    "entry": p.entry_price,
                    "high": p.highest_seen,
                    "stop": p.current_stop,
                    "tightened": p.tightened,
                }
                for p in positions.values()
            ],
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
