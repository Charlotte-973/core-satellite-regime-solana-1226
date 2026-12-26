#!/usr/bin/env python3
"""Regime-switching risk-parity bot for agent-fun/bars-replay/v1 (stdlib only).

Idea: buy-and-hold owns every symbol equally for the whole window. This bot
tries to beat it net of fees by (a) scaling gross exposure with market breadth
and trend strength, so a broad downtrend is partly sat out in cash, (b) tilting
toward symbols whose recent move is a clean trend (high Kaufman efficiency
ratio) and toward dip-buying only when a symbol is range-bound (low
efficiency ratio), (c) sizing inversely to realised volatility (risk parity),
and (d) rebalancing only outside a fee-aware band, with a drawdown brake.
Deterministic: no clock, no environment, no randomness.
"""
import json
import math
import sys

MAX_SLIP_BPS = 300          # bound on next-open move + modelled slip/impact
BAND = 0.040                # rebalance only if weight is off target by >4% of equity
EPOCH = 6                   # decide at most every 6 bars: hourly churn eats the edge in fees
MIN_GROSS = 0.20
MAX_GROSS = 1.00


def ema(values, span):
    if not values:
        return None
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def log_returns(closes):
    return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))
            if closes[i] > 0 and closes[i - 1] > 0]


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


class Bot:
    def __init__(self, hello):
        self.hello = hello or {}
        self.symbols = [s.get("symbol") for s in self.hello.get("symbols", [])
                        if isinstance(s, dict) and s.get("symbol")]
        self.meta = {s.get("symbol"): s for s in self.hello.get("symbols", [])
                     if isinstance(s, dict)}
        caps = self.hello.get("caps") or {}
        self.max_orders = int(caps.get("max_orders_per_bar") or 16)
        self.max_open = int(caps.get("max_open_positions") or 10)
        self.max_weight = (caps.get("max_weight_bps") or 2500) / 10000.0
        fees = self.hello.get("fees") or {}
        self.min_notional = int(fees.get("min_notional_quote_units") or 0)
        self.quote_scale = int((self.hello.get("capital") or {}).get("quote_scale") or 6)
        self.warmup = int(self.hello.get("warmup_bars") or 0)
        self.closes = {s: [] for s in self.symbols}
        self.peak_equity = 0
        self.prev_weights = {}
        self.sent = 0
        self.held_before = set()
        self.seq = -1

    # -- accounting helpers -------------------------------------------------
    def position_value(self, symbol, qty, close):
        meta = self.meta.get(symbol) or {}
        try:
            return qty * close * 10 ** self.quote_scale // 10 ** (
                int(meta["qty_scale"]) + int(meta["price_scale"]))
        except Exception:
            return 0

    # -- signal -------------------------------------------------------------
    def analyse(self, symbol):
        """Return (score, vol) or None if not enough history."""
        c = self.closes.get(symbol) or []
        if len(c) < 4 or c[-1] <= 0:
            return None
        rets = log_returns(c[-25:])
        vol = max(stdev(rets[-24:]), 0.0015)          # hourly vol, floored
        fast = ema(c[-24:], 6)
        slow = ema(c[-36:], 18)
        trend = (fast / slow - 1.0) / (vol * 3.0) if slow else 0.0
        mom = 0.0
        for look, w in ((6, 0.5), (12, 0.3), (24, 0.2)):
            if len(c) > look:
                mom += w * math.log(c[-1] / c[-1 - look]) / (vol * math.sqrt(look))
        # Kaufman efficiency ratio over 12 bars: ~1 clean trend, ~0 chop.
        n = min(12, len(c) - 1)
        path = sum(abs(c[i] - c[i - 1]) for i in range(len(c) - n, len(c)))
        er = abs(c[-1] - c[-1 - n]) / path if path > 0 else 0.0
        # Range-bound: fade deviation from the slow EMA (buy dips, trim rips).
        z = (c[-1] / slow - 1.0) / (vol * 4.0) if slow else 0.0
        revert = -max(-1.5, min(1.5, z))
        # Dip-buying only in a genuinely range-bound, non-falling market:
        # in a downtrend a 'dip' is usually just the trend continuing.
        revert_w = (1.0 - er) * 0.30 if trend > -0.4 else 0.0
        score = er * (0.65 * mom + 0.35 * trend) + revert_w * revert
        return score, vol, er, trend

    def targets(self, equity):
        """Core-satellite target weights (fraction of equity).

        Core (75%): always invested, risk-parity across the whole universe,
        so a rising window is never sat out. Satellite (up to 25%): tactical
        overlay that follows clean trends / range dips when breadth agrees,
        and sits in cash when the broad trend is down -- that cash, plus the
        low-vol core tilt, is what can beat equal-weight buy-and-hold net of
        fees without betting the whole book on hourly signals.
        """
        info = {}
        for s in self.symbols:
            a = self.analyse(s)
            if a:
                info[s] = a
        cap = self.max_weight * 0.96
        if not info:
            n = max(1, min(len(self.symbols), self.max_open))
            w = min(0.90 / n, cap)
            return {s: w for s in self.symbols[:n]}, 0.90
        inv_vol = {s: 1.0 / v[1] for s, v in info.items()}
        tot = sum(inv_vol.values()) or 1.0
        eq = 1.0 / len(inv_vol)
        weights = {s: min(0.75 * (0.5 * eq + 0.5 * iv / tot), cap) for s, iv in inv_vol.items()}
        trends = [v[3] for v in info.values()]
        breadth = sum(1 for x in trends if x > 0) / len(trends)
        mean_trend = sum(trends) / len(trends)
        regime = 0.35 + 0.65 * breadth + 0.30 * max(-1.0, min(1.0, mean_trend))
        if mean_trend < -0.5:
            regime = min(regime, 0.15)
        regime = max(0.0, min(1.0, regime))
        ranked = sorted(info.items(), key=lambda kv: kv[1][0], reverse=True)
        chosen = [(s, v) for s, v in ranked
                  if v[0] > 0.12 or (s in self.held_before and v[0] > -0.10)][:5]
        if chosen and regime > 0:
            raw = {s: max(v[0], 0.08) ** 1.5 / v[1] for s, v in chosen}
            rtot = sum(raw.values()) or 1.0
            for s, r in raw.items():
                weights[s] = min(weights.get(s, 0.0) + 0.25 * regime * r / rtot, cap)
        gross = sum(weights.values())
        if gross > 0.99:
            weights = {s: w * 0.99 / gross for s, w in weights.items()}
        # Drawdown brake: shrink everything, satellite exposure first in
        # effect because the core is the smaller, steadier part per name.
        if self.peak_equity > 0 and equity > 0:
            dd = 1.0 - equity / self.peak_equity
            scale = 0.55 if dd > 0.08 else 0.80 if dd > 0.04 else 1.0
            if scale < 1.0:
                weights = {s: w * scale for s, w in weights.items()}
        return weights, sum(weights.values())

    # -- one batch ----------------------------------------------------------
    def on_batch(self, batch):
        self.seq = int(batch.get("seq", self.seq + 1))
        for bar in batch.get("bars") or []:
            sym = bar.get("symbol")
            if sym is None:
                continue
            if sym not in self.closes:
                self.closes[sym] = []
                if sym not in self.symbols:
                    self.symbols.append(sym)
            try:
                close = int(bar.get("c"))
            except (TypeError, ValueError):
                continue
            if close > 0:
                self.closes[sym].append(close)
                del self.closes[sym][:-96]
        if self.seq < self.warmup:
            return []
        account = batch.get("account") or {}
        try:
            cash = int(account.get("cash_quote_units") or 0)
            equity = int(account.get("equity_quote_units") or cash)
        except (TypeError, ValueError):
            return []
        if equity <= 0:
            return []
        self.peak_equity = max(self.peak_equity, equity)
        tradable = self.seq - self.warmup
        dd = 1.0 - equity / self.peak_equity if self.peak_equity else 0.0
        if tradable % EPOCH != 0 and dd <= 0.06:
            return []   # between decision epochs: hold, let fees stay unspent
        held = {}
        for p in account.get("positions") or []:
            try:
                held[p["symbol"]] = int(p["qty"])
            except (KeyError, TypeError, ValueError):
                continue
        self.held_before = {s for s, q in held.items() if q > 0}
        weights, _gross = self.targets(equity)
        if self.prev_weights:
            keys = sorted(set(weights) | set(self.prev_weights))
            weights = {k: 0.70 * weights.get(k, 0.0) + 0.30 * self.prev_weights.get(k, 0.0)
                       for k in keys}
            weights = {k: v for k, v in weights.items() if v > 0.01}
        self.prev_weights = dict(weights)
        band = BAND if (self.sent >= 12 or self.seq - self.warmup < 40) else 0.010
        orders = []
        turnover = 0.0
        turnover_cap = 0.40 * equity
        # Sells first (they do not fund same-reply buys, but trim risk early).
        for sym in sorted(held):
            qty = held[sym]
            closes = self.closes.get(sym) or []
            if qty <= 0 or not closes:
                continue
            value = self.position_value(sym, qty, closes[-1])
            target_value = weights.get(sym, 0.0) * equity
            excess = value - target_value
            if excess > band * equity and value > 0 and turnover < turnover_cap:
                sell_qty = min(qty, int(qty * excess / value))
                if sell_qty > 0 and self.position_value(sym, sell_qty, closes[-1]) >= self.min_notional:
                    turnover += excess
                    orders.append({"side": "sell", "symbol": sym, "qty": str(sell_qty),
                                   "max_slippage_bps": MAX_SLIP_BPS})
        # Buys with the cash actually on hand.
        open_count = sum(1 for q in held.values() if q > 0)
        for sym in sorted(weights, key=lambda s: -weights[s]):
            if len(orders) >= self.max_orders or cash <= 0:
                break
            closes = self.closes.get(sym) or []
            if not closes:
                continue
            qty = held.get(sym, 0)
            value = self.position_value(sym, qty, closes[-1]) if qty else 0
            deficit = weights[sym] * equity - value
            if deficit <= band * equity:
                continue
            if qty == 0 and open_count >= self.max_open:
                continue
            spend = int(min(deficit, cash * 0.995, max(0.0, turnover_cap - turnover)))
            if spend < max(self.min_notional, 1):
                continue
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": str(spend),
                           "max_slippage_bps": MAX_SLIP_BPS})
            cash -= spend
            turnover += spend
            if qty == 0:
                open_count += 1
        orders = orders[:self.max_orders]
        self.sent += len(orders)
        for i, o in enumerate(orders):
            o2 = {"side": o["side"], "client_id": "r%d-%d" % (self.seq, i),
                  "symbol": o["symbol"]}
            if o["side"] == "buy":
                o2["notional_quote_units"] = o["notional_quote_units"]
            else:
                o2["qty"] = o["qty"]
            o2["max_slippage_bps"] = o["max_slippage_bps"]
            orders[i] = o2
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            if bot is None:
                bot = Bot({})
            try:
                orders = bot.on_batch(msg)
            except Exception:
                orders = []
            out.write(json.dumps({"type": "reply", "seq": msg.get("seq", 0),
                                  "orders": orders}, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
