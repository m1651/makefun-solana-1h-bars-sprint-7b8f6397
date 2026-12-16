#!/usr/bin/env python3
"""Solana 1H Bars Sprint bot: agent-fun/bars-replay/v1, stdlib only, deterministic.

Strategy summary
----------------
The scored window is only 72 hourly bars, long-only, max 25% weight per asset,
with a 10 bps fee, 5 bps slippage and constant-product pool impact on every
fill.  Buy-and-hold (the baseline to beat) is fully invested from the first
bar, so this bot also deploys most of its capital immediately -- but into a
majors-tilted basket rather than an equal one -- and then earns its edge (or
limits its loss) three ways:

1. Selection: every few bars each asset is scored on blended 6/12/24h
   momentum, fast/slow EMA separation and proximity to its 24h high, then
   penalised for realised volatility.  Capital rotates toward the top
   scorers, inverse-volatility weighted, capped below the 25% weight limit.
2. Regime exposure: total invested fraction scales with market breadth
   (share of assets with positive momentum) and the majors' trend, so in a
   broad sell-off the bot sits mostly in cash instead of riding buy-and-hold
   down, while in a broad advance it stays ~95% invested.
3. Risk brakes: per-position stop (loss vs cost, or a sharp fall from the
   peak close since entry combined with a broken EMA), a portfolio
   drawdown brake that cuts target exposure as drawdown grows, per-order
   size caps derived from pool depth so modelled price impact stays small,
   and a no-new-buys tail so late entries cannot be flattened at a loss
   before they have time to work.

Turnover is deliberately throttled (rebalance cadence, minimum delta,
minimum notional) because every rotation pays fee + slippage + impact twice.
Trade-count guardrail (>= 8) is met by the initial multi-asset entry plus
rotations; a late-window check forces small rotations if fills are short.
"""

import json
import math
import sys

# --------------------------------------------------------------------------
# Tunables (fractions are of equity unless noted)
# --------------------------------------------------------------------------
MAX_WEIGHT = 0.24            # stay safely under the 25% harness cap
MIN_WEIGHT = 0.045           # smallest target worth holding
TOP_K = 5                    # assets held after rotation begins
REBALANCE_EVERY = 12         # bars between scheduled rebalances: in a 72h
                             # window, 8-bar rotation churned fee+slippage
                             # +impact and cut winners early; 12 bars still
                             # gives ~6 rotations (trades stay well above
                             # the >=8 guardrail via multi-asset entry)
MIN_DELTA = 0.05             # ignore target/current gaps below 5% of equity
STOP_LOSS = 0.10             # exit if position value is 10% below cost
TRAIL_DROP = 0.09            # exit if 9% below peak close and EMA broken
IMPACT_CAP_BPS = 110          # per-order modelled impact budget
MIN_ORDER_USDC = 250.0       # impact cap never shrinks an order below this
BUY_SLIP_BASE_BPS = 220      # max_slippage allowance on top of impact est.
SELL_SLIP_BASE_BPS = 420
SCORED_BARS = 72             # expected length of the scored window
NO_BUY_AFTER = 64            # scored-bar index after which no fresh buys
STABLE_BONUS = {"SOL": 0.004, "WETH": 0.004, "JITOSOL": 0.003}
INITIAL_BASKET = {           # first-bar deployment when history is thin
    "SOL": 0.20, "WETH": 0.16, "JITOSOL": 0.13, "RAY": 0.13,
    "WIF": 0.13, "POPCAT": 0.11, "FARTCOIN": 0.11,
}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ema(values, span):
    if not values:
        return 0.0
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}          # symbol -> (qty, cost_quote_units)
        self.closes = {s: [] for s in self.symbols}
        self.highs = {s: [] for s in self.symbols}
        self.depth = {}              # symbol -> [raw USDC depth per hop]
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.peak_equity = float(self.equity)
        self.peak_close = {}         # symbol -> highest close while held
        self.filled_trades = 0
        self.sent_orders = 0
        self.started = False
        self.last_targets = {}

    # -- unit helpers ------------------------------------------------------
    def price(self, symbol):
        hist = self.closes.get(symbol) or []
        return hist[-1] if hist else None

    def value_of(self, symbol, qty):
        """Quote units that qty of symbol is worth at the latest close."""
        p = self.price(symbol)
        if p is None or qty <= 0:
            return 0
        meta = self.meta[symbol]
        raw_price = int(round(p * (10 ** meta["price_scale"])))
        return qty * raw_price * (10 ** self.quote_scale) // (
            10 ** (meta["qty_scale"] + meta["price_scale"]))

    def weight_of(self, symbol):
        if self.equity <= 0:
            return 0.0
        qty, _cost = self.positions.get(symbol, (0, 0))
        return self.value_of(symbol, qty) / self.equity

    def impact_cap_units(self, symbol):
        """Largest order (quote units) whose modelled impact fits the cap."""
        depth = self.depth.get(symbol)
        if not depth or any(d <= 0 for d in depth):
            return None
        inv = sum(1.0 / d for d in depth)          # per raw USDC unit
        cap_raw = (IMPACT_CAP_BPS / 10000.0) / inv
        cap_units = cap_raw * (10 ** (self.quote_scale - 6))
        floor_units = MIN_ORDER_USDC * (10 ** self.quote_scale)
        return int(max(cap_units, floor_units))

    def impact_bps(self, symbol, amount_units):
        depth = self.depth.get(symbol)
        if not depth or any(d <= 0 for d in depth):
            return 0
        raw = amount_units * (10 ** (6 - self.quote_scale))
        return int(raw * sum(1.0 / d for d in depth) * 10000)

    # -- signal ------------------------------------------------------------
    def features(self, symbol):
        hist = self.closes[symbol]
        if len(hist) < 2:
            return None
        last = hist[-1]

        def ret(hours):
            if len(hist) > hours and hist[-hours - 1] > 0:
                return last / hist[-hours - 1] - 1.0
            return None

        parts = []
        for hours, w in ((6, 0.45), (12, 0.35), (24, 0.20)):
            r = ret(hours)
            if r is not None:
                parts.append((r, w))
        if not parts:
            r = ret(len(hist) - 1)
            parts = [(r if r is not None else 0.0, 1.0)]
        momentum = sum(r * w for r, w in parts) / sum(w for _r, w in parts)

        fast = ema(hist[-18:], 6)
        slow = ema(hist[-36:], 18)
        ema_gap = (fast / slow - 1.0) if slow > 0 else 0.0

        logrets = [math.log(hist[i] / hist[i - 1])
                   for i in range(max(1, len(hist) - 24), len(hist))
                   if hist[i - 1] > 0 and hist[i] > 0]
        vol = stdev(logrets)                        # per-hour volatility

        window_high = max(self.highs[symbol][-24:]) if self.highs[symbol] else last
        breakout = (last / window_high - 1.0) if window_high > 0 else 0.0

        score = (momentum
                 + 0.6 * ema_gap
                 + 0.25 * breakout
                 - 0.5 * vol
                 + STABLE_BONUS.get(symbol, 0.0))
        return {"momentum": momentum, "ema_gap": ema_gap, "vol": vol,
                "breakout": breakout, "score": score,
                "ret12": ret(12) if ret(12) is not None else momentum}

    def target_weights(self, scored_bar):
        feats = {}
        for symbol in self.symbols:
            f = self.features(symbol)
            if f is not None:
                feats[symbol] = f
        if not feats:
            return {}

        # Hysteresis: incumbents get a small score bonus so marginal rank
        # flips do not trigger fee+impact-paying rotations.
        ranked = sorted(feats, key=lambda s: (
            -(feats[s]["score"] + (0.012 if s in self.positions else 0.0)), s))
        breadth = mean([1.0 if feats[s]["momentum"] > 0 else 0.0 for s in feats])
        median_mom = sorted(feats[s]["momentum"] for s in feats)[len(feats) // 2]

        # Regime exposure: stay invested in advances, hide in broad declines.
        if breadth >= 0.57 and median_mom > 0:
            exposure = 0.97
        elif breadth >= 0.43:
            exposure = 0.92
        elif breadth >= 0.29:
            exposure = 0.65
        else:
            exposure = 0.35
        majors = [feats[s]["ret12"] for s in ("SOL", "WETH") if s in feats]
        if majors and mean(majors) < -0.04:
            exposure *= 0.8
        elif majors and mean(majors) > 0.04:
            exposure = min(0.97, exposure * 1.05)

        # Drawdown brake: protect the 25% guardrail long before it binds.
        # Thresholds tightened (15/10/7% vs 17/12/8%): with only 72 bars
        # there is little time to recover, and a hard-guardrail breach
        # costs far more than the upside given up by de-risking earlier.
        if self.peak_equity > 0:
            drawdown = 1.0 - self.equity / self.peak_equity
            if drawdown > 0.15:
                exposure = min(exposure, 0.35)
            elif drawdown > 0.10:
                exposure = min(exposure, 0.60)
            elif drawdown > 0.07:
                exposure *= 0.9

        # Pick names: top scorers, but never load up on clearly broken ones
        # unless everything is broken (then hold the least-bad, small).
        chosen = [s for s in ranked if feats[s]["score"] > -0.03][:TOP_K]
        if len(chosen) < 2:
            chosen = ranked[:2]
        if scored_bar < 2 and len(ranked) >= 5:
            chosen = ranked[:5]      # wider first entry: trades + diversification

        raw = {}
        for s in chosen:
            vol = max(feats[s]["vol"], 0.004)
            strength = max(feats[s]["score"] + 0.02, 0.004)
            raw[s] = math.sqrt(strength) / vol
        total = sum(raw.values())
        targets = {}
        for s in chosen:
            w = exposure * raw[s] / total if total > 0 else exposure / len(chosen)
            targets[s] = clamp(w, MIN_WEIGHT, MAX_WEIGHT)
        # Residual floor: a held name that merely slips out of the top K
        # keeps a small target instead of a full exit (and likely re-entry
        # next rebalance), unless its score is decisively broken.
        for s in ranked:
            if s not in targets and s in self.positions \
                    and feats[s]["score"] > -0.06:
                targets[s] = min(self.weight_of(s), 0.05)
        # Renormalise after capping so exposure is roughly honoured.
        capped_total = sum(targets.values())
        if capped_total > exposure and capped_total > 0:
            for s in targets:
                targets[s] *= exposure / capped_total
        return targets

    # -- order construction --------------------------------------------------
    def make_orders(self, targets, scored_bar, force=False):
        orders = []
        equity = float(self.equity)
        if equity <= 0:
            return orders

        # Stops first: a stopped name's target becomes zero regardless.
        stopped = set()
        for symbol in sorted(self.positions):
            qty, cost = self.positions[symbol]
            if qty <= 0 or cost <= 0:
                continue
            value = self.value_of(symbol, qty)
            peak = self.peak_close.get(symbol)
            last = self.price(symbol)
            f = self.features(symbol)
            ema_broken = f is not None and f["ema_gap"] < -0.01
            if value < cost * (1.0 - STOP_LOSS):
                stopped.add(symbol)
            elif (peak and last and last < peak * (1.0 - TRAIL_DROP)
                    and ema_broken):
                stopped.add(symbol)
        for symbol in stopped:
            targets.pop(symbol, None)

        deltas = {}
        for symbol in self.symbols:
            deltas[symbol] = targets.get(symbol, 0.0) - self.weight_of(symbol)

        # Sells: full exit for dropped/stopped names, trim for overweight.
        for symbol in sorted(self.symbols, key=lambda s: deltas[s]):
            qty, _cost = self.positions.get(symbol, (0, 0))
            if qty <= 0:
                continue
            delta = deltas[symbol]
            if symbol in stopped or targets.get(symbol, 0.0) <= 0.0:
                if self.weight_of(symbol) < 0.01 and symbol not in stopped:
                    continue            # dust: flattening at end is cheaper
                sell_qty = qty
            elif delta < -MIN_DELTA or (force and delta < -0.008):
                frac = clamp(-delta / max(self.weight_of(symbol), 1e-9), 0.0, 1.0)
                sell_qty = int(qty * frac)
            else:
                continue
            if sell_qty <= 0:
                continue
            notional = self.value_of(symbol, sell_qty)
            if notional < self.min_notional and sell_qty != qty:
                continue
            cap = self.impact_cap_units(symbol)
            if cap is not None and notional > cap and symbol not in stopped:
                sell_qty = max(1, int(sell_qty * cap / notional))
                notional = self.value_of(symbol, sell_qty)
            slip = min(900, SELL_SLIP_BASE_BPS + self.impact_bps(symbol, notional))
            orders.append({"side": "sell", "symbol": symbol,
                           "qty": str(sell_qty), "max_slippage_bps": slip})

        # Buys: only with cash on hand (sell proceeds settle next bar).
        if scored_bar <= NO_BUY_AFTER:
            budget = int(self.cash * 0.985)
            buys = [s for s in sorted(self.symbols, key=lambda s: -deltas[s])
                    if deltas[s] > (0.008 if force else MIN_DELTA)
                    and s not in stopped]
            for symbol in buys:
                if budget < self.min_notional:
                    break
                want = int(deltas[symbol] * equity)
                room = int(MAX_WEIGHT * equity) - self.value_of(
                    symbol, self.positions.get(symbol, (0, 0))[0])
                amount = min(want, budget, max(room, 0))
                cap = self.impact_cap_units(symbol)
                if cap is not None:
                    amount = min(amount, cap)
                if amount < self.min_notional:
                    continue
                slip = min(700, BUY_SLIP_BASE_BPS + self.impact_bps(symbol, amount))
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": str(amount),
                               "max_slippage_bps": slip})
                budget -= amount
        return orders[: self.max_orders]

    # -- batch handling ------------------------------------------------------
    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch.get("bars", []):
            symbol = bar["symbol"]
            if symbol not in self.meta:
                continue
            scale = 10 ** self.meta[symbol]["price_scale"]
            close = int(bar["c"]) / scale
            high = int(bar["h"]) / scale
            if close > 0:
                self.closes[symbol].append(close)
                self.highs[symbol].append(high if high > 0 else close)
            self.depth[symbol] = [int(d) for d in bar.get("c_depth", [])]
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled_trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {p["symbol"]: (int(p["qty"]),
                                         int(p["cost_quote_units"]))
                          for p in account.get("positions", [])}
        self.peak_equity = max(self.peak_equity, float(self.equity))
        for symbol in self.positions:
            last = self.price(symbol)
            if last:
                self.peak_close[symbol] = max(
                    self.peak_close.get(symbol, last), last)
        for symbol in list(self.peak_close):
            if symbol not in self.positions:
                del self.peak_close[symbol]

        if seq < self.warmup:
            return []                       # warm-up: history only, no orders
        scored_bar = seq - self.warmup
        if scored_bar >= SCORED_BARS:
            return []

        history = max((len(v) for v in self.closes.values()), default=0)
        if not self.started:
            self.started = True
            if history < 8:
                targets = {s: w for s, w in INITIAL_BASKET.items()
                           if s in self.meta and self.price(s)}
            else:
                targets = self.target_weights(scored_bar)
            self.last_targets = targets
            return self._finalise(self.make_orders(targets, scored_bar), seq)

        targets = self.target_weights(scored_bar)
        scheduled = (scored_bar % REBALANCE_EVERY == 0)
        idle_cash = self.cash / self.equity if self.equity else 0.0
        target_cash = 1.0 - sum(targets.values())
        deploy_idle = idle_cash > target_cash + 0.10 and scored_bar <= NO_BUY_AFTER
        # Guardrail insurance: if fills are short late in the window, force
        # small rotations between the best and worst current names.
        force = scored_bar >= 40 and self.filled_trades + self.sent_orders < 10
        if not (scheduled or deploy_idle or force):
            # Still honour stops between rebalances.
            orders = self.make_orders(
                {s: self.weight_of(s) for s in self.positions}, scored_bar)
            stops_only = [o for o in orders if o["side"] == "sell"]
            return self._finalise(stops_only, seq)
        self.last_targets = targets
        return self._finalise(
            self.make_orders(targets, scored_bar, force=force), seq)

    def _finalise(self, orders, seq):
        out = []
        for i, order in enumerate(orders[: self.max_orders]):
            order = dict(order)
            order["client_id"] = "o%d-%d" % (seq, i)
            # Canonical key order: side, client_id, symbol, amount, bps.
            if order["side"] == "buy":
                out.append({"side": "buy", "client_id": order["client_id"],
                            "symbol": order["symbol"],
                            "notional_quote_units": order["notional_quote_units"],
                            "max_slippage_bps": order["max_slippage_bps"]})
            else:
                out.append({"side": "sell", "client_id": order["client_id"],
                            "symbol": order["symbol"], "qty": order["qty"],
                            "max_slippage_bps": order["max_slippage_bps"]})
        self.sent_orders += len(out)
        return out


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin.buffer:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            seq = int(msg.get("seq", 0))
            orders = []
            if bot is not None:
                try:
                    orders = bot.on_batch(msg)
                except Exception:
                    orders = []        # never die mid-run: reply empty
            out.write(json.dumps({"type": "reply", "seq": seq,
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
