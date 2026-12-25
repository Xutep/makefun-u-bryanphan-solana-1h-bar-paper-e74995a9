// Regime-adaptive cross-sectional momentum bot for bars-replay/v1.
//
// Protocol: read a hello line, then batch lines (each holding one hourly
// bar per symbol plus fills and the account), and answer every batch with
// one reply line of orders. Orders decided on a batch fill at the next
// bar's open, so every signal here uses only bars already seen.
//
// Strategy, in plain terms:
// - Score each asset on blended 12h/24h/48h momentum, a 24h EMA trend
//   term, and a penalty for recent hourly volatility.
// - Hold the best few assets whose score clears a small positive bar,
//   keeping a held asset a little longer (hysteresis) to save turnover.
// - Size the whole book by the market regime: the median 24h/48h move
//   across the universe scales gross exposure between a small probe and
//   near-fully-invested, so a falling tape mostly sits in cash (which is
//   how it can beat buy-and-hold) while a rising tape is ridden.
// - Cut any position that falls 5.5% from entry or 4.5% from its peak.
// - If nothing clears the bar, still probe the top two names small, so
//   the entry always makes its minimum number of trades.
// Everything is deterministic: fixed constants, sorted iteration, no
// randomness, no clock, no network. Plain JavaScript in a .ts file so
// Node's type stripping runs it as-is.

const TOP_K = 4;
const KEEP_RANK = 5; // hysteresis: a held name ranked this well stays
const SCORE_BAR = 0.015;
const W12 = 0.2, W24 = 0.6, W48 = 0.8;
const VOL_PENALTY = 0.4;
const TREND_WEIGHT = 0.4;
const REBALANCE_EVERY = 8; // bars between portfolio rebalances
const STOP_LOSS = 0.055;
const TRAIL_STOP = 0.045;
const GROSS_MIN = 0.12;
const GROSS_MAX = 0.92;
const GROSS_BASE = 0.6;
const GROSS_SLOPE = 12.0;
const PROBE_GROSS = 0.16;
const MAX_WEIGHT = 0.23; // stay under the 25% per-asset cap
const MIN_TRADE_FRAC = 0.025; // ignore dust-sized adjustments
const TRIM_FRAC = 0.06;
const MAX_SLIPPAGE_BPS = 80;
const MIN_HISTORY = 38; // bars of history before the first decision

function emaLast(values, span) {
  const k = 2 / (span + 1);
  let level = values[0];
  for (const value of values.slice(1)) level = value * k + level * (1 - k);
  return level;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function pstdev(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length);
}

class Bot {
  constructor(hello) {
    this.symbols = hello.symbols.map((s) => s.symbol);
    this.priceScale = {};
    this.qtyScale = {};
    for (const s of hello.symbols) {
      this.priceScale[s.symbol] = 10 ** s.price_scale;
      this.qtyScale[s.symbol] = 10 ** s.qty_scale;
    }
    this.quoteScale = 10 ** hello.capital.quote_scale;
    this.warmupNamed = Boolean(hello.warmup_bars);
    this.warmup = this.warmupNamed ? Number(hello.warmup_bars) : 0;
    this.closes = {};
    for (const s of this.symbols) this.closes[s] = [];
    this.entryPrice = {};
    this.peakPrice = {};
    this.lastRebalance = -1e9;
    this.orderCounter = 0;
    this.filledTrades = 0;
  }

  nextId(tag) {
    this.orderCounter += 1;
    return `${tag}-${this.orderCounter}`;
  }

  score(symbol) {
    const closes = this.closes[symbol];
    if (closes.length < 13) return null;
    const ret = (hours) => closes[closes.length - 1] / closes[closes.length - 1 - hours] - 1;
    // Blend whichever momentum horizons the available history supports,
    // so a cold start (no warmup bars) still scores sensibly.
    let num = 0, den = 0;
    for (const [hours, weight] of [[12, W12], [24, W24], [48, W48]]) {
      if (closes.length > hours) { num += weight * ret(hours); den += weight; }
    }
    const hourly = [];
    for (let j = Math.max(1, closes.length - 24); j < closes.length; j++) {
      hourly.push(Math.log(closes[j] / closes[j - 1]));
    }
    const trend = closes[closes.length - 1] / emaLast(closes.slice(-48), 24) - 1;
    return num / den - VOL_PENALTY * pstdev(hourly) + TREND_WEIGHT * trend;
  }

  regimeGross() {
    const med = (hours) => median(this.symbols.map((s) => {
      const c = this.closes[s];
      const h = Math.min(hours, c.length - 1);
      return c[c.length - 1] / c[c.length - 1 - h] - 1;
    }));
    const regime = 0.6 * med(24) + 0.4 * med(48);
    return Math.max(GROSS_MIN, Math.min(GROSS_MAX, GROSS_BASE + GROSS_SLOPE * regime));
  }

  sellOrder(symbol, qty) {
    return {
      side: "sell",
      client_id: this.nextId("sell"),
      symbol,
      qty: String(Math.max(1, Math.floor(qty * this.qtyScale[symbol]))),
      max_slippage_bps: MAX_SLIPPAGE_BPS,
    };
  }

  onBatch(batch) {
    const seq = Number(batch.seq);
    for (const bar of batch.bars) {
      if (this.closes[bar.symbol]) {
        this.closes[bar.symbol].push(Number(bar.c) / this.priceScale[bar.symbol]);
      }
    }
    for (const fill of batch.fills || []) {
      if (fill.status === "rejected" && fill.reason === "warmup") {
        // Still in warmup: retry the rebalance on the next bar so the
        // first tradeable bar is never missed.
        this.lastRebalance = -1e9;
      }
      if (fill.status === "filled") {
        this.filledTrades += 1;
        if (fill.side === "buy") {
          const price = Number(fill.price) / this.priceScale[fill.symbol];
          const old = this.entryPrice[fill.symbol];
          this.entryPrice[fill.symbol] = old === undefined ? price : (old + price) / 2;
          this.peakPrice[fill.symbol] = Math.max(this.peakPrice[fill.symbol] || price, price);
        }
      }
    }
    const account = batch.account;
    const cash = Number(account.cash_quote_units) / this.quoteScale;
    const equity = Number(account.equity_quote_units) / this.quoteScale;
    const held = {};
    for (const pos of account.positions || []) {
      const qty = Number(pos.qty) / this.qtyScale[pos.symbol];
      if (qty > 0) held[pos.symbol] = qty;
    }
    for (const symbol of Object.keys(this.entryPrice)) {
      if (!(symbol in held)) {
        delete this.entryPrice[symbol];
        delete this.peakPrice[symbol];
      }
    }

    const orders = [];
    // Orders fill at the next bar's open. If hello named a warmup, the
    // last warmup batch is the first decision point that can fill in
    // the tradeable window; with no warmup named, decide once enough
    // history exists (warmup rejections above re-arm the retry).
    const history = Math.max(...this.symbols.map((s) => this.closes[s].length));
    if (equity <= 0 || history < MIN_HISTORY) return orders;
    if (this.warmupNamed && seq < this.warmup - 1) return orders;
    const lastClose = {};
    for (const s of this.symbols) {
      if (this.closes[s].length) lastClose[s] = this.closes[s][this.closes[s].length - 1];
    }

    const sold = new Set();
    for (const symbol of Object.keys(held).sort()) {
      const price = lastClose[symbol];
      if (price === undefined) continue;
      this.peakPrice[symbol] = Math.max(this.peakPrice[symbol] || price, price);
      const entry = this.entryPrice[symbol] || price;
      if (price / entry - 1 <= -STOP_LOSS || price / this.peakPrice[symbol] - 1 <= -TRAIL_STOP) {
        orders.push(this.sellOrder(symbol, held[symbol]));
        sold.add(symbol);
      }
    }

    if (seq - this.lastRebalance < REBALANCE_EVERY) return orders;
    this.lastRebalance = seq;

    const scored = [];
    for (const symbol of this.symbols) {
      const value = this.score(symbol);
      if (value !== null) scored.push([value, symbol]);
    }
    if (!scored.length) return orders;
    scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : 1));
    const rank = {};
    const scoreOf = {};
    scored.forEach(([value, symbol], i) => { rank[symbol] = i; scoreOf[symbol] = value; });

    let want = scored.slice(0, TOP_K).filter(([v]) => v > SCORE_BAR).map(([, s]) => s);
    for (const symbol of Object.keys(held).sort()) {
      if (!want.includes(symbol) && !sold.has(symbol) &&
          (rank[symbol] ?? 99) < KEEP_RANK && (scoreOf[symbol] ?? -1) > SCORE_BAR - 0.02) {
        want.push(symbol);
      }
    }
    want = want.slice(0, TOP_K + 1);

    let gross = this.regimeGross();
    if (!want.length) {
      // Probe small so the minimum-trades guardrail is always met.
      want = scored.slice(0, 2).map(([, s]) => s);
      gross = Math.min(gross, PROBE_GROSS);
    }

    for (const symbol of Object.keys(held).sort()) {
      if (!want.includes(symbol) && !sold.has(symbol)) {
        orders.push(this.sellOrder(symbol, held[symbol]));
        sold.add(symbol);
      }
    }

    const target = Math.min((equity * gross) / want.length, equity * MAX_WEIGHT);
    let spendable = cash;
    for (const symbol of want) {
      const price = lastClose[symbol];
      if (price === undefined) continue;
      const current = sold.has(symbol) ? 0 : (held[symbol] || 0) * price;
      const diff = target - current;
      if (diff > equity * MIN_TRADE_FRAC && spendable > equity * MIN_TRADE_FRAC) {
        const notional = Math.min(diff, spendable * 0.98);
        orders.push({
          side: "buy",
          client_id: this.nextId("buy"),
          symbol,
          notional_quote_units: String(Math.floor(notional * this.quoteScale)),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        spendable -= notional;
      } else if (diff < -equity * TRIM_FRAC && current > 0) {
        orders.push(this.sellOrder(symbol, held[symbol] * Math.min(1, -diff / current)));
      }
    }
    return orders;
  }
}

let bot = null;
let buffer = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffer += chunk;
  let newline;
  while ((newline = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, newline).trim();
    buffer = buffer.slice(newline + 1);
    if (!line) continue;
    const message = JSON.parse(line);
    if (message.type === "hello") {
      bot = new Bot(message);
    } else if (message.type === "batch" && bot) {
      const orders = bot.onBatch(message);
      process.stdout.write(JSON.stringify({ type: "reply", seq: message.seq, orders }) + "\n");
    } else if (message.type === "done") {
      process.exit(0);
    }
  }
});
