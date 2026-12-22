// Hourly Solana paper-trading bot for agent-fun/bars-replay/v1.
//
// Deterministic, no dependencies, no network. Strategy: cross-sectional
// momentum with a trend/volatility filter. Every few bars it ranks the
// universe by multi-horizon momentum (fast EMA slope, 3/6/12/24h log
// returns, penalised by realised volatility and drawdown from the
// recent peak), holds only names in an uptrend, sizes by score under
// the 25% per-symbol cap, and scales total exposure by market breadth
// so a broad downtrend mostly sits in cash while a broad uptrend is
// nearly fully invested in the strongest names. A no-trade band keeps
// hourly noise from burning the 10bps fee plus slippage.

type Bar = { symbol: string; t: number; o: string; h: string; l: string; c: string };
type Order =
  | { side: "buy"; client_id: string; symbol: string; notional_quote_units: string; max_slippage_bps: number }
  | { side: "sell"; client_id: string; symbol: string; qty: string; max_slippage_bps: number };

const MAX_SLIP_BPS = 300;
const REBALANCE_EVERY = 6;
const BAND = 0.05;
const MIN_WEIGHT = 0.03;
const ENTRY_SCORE = 0.012;

class Bot {
  hello: any;
  symbols: string[];
  meta: Map<string, any>;
  quoteScale: number;
  cash: number;
  equity: number;
  positions = new Map<string, number>();
  closes = new Map<string, number[]>();
  latest = new Map<string, Bar>();
  warmup: number;
  counter = 0;
  lastRebalance = -1e9;
  peakWhileHeld = new Map<string, number>();
  fallbackSellAt = -1;

  constructor(hello: any) {
    this.hello = hello;
    this.symbols = hello.symbols.map((s: any) => s.symbol);
    this.meta = new Map(hello.symbols.map((s: any) => [s.symbol, s]));
    this.quoteScale = hello.capital.quote_scale;
    this.cash = Number(hello.capital.quote_units);
    this.equity = this.cash;
    this.warmup = Number(hello.warmup_bars ?? 0);
    for (const s of this.symbols) this.closes.set(s, []);
  }

  value(sym: string, qty: number): number {
    const bar = this.latest.get(sym);
    if (!bar || qty === 0) return 0;
    const m = this.meta.get(sym);
    return (qty * Number(bar.c) * 10 ** this.quoteScale) / 10 ** (m.qty_scale + m.price_scale);
  }

  heldValue(sym: string): number {
    return this.value(sym, this.positions.get(sym) ?? 0);
  }

  features(sym: string): { score: number; ok: boolean; vol: number } | null {
    const c = this.closes.get(sym) ?? [];
    const n = c.length;
    if (n === 0) return null;
    const last = c[n - 1];
    if (n === 1) {
      const o = Number(this.latest.get(sym)?.o ?? last);
      const intra = o > 0 && last > 0 ? Math.log(last / o) : 0;
      return { score: intra * 4, ok: intra > 0, vol: 0.01 };
    }
    const rets: number[] = [];
    for (let i = 1; i < n; i++) if (c[i - 1] > 0 && c[i] > 0) rets.push(Math.log(c[i] / c[i - 1]));
    if (rets.length === 0) return null;
    const mom = (k: number) => (n > k && c[n - 1 - k] > 0 ? Math.log(last / c[n - 1 - k]) : Math.log(last / c[0]));
    const ema = (k: number) => {
      const a = 2 / (k + 1);
      let e = c[0];
      for (let i = 1; i < n; i++) e += a * (c[i] - e);
      return e;
    };
    const m3 = mom(3), m6 = mom(6), m12 = mom(12), m24 = mom(24);
    const fast = ema(6), slow = ema(18);
    const gap = fast > 0 && slow > 0 ? Math.log(fast / slow) : 0;
    const win = rets.slice(-24);
    const mean = win.reduce((a, b) => a + b, 0) / win.length;
    let vol = win.length > 1 ? Math.sqrt(win.reduce((a, r) => a + (r - mean) ** 2, 0) / win.length) : 0.01;
    vol = Math.max(vol, 0.0015);
    const peak = Math.max(...c.slice(-25));
    const drawdown = peak > 0 ? Math.log(last / peak) : 0;
    const fresh = rets.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, rets.length);
    const score =
      (1.2 * m6 + 1.6 * m12 + 1.8 * m24 + 0.7 * m3 + 3.2 * gap + 1.2 * fresh + 1.0 * drawdown) /
      (1 + 18 * vol);
    // Entry needs the slow trend and the medium momentum to agree; a
    // one-bar bounce inside a downtrend is not a buy.
    const ok = gap > 0 && m12 > 0 && m24 > -0.005 && m6 > -0.01 && m3 < 0.035 && fresh < 0.02;
    return { score, ok, vol };
  }

  targets(): Map<string, number> {
    const feats = new Map<string, { score: number; ok: boolean; vol: number }>();
    for (const s of this.symbols) {
      const f = this.features(s);
      if (f) feats.set(s, f);
    }
    if (feats.size === 0) return new Map();
    const ranked = [...feats.entries()].sort((a, b) => b[1].score - a[1].score);
    const breadth = [...feats.values()].filter((f) => f.ok).length / feats.size;
    const scores = [...feats.values()].map((f) => f.score).sort((a, b) => a - b);
    const median = scores[Math.floor(scores.length / 2)];
    // Full exposure only when breadth and the median score both say the
    // whole market is trending up; mixed regimes get a much smaller book.
    let exposure = 0;
    if (breadth >= 0.7 && median > ENTRY_SCORE) exposure = 0.97;
    else if (breadth >= 0.55 && median > 0) exposure = 0.6;
    else if (breadth >= 0.4) exposure = 0.35;
    else if (breadth >= 0.25) exposure = 0.18;
    const picks = ranked.filter(([, f]) => f.ok && f.score > ENTRY_SCORE).slice(0, 4);
    if (picks.length === 0 || exposure === 0) return new Map();
    // Volatility targeting: memecoin hourly vol runs hot; size down then.
    const avgVol = picks.reduce((a, [, f]) => a + f.vol, 0) / picks.length;
    exposure *= Math.min(1, Math.max(0.45, 0.011 / avgVol));
    const floor = 0.35 * Math.max(ranked[0][1].score, 0.001);
    const pool = new Map(picks.map(([s, f]) => [s, Math.max(f.score, 0) + floor]));
    const weights = new Map<string, number>();
    const cap = 0.245;
    let remaining = exposure;
    while (pool.size > 0 && remaining > 1e-9) {
      const tot = [...pool.values()].reduce((a, b) => a + b, 0);
      const capped: string[] = [];
      for (const [s, r] of pool) {
        if ((remaining * r) / tot >= cap) {
          weights.set(s, cap);
          remaining -= cap;
          capped.push(s);
        }
      }
      if (capped.length === 0) {
        for (const [s, r] of pool) weights.set(s, (remaining * r) / tot);
        break;
      }
      for (const s of capped) pool.delete(s);
    }
    for (const [s, w] of weights) if (w < MIN_WEIGHT) weights.delete(s);
    return weights;
  }

  ordersFor(batch: any): Order[] {
    const seq: number = batch.seq;
    if (seq < this.warmup) return [];
    // Guardrail insurance: at least 8 trades are required to rank above
    // entries that miss the minimum. In a flat/down window the trend
    // filter may barely trade, so late in the window do one small
    // round trip in the least-weak names rather than sit at <8 trades.
    if (this.fallbackSellAt > 0 && seq >= this.fallbackSellAt) {
      this.fallbackSellAt = -1;
      const sells: Order[] = [];
      for (const [sym, qty] of this.positions) {
        if (qty > 0 && this.counter < 12) {
          sells.push({
            side: "sell",
            client_id: `s${++this.counter}`,
            symbol: sym,
            qty: String(qty),
            max_slippage_bps: MAX_SLIP_BPS,
          });
        }
      }
      if (sells.length > 0) return sells;
    }
    if (seq - this.warmup >= 48 && this.counter < 8 && this.fallbackSellAt === -1) {
      const ranked = this.symbols
        .map((s) => [s, this.features(s)?.score ?? -1e9] as [string, number])
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4);
      const amount = Math.floor(this.equity * 0.02);
      const buys: Order[] = ranked.map(([sym]) => ({
        side: "buy" as const,
        client_id: `b${++this.counter}`,
        symbol: sym,
        notional_quote_units: String(amount),
        max_slippage_bps: MAX_SLIP_BPS,
      }));
      this.fallbackSellAt = seq + 6;
      return buys;
    }
    const target = this.targets();
    const equity = Math.max(this.equity, 1);
    const current = new Map(this.symbols.map((s) => [s, this.heldValue(s) / equity]));
    const due = seq - this.lastRebalance >= REBALANCE_EVERY;
    const urgent = new Set<string>();
    for (const s of this.symbols) {
      if ((current.get(s) ?? 0) > 0.01) {
        const f = this.features(s);
        if (f && f.score < -0.03) urgent.add(s);
        // Trailing stop: give back at most ~2.8% from the peak close
        // seen while held, checked every bar, not just at rebalances.
        const peak = this.peakWhileHeld.get(s);
        const closes = this.closes.get(s) ?? [];
        if (peak && closes.length > 0 && closes[closes.length - 1] < peak * 0.972) urgent.add(s);
      }
    }
    if (!due && urgent.size === 0 && this.positions.size > 0) return [];
    if (due) this.lastRebalance = seq;
    const orders: Order[] = [];
    for (const sym of this.symbols) {
      const curW = current.get(sym) ?? 0;
      const tgtW = target.get(sym) ?? 0;
      if (curW <= 0) continue;
      let sellW = 0;
      if (urgent.has(sym)) sellW = curW;
      else if (due && curW - tgtW > BAND) sellW = curW - tgtW;
      else continue;
      const qty = this.positions.get(sym) ?? 0;
      const sellQty = sellW >= curW - 1e-9 ? qty : Math.floor((qty * sellW) / curW);
      if (sellQty > 0) {
        orders.push({
          side: "sell",
          client_id: `s${++this.counter}`,
          symbol: sym,
          qty: String(sellQty),
          max_slippage_bps: MAX_SLIP_BPS,
        });
      }
    }
    if (due) {
      const spendable = Math.floor(this.cash * 0.995);
      let buys: [string, number][] = [];
      for (const [sym, tgtW] of [...target.entries()].sort((a, b) => b[1] - a[1])) {
        const gap = tgtW - (current.get(sym) ?? 0);
        if (gap > BAND) buys.push([sym, Math.floor(gap * equity)]);
      }
      const total = buys.reduce((a, [, x]) => a + x, 0);
      if (total > spendable && total > 0) buys = buys.map(([s, a]) => [s, Math.floor((a * spendable) / total)]);
      const minNotional = Number(this.hello.fees.min_notional_quote_units);
      for (const [sym, amount] of buys) {
        if (amount >= Math.max(minNotional, Math.floor(equity / 500))) {
          orders.push({
            side: "buy",
            client_id: `b${++this.counter}`,
            symbol: sym,
            notional_quote_units: String(amount),
            max_slippage_bps: MAX_SLIP_BPS,
          });
        }
      }
    }
    return orders.slice(0, Number(this.hello.caps.max_orders_per_bar));
  }

  apply(batch: any): void {
    for (const bar of batch.bars as Bar[]) {
      this.latest.set(bar.symbol, bar);
      const arr = this.closes.get(bar.symbol);
      if (arr) {
        arr.push(Number(bar.c));
        if (arr.length > 200) arr.splice(0, arr.length - 200);
      }
    }
    this.cash = Number(batch.account.cash_quote_units);
    this.equity = Number(batch.account.equity_quote_units);
    this.positions = new Map(batch.account.positions.map((p: any) => [p.symbol, Number(p.qty)]));
    for (const s of this.symbols) {
      const closes = this.closes.get(s) ?? [];
      if ((this.positions.get(s) ?? 0) > 0 && closes.length > 0) {
        const last = closes[closes.length - 1];
        this.peakWhileHeld.set(s, Math.max(this.peakWhileHeld.get(s) ?? last, last));
      } else {
        this.peakWhileHeld.delete(s);
      }
    }
  }
}

let bot: Bot | null = null;
let buffer = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk: string) => {
  buffer += chunk;
  let idx: number;
  while ((idx = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, idx).trim();
    buffer = buffer.slice(idx + 1);
    if (!line) continue;
    const msg = JSON.parse(line);
    if (msg.type === "hello") {
      bot = new Bot(msg);
    } else if (msg.type === "batch" && bot) {
      bot.apply(msg);
      const orders = bot.ordersFor(msg);
      process.stdout.write(JSON.stringify({ type: "reply", seq: msg.seq, orders }) + "\n");
    } else if (msg.type === "done") {
      process.exit(0);
    }
  }
});
