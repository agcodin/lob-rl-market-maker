// Replays seeded operation streams through the WebAssembly build of the C++
// engine and through reference-book.mjs, and stops at the first difference.
//
//   node web/test/differential.mjs [operations per stream]
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { ASK, BID, CANCEL, FILL, loadEngine, NEW, VISITOR } from "../src/engine.js";
import { ReferenceBook } from "./reference-book.mjs";

const OPERATIONS = Number(process.argv[2] ?? 50_000);
assert(OPERATIONS > 0, "operations per stream must be a positive number");
const LAST_TICK = (1 << 17) - 1;

const bytes = await readFile(new URL("../dist/lob.wasm", import.meta.url));

function generator(seed) {              // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// assert.equal builds no message unless it fails, but this runs millions of
// times, so the comparison itself is done here.
function same(actual, expected, what, detail = "") {
  if (actual !== expected) assert.fail(`${what} ${detail}: engine ${actual}, reference ${expected}`);
}

// Every price level, every order, and every order's place in its queue.
function compareBooks(wasm, slow, engineId, low, high) {
  const width = high - low + 1;
  const volume = new Array(2 * width).fill(0);
  const count = new Array(2 * width).fill(0);
  for (const o of slow.orders) {
    const level = o.side * width + o.price - low;
    const id = engineId.get(o.id);
    same(wasm.lob_qty_of(id), o.qty, "order quantity", o.id);
    same(wasm.lob_queue_ahead(id), volume[level], "queue position", o.id);
    volume[level] += o.qty;
    count[level] += 1;
  }
  for (let level = 0; level < 2 * width; level++) {
    const side = level < width ? BID : ASK;
    const price = low + (level % width);
    same(wasm.lob_volume_at(side, price), volume[level], "volume", `side ${side} price ${price}`);
    same(wasm.lob_count_at(side, price), count[level], "count", `side ${side} price ${price}`);
  }
}

async function replay({ name, seed, low, high, cancels, markets, passive }) {
  const engine = await loadEngine(bytes);
  const { wasm } = engine;
  const slow = new ReferenceBook();
  const random = generator(seed);
  const int = (from, to) => from + Math.floor(random() * (to - from + 1));
  const middle = Math.floor((low + high) / 2);
  const engineId = new Map();           // reference id -> engine id
  const seen = new Set();               // engine ids, which must never repeat
  const issued = [];                    // reference ids, dead ones included
  const tally = { limits: 0, markets: 0, cancels: 0, staleCancels: 0, fills: 0, rejects: 0, peakOrders: 0 };
  let step = 0;
  let operation = "";

  try {
    for (; step < OPERATIONS; step++) {
      const roll = random();
      const side = int(BID, ASK);
      const owner = int(0, 3);
      if (roll < cancels && issued.length) {
        // Mostly live orders from anywhere in a queue, then old ids that may be
        // dead and may point at a recycled slot, then one never issued.
        const pick = random();
        const id = pick < 0.8 && slow.orders.length ? slow.orders[int(0, slow.orders.length - 1)].id
          : pick < 0.98 ? issued[int(0, issued.length - 1)] : -7;
        operation = `cancel(${id})`;
        const cancelled = slow.cancel(id);
        same(!!wasm.lob_cancel(engineId.get(id) ?? id), cancelled, "cancel result");
        tally[cancelled ? "cancels" : "staleCancels"]++;
      } else if (roll < cancels + markets) {
        const qty = random() < 0.01 ? int(-1, 0) : int(1, 90);
        operation = `market(${side}, ${qty}, ${owner})`;
        same(wasm.lob_market(side, qty, owner), slow.market(side, qty, owner), "filled quantity");
        tally.markets++;
      } else {
        const bad = random() < 0.01;
        const price = bad && random() < 0.5 ? [-1, LAST_TICK + 1][int(0, 1)]
          : random() >= passive ? int(low, high)
          : side === BID ? int(low, middle - 1) : int(middle + 1, high);
        const qty = bad ? int(-1, 1) : int(1, 40);
        operation = `limit(${side}, ${price}, ${qty}, ${owner})`;
        const a = wasm.lob_limit(side, price, qty, owner);
        const b = slow.limit(side, price, qty, owner);
        same(Math.sign(a), Math.sign(b), "limit outcome");
        if (b > 0) {
          assert(!seen.has(a), "engine reused an order id");
          seen.add(a);
          engineId.set(b, a);
          issued.push(b);
        }
        tally.limits++;
      }

      const actual = [];
      same(engine.drain((e) => actual.push(e)), 0, "events dropped");
      const expected = slow.events.map((e) => ({ ...e, id: engineId.get(e.id) ?? e.id }));
      assert.deepEqual(actual, expected, "events differ");
      for (const e of actual) if (e.type === FILL) tally.fills++;
      slow.events.length = 0;

      same(wasm.lob_best_bid(), slow.best(BID), "best bid");
      same(wasm.lob_best_ask(), slow.best(ASK), "best ask");
      same(wasm.lob_last_trade_price(), slow.lastTrade, "last trade price");
      same(wasm.lob_cum_volume(), slow.volume, "cumulative volume");
      same(wasm.lob_rejects(), slow.rejects, "rejects");
      same(wasm.lob_live_orders(), slow.orders.length, "live orders");
      compareBooks(wasm, slow, engineId, low, high);
      tally.peakOrders = Math.max(tally.peakOrders, slow.orders.length);
    }
  } catch (error) {
    error.message = `${name}, seed ${seed}, step ${step}, ${operation}: ${error.message}`;
    throw error;
  }
  tally.rejects = slow.rejects;
  for (const [what, n] of Object.entries(tally)) assert(n > 0, `${name} never exercised ${what}`);
  console.log(`ok  ${name}: ${OPERATIONS} operations ${JSON.stringify(tally)}`);
}

// The page draws the book from queries and the tape from events. Rebuilding the
// book from the events alone checks that the two views agree while the C++ flow
// generator is running, and that the generator leaves visitor orders alone.
async function checkFlow(seed) {
  const engine = await loadEngine(bytes);
  const { wasm } = engine;
  const levels = new Map();
  const mine = new Set();
  let hash = 0;
  let dropped = 0;
  const visit = (e) => {
    hash = (Math.imul(hash, 31) + e.type * 7 + e.side + e.price * 13 + e.qty) | 0;
    if (e.type === CANCEL) assert(!mine.has(e.id), "flow cancelled a visitor's order");
    const key = `${e.side}/${e.price}`;
    levels.set(key, (levels.get(key) ?? 0) + (e.type === NEW ? e.qty : -e.qty));
  };
  engine.start(seed);
  let spread = 0;
  let low = Infinity;
  let high = 0;
  for (let i = 0; i < 2000; i++) {
    wasm.flow_run(100);
    dropped += engine.drain(visit);
    if (i % 50 === 0) {
      const side = i % 100 ? ASK : BID;
      const price = side === ASK ? wasm.lob_best_ask() + 2 : wasm.lob_best_bid() - 2;
      mine.add(wasm.lob_limit(side, price, 25, VISITOR));
      dropped += engine.drain(visit);
    }
    const bid = wasm.lob_best_bid();
    const ask = wasm.lob_best_ask();
    assert(bid < 0 || ask < 0 || bid < ask, "crossed book");
    spread += (ask - bid) / 2000;
    low = Math.min(low, bid);
    high = Math.max(high, ask);
  }
  same(dropped, 0, "events dropped");
  same(wasm.lob_rejects(), 0, "rejects");
  for (const [key, volume] of levels) {
    const [side, price] = key.split("/").map(Number);
    same(wasm.lob_volume_at(side, price), volume, "volume rebuilt from events", key);
  }
  return { hash, liveOrders: wasm.lob_live_orders(), meanSpread: +spread.toFixed(2), low, high };
}

// `passive` is the share of limit orders kept on their own side of the band. The
// rest are priced anywhere in it, so about half of those cross.
const streams = [
  { name: "narrow band", seed: 1, low: 9990, high: 10010, cancels: 0.3, markets: 0.12, passive: 0.6 },
  { name: "wide band", seed: 2, low: 9950, high: 10050, cancels: 0.35, markets: 0.12, passive: 0.7 },
  { name: "deep queues", seed: 3, low: 9995, high: 10005, cancels: 0.44, markets: 0.04, passive: 0.95 },
  { name: "bottom of the grid", seed: 4, low: 0, high: 30, cancels: 0.35, markets: 0.12, passive: 0.6 },
  { name: "top of the grid", seed: 5, low: LAST_TICK - 30, high: LAST_TICK, cancels: 0.35, markets: 0.12, passive: 0.6 },
];
for (const stream of streams) await replay(stream);
console.log(`ok  ${streams.length * OPERATIONS} operations, books and fills identical after every one`);

const first = await checkFlow(7);
assert.deepEqual(await checkFlow(7), first, "the same seed must give the same flow");
assert.notEqual((await checkFlow(8)).hash, first.hash, "different seeds must differ");
console.log(`ok  synthetic flow, 200000 operations: ${JSON.stringify(first)}`);
