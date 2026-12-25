import { ASK, BID, CANCEL, fetchEngine, FILL, NEW, VISITOR } from "./engine.js";

const RENDER_MS = 66;          // redraw about 15 times a second
const MAX_FRAME_MS = 100;      // do not catch up on time spent in the background
const CHUNK = 500;             // flow operations between reads of the event ring
const TAPE_ROWS = 40;
const ROW_PX = 21;             // line height of a table row in style.css
const FILL_ROWS = 50;

const $ = (id) => document.getElementById(id);
const sideName = (side) => (side === BID ? "buy" : "sell");
const sideClass = (side) => (side === BID ? "bid" : "ask");
const money = (tick) => (tick / 100).toFixed(2);
const whole = new Intl.NumberFormat("en-US");

let engine;
let wasm;
let paused = false;
let benchmarking = false;
let owed = 0;                  // flow operations due, as a fraction
let lastFrame = 0;
let lastRender = 0;
let centre = 0;                // price in the middle row of the ladder
let trades = [];
let fills = [];
const mine = new Map();        // id -> { id, side, price, size, row }

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function cell(row, className = "") {
  const td = row.insertCell();
  td.className = className;
  return td;
}

function say(message) {
  $("status").textContent = message;
}

// ---- engine events -------------------------------------------------------

function onEvent(e) {
  if (e.type === FILL) {
    trades.push(e);
    if (e.owner === VISITOR) fills.push({ ...e, role: "Maker" });
    if (e.aggressor === VISITOR) fills.push({ ...e, side: 1 - e.side, role: "Taker" });
    if (e.owner === VISITOR && e.aggressor !== VISITOR) {
      const left = wasm.lob_qty_of(e.id);
      say(`Your ${sideName(e.side)} order at ${money(e.price)} filled ${e.qty}${left ? ` with ${left} left` : " and is complete"}.`);
    }
  } else if (e.type === NEW && e.owner === VISITOR) {
    mine.set(e.id, { id: e.id, side: e.side, price: e.price, size: e.qty });
  } else if (e.type === CANCEL && e.owner === VISITOR) {
    say(`Cancelled ${e.qty} at ${money(e.price)}.`);
  }
}

function drain() {
  engine.drain(onEvent);
  if (trades.length > TAPE_ROWS) trades = trades.slice(-TAPE_ROWS);
  if (fills.length > FILL_ROWS) fills = fills.slice(-FILL_ROWS);
}

function runFlow(operations) {
  for (let left = operations; left > 0; left -= CHUNK) {
    wasm.flow_run(Math.min(left, CHUNK));
    drain();
  }
}

// ---- ladder --------------------------------------------------------------

const phone = matchMedia("(max-width: 640px)");
let ladderRows = [];

function buildLadder() {
  const body = $("ladder").tBodies[0];
  body.replaceChildren();
  ladderRows = Array.from({ length: phone.matches ? 17 : 25 }, (_, i) => {
    const row = body.insertRow();
    const ownBid = cell(row, "own");
    const bidCount = cell(row, "n");
    const bid = cell(row, "size bid");
    const price = cell(row, "px");
    const ask = cell(row, "size ask left");
    const askCount = cell(row, "n left");
    const ownAsk = cell(row, "own left");
    for (const size of [bid, ask]) {
      size.append(document.createElement("i"), document.createElement("span"));
    }
    const button = document.createElement("button");
    button.type = "button";
    button.tabIndex = i === 0 ? 0 : -1;
    price.append(button);
    return { row, ownBid, bidCount, bid, button, ask, askCount, ownAsk, price: 0 };
  });
  centre = 0;
}

function drawSize(td, volume, scale) {
  const [bar, label] = td.children;
  setText(label, volume ? whole.format(volume) : "");
  bar.style.width = `${(100 * volume) / scale}%`;
}

function renderLadder() {
  const bid = wasm.lob_best_bid();
  const ask = wasm.lob_best_ask();
  const half = (ladderRows.length - 1) / 2;
  const middle = bid >= 0 && ask >= 0 ? (bid + ask) / 2 : Math.max(bid, ask);
  // Prices hold still until the market nears the edge, so rows stay readable.
  if (middle >= 0 && Math.abs(middle - centre) > half / 2) centre = Math.round(middle);

  const own = new Map();
  for (const o of mine.values()) {
    const key = `${o.side}/${o.price}`;
    own.set(key, (own.get(key) ?? 0) + wasm.lob_qty_of(o.id));
  }
  const levels = ladderRows.map((_, i) => {
    const price = centre + half - i;
    return [wasm.lob_volume_at(BID, price), wasm.lob_volume_at(ASK, price)];
  });
  const scale = Math.max(1, ...levels.flat());
  ladderRows.forEach((r, i) => {
    const [bidVolume, askVolume] = levels[i];
    r.price = centre + half - i;
    drawSize(r.bid, bidVolume, scale);
    drawSize(r.ask, askVolume, scale);
    setText(r.bidCount, String(wasm.lob_count_at(BID, r.price) || ""));
    setText(r.askCount, String(wasm.lob_count_at(ASK, r.price) || ""));
    setText(r.ownBid, String(own.get(`${BID}/${r.price}`) ?? ""));
    setText(r.ownAsk, String(own.get(`${ASK}/${r.price}`) ?? ""));
    setText(r.button, money(r.price));
    r.row.className = r.price === bid ? "best-bid" : r.price === ask ? "best-ask" : "";
  });
}

$("ladder").addEventListener("click", (event) => {
  const td = event.target.closest("tbody td");
  const r = ladderRows.find(({ row }) => row === td?.parentElement);
  if (!r) return;
  const column = td.cellIndex;
  if (column !== 3) setTicket({ side: column < 3 ? BID : ASK });
  setTicket({ price: r.price, type: "limit" });
});

$("ladder").addEventListener("keydown", (event) => {
  const step = { ArrowUp: -1, ArrowDown: 1 }[event.key];
  const at = ladderRows.findIndex((r) => r.button === event.target);
  const next = ladderRows[at + step];
  if (at < 0 || !next) return;
  event.preventDefault();
  ladderRows[at].button.tabIndex = -1;
  next.button.tabIndex = 0;
  next.button.focus();
});

// ---- ticket --------------------------------------------------------------

const ticket = $("ticket");

function setTicket({ side, type, price }) {
  if (side !== undefined) ticket.elements.side.value = String(side);
  if (type !== undefined) ticket.elements.type.value = type;
  if (price !== undefined) ticket.elements.price.value = money(price);
  const market = ticket.elements.type.value === "market";
  ticket.elements.price.disabled = market;
  for (const button of $("pegs").children) button.disabled = market;
  const chosen = Number(ticket.elements.side.value);
  $("submit").textContent = `${chosen === BID ? "Buy" : "Sell"} ${ticket.elements.type.value}`;
  $("submit").className = `submit ${sideClass(chosen)}`;
}

ticket.addEventListener("change", () => setTicket({}));

$("pegs").addEventListener("click", (event) => {
  const touch = event.target.dataset.touch;
  if (touch === undefined) return;
  const price = Number(touch) === BID ? wasm.lob_best_bid() : wasm.lob_best_ask();
  if (price >= 0) setTicket({ price });
});

ticket.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!engine) return;
  const side = Number(ticket.elements.side.value);
  const qty = Number(ticket.elements.qty.value);
  const limit = ticket.elements.type.value === "limit";
  drain();
  const before = wasm.lob_cum_volume();
  let id = 0;
  if (limit) id = wasm.lob_limit(side, Math.round(ticket.elements.price.valueAsNumber * 100), qty, VISITOR);
  else wasm.lob_market(side, qty, VISITOR);
  const filled = wasm.lob_cum_volume() - before;
  drain();

  const verb = side === BID ? "Bought" : "Sold";
  if (id < 0) say("The engine rejected that order.");
  else if (id > 0) {
    mine.get(id).size = qty;
    const ahead = whole.format(wasm.lob_queue_ahead(id));
    say(filled
      ? `${verb} ${filled} at once, and the other ${qty - filled} now rest in the book.`
      : `Resting ${qty} at ${money(mine.get(id).price)} with ${ahead} shares ahead.`);
  } else say(filled === qty ? `${verb} ${filled} against resting orders.` : `${verb} ${filled} of ${qty} before the book ran out.`);
  render();
});

// ---- visitor's orders and fills ------------------------------------------

function buildOrderRow(order) {
  const row = $("orders").tBodies[0].insertRow();
  const side = cell(row, `left ${sideClass(order.side)}`);
  side.textContent = order.side === BID ? "Buy" : "Sell";
  cell(row).textContent = money(order.price);
  const left = cell(row);
  const queue = cell(row, "left queue");
  const label = document.createElement("span");
  const track = document.createElement("div");
  track.className = `track ${sideClass(order.side)}`;
  const own = document.createElement("i");
  track.append(own);
  queue.append(label, track);
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Cancel";
  button.setAttribute("aria-label", `Cancel ${sideName(order.side)} at ${money(order.price)}`);
  button.addEventListener("click", () => cancelOrders([order.id]));
  cell(row).append(button);
  return { row, left, label, own, button };
}

function cancelOrders(ids) {
  drain();
  for (const id of ids) wasm.lob_cancel(id);
  drain();
  if (ids.length > 1) say(`Cancelled ${ids.length} orders.`);
  render();
}

function renderOrders() {
  for (const [id, order] of mine) {
    const left = wasm.lob_qty_of(id);
    if (left === 0) {
      mine.delete(id);
      if (order.ui) {
        const focused = order.ui.row.contains(document.activeElement);
        order.ui.row.remove();
        if (focused) $("h-orders").focus();
      }
      continue;
    }
    order.ui ??= buildOrderRow(order);
    const ahead = wasm.lob_queue_ahead(id);
    const level = wasm.lob_volume_at(order.side, order.price);
    setText(order.ui.left, `${whole.format(left)}/${whole.format(order.size)}`);
    setText(order.ui.label, ahead ? `${whole.format(ahead)} ahead` : "First in line");
    order.ui.own.style.left = `${(100 * ahead) / level}%`;
    order.ui.own.style.width = `${(100 * left) / level}%`;
  }
  $("cancel-all").disabled = mine.size === 0;
  $("no-orders").hidden = mine.size > 0;
  $("orders").hidden = mine.size === 0;
}

$("cancel-all").addEventListener("click", () => cancelOrders([...mine.keys()]));

// Newest first. Rows are reused, because the tape can change completely
// between two redraws.
function renderRows(table, items, columns) {
  const body = table.tBodies[0];
  while (body.rows.length > items.length) body.deleteRow(-1);
  while (body.rows.length < items.length) {
    const row = body.insertRow();
    for (let i = 0; i < columns.length; i++) row.insertCell();
  }
  items.toReversed().forEach((item, i) => {
    const { cells } = body.rows[i];
    columns.forEach(([text, className], c) => {
      setText(cells[c], text(item));
      cells[c].className = className(item);
    });
  });
}

const sideCell = (side) => (side === BID ? "Buy" : "Sell");
const plain = () => "";
const left = () => "left";

function takerText(t) {
  const taker = sideCell(1 - t.side);
  if (t.aggressor === VISITOR) return `${taker}, you`;
  return t.owner === VISITOR ? `${taker} ${t.side === ASK ? "from" : "to"} you` : taker;
}

// Only whole rows are drawn, as many as the panel has room for.
let tapeRows = TAPE_ROWS;
new ResizeObserver(([{ contentRect }]) => {
  const head = $("tape").tHead.getBoundingClientRect().bottom - $("h-tape").getBoundingClientRect().top;
  tapeRows = Math.max(1, Math.floor((contentRect.height - head) / ROW_PX));
}).observe($("tape").parentElement);

function renderTrades() {
  renderRows($("tape"), trades.slice(-tapeRows), [
    [(t) => whole.format(t.seq), left],
    [(t) => money(t.price), (t) => sideClass(1 - t.side)],
    [(t) => whole.format(t.qty), plain],
    [takerText, (t) => (t.owner === VISITOR || t.aggressor === VISITOR ? "left you" : "left")],
  ]);
  renderRows($("fills"), fills, [
    [(f) => whole.format(f.seq), left],
    [(f) => sideCell(f.side), (f) => `left ${sideClass(f.side)}`],
    [(f) => money(f.price), plain],
    [(f) => whole.format(f.qty), plain],
    [(f) => f.role, left],
  ]);
  $("no-fills").hidden = fills.length > 0;
  $("fills").hidden = fills.length === 0;
}

// ---- page ----------------------------------------------------------------

function render() {
  const bid = wasm.lob_best_bid();
  const ask = wasm.lob_best_ask();
  const last = wasm.lob_last_trade_price();
  setText($("s-bid"), bid < 0 ? "none" : money(bid));
  setText($("s-ask"), ask < 0 ? "none" : money(ask));
  setText($("s-spread"), bid < 0 || ask < 0 ? "none" : money(ask - bid));
  setText($("s-last"), last < 0 ? "none" : money(last));
  setText($("s-volume"), whole.format(wasm.lob_cum_volume()));
  setText($("s-resting"), whole.format(wasm.lob_live_orders()));
  setText($("s-events"), whole.format(wasm.lob_events_total()));
  renderOrders();
  renderLadder();
  renderTrades();
}

function frame(now) {
  requestAnimationFrame(frame);
  const elapsed = Math.min(now - lastFrame, MAX_FRAME_MS);
  lastFrame = now;
  if (paused || benchmarking) return;
  owed += (elapsed / 1000) * Number(document.querySelector("input[name=speed]:checked").value);
  const due = Math.floor(owed);
  owed -= due;
  if (due) runFlow(due);
  if (now - lastRender >= RENDER_MS) {
    lastRender = now;
    render();
  }
}

function restart() {
  mine.clear();
  $("orders").tBodies[0].replaceChildren();
  trades = [];
  fills = [];
  owed = 0;
  centre = 0;
  engine.start(Number($("seed").value) >>> 0);
  drain();
  render();
  setTicket({ price: wasm.lob_best_bid() });
}

$("restart").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!engine) return;
  restart();
  say(`Restarted the flow from seed ${$("seed").value}.`);
});

$("pause").addEventListener("click", () => {
  paused = !paused;
  $("pause").textContent = paused ? "Resume" : "Pause";
  $("step").disabled = !paused;
  if (engine) render();
});

$("step").addEventListener("click", () => {
  if (!engine) return;
  runFlow(1);
  render();
});

phone.addEventListener("change", () => {
  buildLadder();
  if (engine) render();
});

// ---- benchmark -----------------------------------------------------------

function rate(perSecond) {
  return perSecond >= 1e6 ? `${(perSecond / 1e6).toFixed(1)} M` : `${(perSecond / 1e3).toFixed(0)} k`;
}

$("bench").addEventListener("click", () => {
  const button = $("bench");
  const worker = new Worker(new URL("bench.js", import.meta.url), { type: "module" });
  const finish = (message) => {
    worker.terminate();
    benchmarking = false;
    button.disabled = false;
    $("bench-status").textContent = message;
  };
  benchmarking = true;
  button.disabled = true;
  $("bench-status").textContent = "Running the benchmark now, which takes a few seconds.";
  for (const td of $("results").querySelectorAll("td")) td.textContent = "-";

  worker.onerror = () => finish("The benchmark worker could not start in this browser.");
  worker.onmessage = ({ data }) => {
    if (data.error) return finish(`The benchmark stopped because ${data.error}.`);
    if (data.done) {
      const { operations, step, shortestMs, batches } = data.done;
      return finish(`Timed ${(operations / 1e6).toFixed(0)} million operations in ${batches} batches per workload, the shortest lasting ${shortestMs.toFixed(0)} ms. This browser's clock moves in steps of about ${Number(step.toPrecision(2))} ms.`);
    }
    const cells = $("results").querySelector(`[data-workload=${data.workload}]`).querySelectorAll("td");
    const { nsPerOp, fastest, slowest } = data.result;
    cells[0].textContent = rate(1e9 / nsPerOp);
    cells[1].textContent = nsPerOp.toFixed(1);
    cells[2].textContent = `${fastest.toFixed(1)} to ${slowest.toFixed(1)}`;
  };
});

buildLadder();
try {
  engine = await fetchEngine();
  wasm = engine.wasm;
  restart();
  requestAnimationFrame((now) => {
    lastFrame = now;
    frame(now);
  });
} catch (error) {
  $("failure").textContent = `The engine could not be loaded. The browser reported "${error.message}".`;
  $("failure").hidden = false;
  throw error;
}
