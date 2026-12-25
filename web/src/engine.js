// Loads lob.wasm and exposes the C++ engine. Runs in the page, in the benchmark
// worker and in Node.

export const BID = 0;
export const ASK = 1;
export const VISITOR = 1;   // owner tag of orders placed on the page; 0 is the flow

export const NEW = 0;
export const FILL = 1;
export const CANCEL = 2;

const EVENT_BYTES = 48;     // sizeof(lob::Event), asserted in types.hpp

export async function loadEngine(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  instance.exports._initialize();
  return new Engine(instance.exports);
}

export async function fetchEngine() {
  const response = await fetch(new URL("lob.wasm", import.meta.url));
  if (!response.ok) throw new Error(`lob.wasm: HTTP ${response.status}`);
  return loadEngine(await response.arrayBuffer());
}

class Engine {
  constructor(wasm) {
    this.wasm = wasm;
    this.view = new DataView(wasm.memory.buffer);   // memory never grows
    this.events = wasm.lob_events();
    this.capacity = wasm.lob_events_capacity();
    this.read = 0;
  }

  start(seed) {
    this.wasm.flow_start(seed);
    this.read = 0;
  }

  // Calls `visit` for every event since the last call and returns how many were
  // overwritten in the ring before they could be read.
  drain(visit) {
    const { view } = this;
    const total = this.wasm.lob_events_total();
    const dropped = Math.max(0, total - this.read - this.capacity);
    for (let n = this.read + dropped; n < total; n++) {
      const at = this.events + (n % this.capacity) * EVENT_BYTES;
      visit({
        seq: Number(view.getBigInt64(at, true)),
        type: view.getInt32(at + 8, true),
        side: view.getInt32(at + 12, true),
        id: Number(view.getBigInt64(at + 16, true)),
        price: view.getInt32(at + 32, true),
        qty: view.getInt32(at + 36, true),
        owner: view.getUint8(at + 40),
        aggressor: view.getUint8(at + 41),
      });
    }
    this.read = total;
    return dropped;
  }
}
