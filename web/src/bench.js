// Benchmark worker. Loads its own copy of the engine so the page's book is left
// alone, and reports one workload at a time.
import { fetchEngine } from "./engine.js";

const WORKLOADS = ["mixed", "add_cancel", "add_take", "snapshot"];
const BATCHES = 9;
const MIN_BATCH_MS = 40;
const MIN_CLOCK_STEPS = 100;   // keeps the clock's rounding near 1% of a batch

// The smallest step the clock takes, as the browser may round it heavily.
function clockStep() {
  let step = Infinity;
  for (let i = 0; i < 20; i++) {
    const start = performance.now();
    let now;
    do now = performance.now(); while (now === start);
    step = Math.min(step, now - start);
  }
  return step;
}

function time(run, iterations) {
  const start = performance.now();
  const operations = run(iterations);
  return { ms: performance.now() - start, operations };
}

function measure(run, targetMs) {
  let iterations = 1 << 14;
  // Growing the batch to length also gives the browser time to optimise.
  for (;;) {
    const { ms } = time(run, iterations);
    if (ms >= targetMs) break;
    iterations *= 2;
  }
  const batches = Array.from({ length: BATCHES }, () => time(run, iterations));
  const ms = batches.reduce((sum, b) => sum + b.ms, 0);
  const operations = batches.reduce((sum, b) => sum + b.operations, 0);
  const each = batches.map((b) => (b.ms * 1e6) / b.operations);
  return {
    operations,
    ms,
    nsPerOp: (ms * 1e6) / operations,
    fastest: Math.min(...each),
    slowest: Math.max(...each),
    shortestMs: Math.min(...batches.map((b) => b.ms)),
  };
}

try {
  const { wasm } = await fetchEngine();
  const step = clockStep();
  const targetMs = Math.max(MIN_BATCH_MS, MIN_CLOCK_STEPS * step);
  let operations = 0;
  let shortestMs = Infinity;
  for (const workload of WORKLOADS) {
    wasm.bench_prepare();
    const result = measure(wasm[`bench_${workload}`], targetMs);
    if (wasm.lob_rejects() !== 0) throw new Error("the engine rejected orders, so the timing is invalid");
    operations += result.operations;
    shortestMs = Math.min(shortestMs, result.shortestMs);
    postMessage({ workload, result });
  }
  postMessage({ done: { operations, step, shortestMs, batches: BATCHES } });
} catch (error) {
  postMessage({ error: error.message });
}
