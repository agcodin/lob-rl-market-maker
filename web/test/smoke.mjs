// Opens web/dist in headless Chrome, served from a subpath the way GitHub Pages
// serves it, and uses the page at desktop and phone sizes. Any console error,
// uncaught exception or failed request fails the run. Needs Node 22 or later
// and an installed Chrome, and no packages.
//
//   node web/test/smoke.mjs [directory for screenshots]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";

const SHOTS = process.argv[2];
const BASE = "/lob-rl-market-maker/";
const DIST = new URL("../dist/", import.meta.url);
const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm" };
const KEY_CODES = { Enter: 13, ArrowDown: 40 };
const CHROME = process.env.CHROME ?? [
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
].find(existsSync);
assert(CHROME, "Chrome was not found, so set CHROME to its path");

const server = createServer(async (request, response) => {
  const path = request.url.startsWith(BASE) ? request.url.slice(BASE.length) || "index.html" : "";
  try {
    assert(/^[\w.]+$/.test(path));
    const body = await readFile(new URL(path, DIST));
    response.writeHead(200, { "content-type": TYPES[extname(path)] }).end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const url = `http://127.0.0.1:${server.address().port}${BASE}`;

const profile = await mkdtemp(join(tmpdir(), "lob-smoke-"));
const chrome = spawn(CHROME, [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", ...(process.env.CI ? ["--no-sandbox"] : []), "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });

async function connect() {
  const address = await new Promise((resolve, reject) => {
    let log = "";
    chrome.on("error", reject);
    chrome.on("exit", () => reject(new Error(`Chrome exited early: ${log}`)));
    chrome.stderr.on("data", (data) => {
      log += data;
      const found = log.match(/DevTools listening on (ws:\S+)/);
      if (found) resolve(found[1]);
    });
  });
  const socket = new WebSocket(address);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = reject;
  });
  const waiting = new Map();
  const listeners = [];
  let last = 0;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (!message.id) return listeners.forEach((listen) => listen(message));
    const { resolve, reject } = waiting.get(message.id);
    waiting.delete(message.id);
    message.error ? reject(new Error(message.error.message)) : resolve(message.result);
  };
  return {
    listeners,
    send: (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      waiting.set(++last, { resolve, reject });
      socket.send(JSON.stringify({ id: last, method, params, sessionId }));
    }),
  };
}

async function visit(browser, { name, width, height, scale, mobile, scheme }) {
  const { targetId } = await browser.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await browser.send("Target.attachToTarget", { targetId, flatten: true });
  const send = (method, params) => browser.send(method, params, sessionId);
  const problems = [];
  browser.listeners.push(({ sessionId: from, method, params }) => {
    if (from !== sessionId) return;
    if (method === "Runtime.exceptionThrown") problems.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    if (method === "Runtime.consoleAPICalled" && ["error", "warning", "assert"].includes(params.type)) problems.push(JSON.stringify(params.args));
    if (method === "Log.entryAdded" && ["error", "warning"].includes(params.entry.level)) problems.push(`${params.entry.text} ${params.entry.url ?? ""}`);
    if (method === "Network.loadingFailed") problems.push(params.errorText);
  });
  for (const domain of ["Runtime", "Log", "Network", "Page"]) await send(`${domain}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile });
  if (mobile) await send("Emulation.setTouchEmulationEnabled", { enabled: true });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });

  const run = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(`${name}: ${exceptionDetails.exception?.description ?? exceptionDetails.text}`);
    return result.value;
  };
  const until = async (expression, what, seconds = 30) => {
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await new Promise((r) => setTimeout(r, 50))) {
      if (await run(expression)) return;
    }
    assert.fail(`${name}: timed out waiting for ${what}. Problems so far: ${problems.join("; ") || "none"}`);
  };
  const press = async (key, text) => {
    await send("Input.dispatchKeyEvent", { type: "keyDown", key, code: key, text, windowsVirtualKeyCode: KEY_CODES[key] });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key, code: key, windowsVirtualKeyCode: KEY_CODES[key] });
  };
  const text = (selector) => run(`document.querySelector(${JSON.stringify(selector)}).textContent`);
  const click = (selector) => run(`document.querySelector(${JSON.stringify(selector)}).click()`);
  // Captures from the top of the page to the bottom of the given element.
  const shot = async (label, selector) => {
    if (!SHOTS) return;
    const bottom = await run(`scrollTo(0, 0), document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect().bottom + 10`);
    const { data } = await send("Page.captureScreenshot", {
      captureBeyondViewport: true, clip: { x: 0, y: 0, width, height: bottom, scale: 1 },
    });
    await mkdir(SHOTS, { recursive: true });
    await writeFile(join(SHOTS, `${name}-${label}.png`), Buffer.from(data, "base64"));
  };

  await send("Page.navigate", { url });
  await until(`document.querySelectorAll("#tape tbody tr").length > 5`, "trades on the tape");
  await click(`[name=speed][value="500"]`);
  await until(`Number(document.querySelector("#s-events").textContent.replaceAll(",", "")) > 1500`, "faster flow");
  await click(`[name=speed][value="50"]`);

  await click("#pause");
  const events = await text("#s-events");
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(await text("#s-events"), events, "events moved while paused");
  await click("#step");
  assert.notEqual(await text("#s-events"), events, "one step did nothing");

  // Join both touches, then submit a third order from the keyboard.
  await click(`[data-touch="0"]`);
  await click("#submit");
  await click(`[name=side][value="1"]`);
  await click(`[data-touch="1"]`);
  await click("#submit");
  await run(`document.querySelector("#price").value = (Number(document.querySelector("#price").value) + 0.02).toFixed(2); document.querySelector("#qty").focus()`);
  await press("Enter", "\r");
  assert.equal(await run(`document.querySelectorAll("#orders tbody tr").length`), 3, "three orders should rest");
  assert.match(await text("#orders tbody"), /ahead|First in line/);
  assert(await run(`(({ scrollWidth, clientWidth }) => scrollWidth <= clientWidth)(document.querySelector(".orders"))`), `${name}: the orders table is cut off`);

  await run(`document.querySelector("#ladder button[tabindex='0']").focus()`);
  await press("ArrowDown");
  assert(await run(`document.activeElement === document.querySelectorAll("#ladder button")[1]`), "arrow key did not move along the ladder");

  await click(`[name=type][value="market"]`);
  await click("#submit");
  assert.match(await text("#status"), /^Sold \d+/);
  assert.match(await text("#fills tbody"), /Taker/);
  await click(`[name=type][value="limit"]`);

  await click("#pause");
  await until(`/Maker/.test(document.querySelector("#fills tbody").textContent)`, "a resting order to fill", 60);
  await shot("live", "main");
  await click("#pause");
  if (await run(`!document.querySelector("#cancel-all").disabled`)) await click("#cancel-all");
  assert.equal(await run(`document.querySelectorAll("#orders tbody tr").length`), 0, "orders left after cancelling");

  await click(`[name=speed][value="50000"]`);
  await click("#pause");
  await until(`Number(document.querySelector("#s-events").textContent.replaceAll(",", "")) > 60000`, "fast flow");
  await click(`[name=speed][value="50"]`);

  await click("#bench");
  await until(`!document.querySelector("#bench").disabled`, "the benchmark", 120);
  assert.match(await text("#bench-status"), /^Timed \d+ million operations/);
  assert(await run(`[...document.querySelectorAll("#results td:nth-of-type(2)")].every((td) => Number(td.textContent) > 0)`), "a workload has no result");
  assert(await run(`document.documentElement.scrollWidth <= innerWidth`), `${name}: the page scrolls sideways`);
  await shot("full", "footer");

  assert.deepEqual(problems, [], `${name}: browser problems`);
  console.log(`ok  ${name} ${width}x${height} ${scheme}, no console errors`);
  await browser.send("Target.closeTarget", { targetId });
}

try {
  const browser = await connect();
  await visit(browser, { name: "desktop", width: 1280, height: 860, scale: 2, mobile: false, scheme: "light" });
  await visit(browser, { name: "desktop-dark", width: 1280, height: 860, scale: 2, mobile: false, scheme: "dark" });
  await visit(browser, { name: "tablet", width: 820, height: 1100, scale: 1, mobile: true, scheme: "light" });
  await visit(browser, { name: "phone", width: 375, height: 812, scale: 2, mobile: true, scheme: "light" });
  await visit(browser, { name: "phone-dark", width: 375, height: 812, scale: 2, mobile: true, scheme: "dark" });
} finally {
  if (chrome.exitCode === null) {
    const gone = new Promise((resolve) => chrome.on("exit", resolve));
    chrome.kill();
    await gone;
  }
  server.close();
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
