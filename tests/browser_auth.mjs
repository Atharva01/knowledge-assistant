import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdtempSync, readFileSync, rmSync, createReadStream } from "node:fs";
import os from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const staticDir = path.join(root, "backend", "static");
const browserPath = process.env.CHROME_BIN || findBrowser();
const profile = mkdtempSync(path.join(os.tmpdir(), "rag-one-shot-browser-"));
let browser;
let currentRefresh = null;
let refreshSequence = 0;
let accessSequence = 0;
const usedRefresh = new Set();
const accessTokens = new Set();
const refreshLog = [];
const chatBodies = [];
let questionOpen = true;  // the fake server's thread "t-left" was left in the middle of a question
const QUESTION = { id: "i1", message: "Which paper <b>do</b> you mean?", options: ["Paper <i>A</i>", "B"] };
const flags = [];
const chats = [];
let failNextChat = false;  // the next /chat answers 429 once

function findBrowser() {
  const candidates = process.platform === "win32"
    ? [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
      ]
    : ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"];
  return candidates.find(existsSync) || "google-chrome";
}

function send(res, status, body, headers = {}) {
  const data = body == null ? "" : JSON.stringify(body);
  res.writeHead(status, { "content-type": "application/json", "content-length": Buffer.byteLength(data), ...headers });
  res.end(data);
}

function bearer(req) {
  return (req.headers.authorization || "").replace(/^Bearer\s+/i, "");
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  if (req.method === "GET" && url.pathname === "/login") return createReadStream(path.join(staticDir, "login.html")).pipe(res);
  if (req.method === "GET" && url.pathname === "/") return createReadStream(path.join(staticDir, "index.html")).pipe(res);
  if (req.method === "GET" && url.pathname.startsWith("/static/")) {
    const name = path.basename(url.pathname);
    const type = name.endsWith(".js") ? "text/javascript" : name.endsWith(".css") ? "text/css" : "application/octet-stream";
    res.writeHead(200, { "content-type": type });
    return createReadStream(path.join(staticDir, name)).pipe(res);
  }
  if (req.method === "GET" && url.pathname === "/auth/options") return send(res, 200, { signup: true, mode: "open" });
  if (req.method === "POST" && url.pathname === "/auth/login") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const credentials = JSON.parse(body);
    if (credentials.username !== "tester" || credentials.password !== "correct horse") return send(res, 401, { detail: "wrong username or password" });
    currentRefresh = `r${++refreshSequence}`;
    const access = `a${++accessSequence}`;
    accessTokens.add(access);
    return send(res, 200, { access_token: access, username: "tester", expires_in: 3600 }, {
      "set-cookie": `refresh_token=${currentRefresh}; Path=/auth; HttpOnly; SameSite=Strict`,
    });
  }
  if (req.method === "POST" && url.pathname === "/auth/refresh") {
    const cookie = (req.headers.cookie || "").match(/(?:^|;\s*)refresh_token=([^;]+)/)?.[1] || null;
    await delay(150);
    if (!cookie || cookie !== currentRefresh || usedRefresh.has(cookie)) {
      refreshLog.push(401);
      return send(res, 401, { detail: "please log in again" }, {
        "set-cookie": "refresh_token=; Path=/auth; Max-Age=0; HttpOnly; SameSite=Strict",
      });
    }
    usedRefresh.add(cookie);
    currentRefresh = `r${++refreshSequence}`;
    const access = `a${++accessSequence}`;
    accessTokens.add(access);
    refreshLog.push(200);
    return send(res, 200, { access_token: access, username: "tester", expires_in: 3600 }, {
      "set-cookie": `refresh_token=${currentRefresh}; Path=/auth; HttpOnly; SameSite=Strict`,
    });
  }
  if (req.method === "POST" && url.pathname === "/auth/logout") {
    currentRefresh = null;
    return send(res, 204, null, {
      "set-cookie": "refresh_token=; Path=/auth; Max-Age=0; HttpOnly; SameSite=Strict",
    });
  }
  if (req.method === "POST" && url.pathname === "/feedback") {
    let body = "";
    for await (const chunk of req) body += chunk;
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    flags.push(JSON.parse(body));
    return send(res, 201, { id: flags.length, run_id: flags.at(-1).run_id, kind: "answer", verdict: flags.at(-1).verdict });
  }
  if (req.method === "POST" && url.pathname === "/chat") {
    let body = "";
    for await (const chunk of req) body += chunk;
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    if (failNextChat) { failNextChat = false; return send(res, 429, { detail: "quota used up" }); }
    const asked = JSON.parse(body);
    chatBodies.push(asked);
    questionOpen = false;
    if (!asked.resume && asked.messages[0]?.content === "when was it?") {  // a new question: the agent stops to ask which paper
      const stop = { type: "RUN_FINISHED", outcome: { type: "interrupt", interrupts: [{ id: "i2", reason: "langgraph:interrupt", message: "Which year?",
        metadata: { langgraph: { raw: { message: "Which year?", options: ["2021", "2022"] } } } }] } };
      res.writeHead(200, { "content-type": "text/event-stream" });
      return res.end([{ type: "RUN_STARTED" }, stop].map((e) => `data: ${JSON.stringify(e)}

`).join(""));
    }
    if (!asked.resume) chats.push(asked);  // an ordinary message: the feedback scenarios read these
    const mid = "m" + chatBodies.length, reply = asked.resume ? "You chose B." : "210 cases.";
    const events = [{ type: "RUN_STARTED" }, { type: "TEXT_MESSAGE_START", messageId: mid },
      { type: "TEXT_MESSAGE_CONTENT", messageId: mid, delta: reply }, { type: "TEXT_MESSAGE_END", messageId: mid }, { type: "RUN_FINISHED" }];
    res.writeHead(200, { "content-type": "text/event-stream" });
    return res.end(events.map((e) => `data: ${JSON.stringify(e)}

`).join(""));
  }
  if (req.method === "GET" && /^\/threads\/[^/]+\/pause$/.test(url.pathname)) {  // only "t-left" has a question open
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    const open = url.pathname === "/threads/t-left/pause" && questionOpen;
    res.writeHead(200, { "content-type": "application/json" });  // the real endpoint answers the JSON text `null` when nothing is open
    return res.end(JSON.stringify(open ? QUESTION : null));
  }
  if (req.method === "GET" && url.pathname === "/threads/t-left/messages") {
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    return send(res, 200, [{ role: "user", content: "which paper?" }, { role: "question", content: QUESTION.message }]);
  }
  if (req.method === "GET" && url.pathname === "/threads/t-flag/messages") {
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    return send(res, 200, [{ role: "user", content: "how many cases?" }, { role: "assistant", content: "285 cases", run_id: "run-9", feedback: null, verdict_due_for: null }]);
  }
  if (req.method === "GET" && url.pathname === "/threads/t-due/messages") {  // a corrected answer that nobody rated yet
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    return send(res, 200, [{ role: "user", content: "how many cases?" }, { role: "assistant", content: "285 cases", run_id: "run-7", feedback: "wrong", verdict_due_for: null },
      { role: "user", content: "That is wrong. It is 210." }, { role: "assistant", content: "210 cases", run_id: "run-8", feedback: null, verdict_due_for: "run-7" }]);
  }
  if (url.pathname === "/auth/me" || url.pathname === "/documents" || url.pathname === "/documents/jobs" ||
      url.pathname === "/threads" || /^\/threads\/[^/]+\/messages$/.test(url.pathname)) {
    if (!accessTokens.has(bearer(req))) return send(res, 401, { detail: "not logged in" });
    if (url.pathname === "/auth/me") return send(res, 200, { username: "tester", quota: { questions: null, uploads: null } });
    return send(res, 200, []);
  }
  return send(res, 404, { detail: "not found" });
});

class DevTools {
  #id = 0;
  #pending = new Map();

  constructor(ws) {
    this.ws = ws;
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (!message.id || !this.#pending.has(message.id)) return;
      const { resolve, reject } = this.#pending.get(message.id);
      this.#pending.delete(message.id);
      message.error ? reject(new Error(message.error.message)) : resolve(message.result);
    });
  }

  command(method, params = {}, sessionId) {
    const id = ++this.#id;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
  }

  async tab(url) {
    const { targetId } = await this.command("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await this.command("Target.attachToTarget", { targetId, flatten: true });
    await this.command("Page.enable", {}, sessionId);
    await this.command("Runtime.enable", {}, sessionId);
    const tab = { sessionId, targetId };
    await this.command("Page.navigate", { url }, sessionId);
    return tab;
  }

  async evaluate(tab, expression) {
    const result = await this.command("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    }, tab.sessionId);
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  }

  async waitFor(tab, expression, predicate, label, timeout = 10000) {
    const end = Date.now() + timeout;
    let last;
    while (Date.now() < end) {
      try {
        last = await this.evaluate(tab, expression);
        if (predicate(last)) return last;
      } catch {}
      await delay(100);
    }
    throw new Error(`Timed out waiting for ${label}; last value: ${JSON.stringify(last)}`);
  }
}

try {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  browser = spawn(browserPath, [
    "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
    "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
    "--remote-allow-origins=*", `--user-data-dir=${profile}`, "about:blank",
  ], { stdio: "ignore" });

  const activeFile = path.join(profile, "DevToolsActivePort");
  const startupEnd = Date.now() + 15000;
  // On Windows the file can exist but still be locked while the browser writes it (EBUSY), so read it until it works.
  let port;
  let lastError;
  while (!port && Date.now() < startupEnd) {
    try {
      port = readFileSync(activeFile, "utf8").trim().split(/\r?\n/)[0] || undefined;
    } catch (err) {
      // Only retry the expected errors (no file yet, or locked); fail at once on anything else.
      if (!["ENOENT", "EBUSY", "EPERM"].includes(err.code)) throw err;
      lastError = err;
      await delay(100);
    }
  }
  assert.ok(port, `Browser did not start: ${browserPath} (last error: ${lastError ? `${lastError.code} ${lastError.message}` : "none"})`);
  let version;
  while (Date.now() < startupEnd) {
    try {
      version = await fetch(`http://127.0.0.1:${port}/json/version`).then((res) => res.json());
      break;
    } catch {
      await delay(100);
    }
  }
  assert.ok(version?.webSocketDebuggerUrl, "Browser DevTools endpoint is available");
  const ws = new WebSocket(version.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  const cdp = new DevTools(ws);

  const first = await cdp.tab(`${base}/login`);
  // The path is /login before the page's own script has run (a stylesheet blocks it), and a submit sent in that gap is lost:
  // wait until the page has finished loading.
  await cdp.waitFor(first, "location.pathname + ' ' + document.readyState", (value) => value === "/login complete", "login page, loaded");
  await cdp.evaluate(first, `(() => {
    document.querySelector("#user").value = "tester";
    document.querySelector("#pass").value = "correct horse";
    document.querySelector("#form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  })()`);
  await cdp.waitFor(first, "location.pathname", (value) => value === "/", "successful login redirect");
  await cdp.waitFor(first, "typeof access === 'string' && access", Boolean, "access token after page-load refresh");
  assert.equal(await cdp.evaluate(first, "localStorage.getItem('username')"), "tester");
  console.log("PASS login and refresh on page load");

  await cdp.command("Page.navigate", { url: `${base}/` }, first.sessionId);
  await cdp.waitFor(first, "typeof access === 'string' && access", Boolean, "access token after reload");
  assert.equal(await cdp.evaluate(first, "location.pathname"), "/");
  console.log("PASS refresh after page reload");

  const beforeRetry = refreshLog.length;
  assert.equal(await cdp.evaluate(first, `(async () => {
    access = "expired-access";
    return (await api("/auth/me")).username;
  })()`), "tester");
  assert.equal(refreshLog.length, beforeRetry + 1);
  console.log("PASS one 401 triggers refresh and a successful retry");

  const second = await cdp.tab(`${base}/`);
  await cdp.waitFor(second, "typeof access === 'string' && access", Boolean, "second tab initial refresh");
  const beforeConcurrent = refreshLog.length;
  const tokens = await Promise.all([
    cdp.evaluate(first, "(access = null, accessExpires = 0, token())"),
    cdp.evaluate(second, "(access = null, accessExpires = 0, token())"),
  ]);
  assert.ok(tokens.every((token) => typeof token === "string" && token.startsWith("a")), "both tabs receive access tokens");
  assert.deepEqual(refreshLog.slice(beforeConcurrent), [200, 200]);
  assert.equal(await cdp.evaluate(first, "location.pathname"), "/");
  assert.equal(await cdp.evaluate(second, "location.pathname"), "/");
  console.log("PASS simultaneous refresh in two tabs");

  // a person who left in the middle of a question finds it again and can answer it
  await cdp.evaluate(first, `localStorage.setItem("thread", "t-left")`);
  await cdp.command("Page.navigate", { url: `${base}/` }, first.sessionId);
  await cdp.waitFor(first, `document.querySelectorAll("#pause [data-answer]").length`, (n) => n === 2, "the question card after a reload");
  assert.equal(await cdp.evaluate(first, `document.querySelector(".message.assistant .plain").textContent`), QUESTION.message);  // plain text, not markup
  assert.deepEqual(await cdp.evaluate(first, `[...document.querySelectorAll("#pause [data-answer]")].map((b) => b.textContent)`), QUESTION.options);
  assert.equal(await cdp.evaluate(first, `document.querySelectorAll("#messages b, #messages i, #pause b, #pause i").length`), 0);
  await cdp.evaluate(first, `document.querySelector("#pause [data-answer='1']").click()`);
  await cdp.waitFor(first, `document.querySelector("#messages").textContent`, (t) => t.includes("You chose B."), "the answer after the click");
  assert.equal(await cdp.evaluate(first, `document.querySelector("#pause").children.length`), 0);
  assert.equal(chatBodies.length, 1);
  assert.deepEqual(chatBodies[0].messages, []);
  assert.deepEqual(chatBodies[0].resume, [{ interruptId: "i1", status: "resolved", payload: "B" }]);
  assert.equal(chatBodies[0].threadId, "t-left");
  console.log("PASS a question left open comes back and its answer resumes the run");

  // a question that arrives in the stream shows the card at once; the typed answer goes back as a resume
  await cdp.evaluate(first, `(() => { const t = document.querySelector("#prompt"); t.value = "when was it?"; t.dispatchEvent(new Event("input")); document.querySelector("#composer").requestSubmit(); })()`);
  await cdp.waitFor(first, `document.querySelectorAll("#pause [data-answer]").length`, (n) => n === 2, "the card for a question in the stream");
  assert.equal(await cdp.evaluate(first, `[...document.querySelectorAll(".message .plain")].pop().textContent`), "Which year?");
  await cdp.evaluate(first, `(() => { document.querySelector("#pause-text").value = "2023"; document.querySelector("#pause-form").requestSubmit(); })()`);
  await cdp.waitFor(first, `document.querySelectorAll("#pause *").length`, (n) => n === 0, "the card gone after the typed answer");
  assert.deepEqual(chatBodies.at(-1).resume, [{ interruptId: "i2", status: "resolved", payload: "2023" }]);
  console.log("PASS a question in the stream shows the card and a typed answer resumes the run");
  // feedback is asked for at one moment only: after the person corrected an answer and the agent answered again
  await cdp.command("Target.activateTarget", { targetId: first.targetId });  // a hidden tab does not paint, so the page would never draw
  await cdp.evaluate(first, `localStorage.setItem("thread", "t-flag")`);
  await cdp.command("Page.navigate", { url: `${base}/` }, first.sessionId);
  await cdp.waitFor(first, `document.querySelectorAll("[data-correct]").length`, (n) => n === 1, "the quiet link under a saved answer");
  assert.equal(await cdp.evaluate(first, `document.querySelectorAll("[data-rate], .rate").length`), 0);  // nothing is asked of the person
  await cdp.evaluate(first, `document.querySelector("[data-correct]").click()`);
  await cdp.waitFor(first, `!!document.querySelector(".flag-note input")`, Boolean, "the correction box");
  // first try: the agent cannot be reached (429), so nothing is saved and the box stays open with the text
  failNextChat = true;
  await cdp.evaluate(first, `(() => { document.querySelector(".flag-note input").value = "it is 210"; document.querySelector(".flag-note").requestSubmit(); })()`);
  await cdp.waitFor(first, `document.querySelector(".notice.error")?.textContent || ""`, (t) => t.includes("quota used up"), "the error about the failed correction");
  await cdp.waitFor(first, `document.querySelector(".flag-note input")?.value`, (v) => v === "it is 210", "the correction box open with the typed text");
  assert.equal(flags.length, 0);  // nothing saved
  assert.equal(chats.length, 0);
  // second try: resend the same text
  await cdp.evaluate(first, `document.querySelector(".flag-note").requestSubmit()`);
  await cdp.waitFor(first, `document.querySelectorAll("[data-rate]").length`, (n) => n === 3, "fine, good, wrong under the corrected answer");
  assert.equal(chats.at(-1).messages[0].content, "That is wrong. it is 210");  // the correction goes to the agent first
  assert.deepEqual(flags, [{ run_id: "run-9", kind: "answer", verdict: "wrong", note: "it is 210" }]);  // then it is saved
  assert.deepEqual(await cdp.evaluate(first, `[...document.querySelectorAll("[data-rate]")].map((b) => b.textContent)`), ["Fine", "Good", "Wrong"]);
  await cdp.evaluate(first, `document.querySelector("[data-rate='good']").click()`);
  await cdp.waitFor(first, `document.querySelectorAll("[data-rate]").length`, (n) => n === 0, "the question gone after the answer");
  assert.deepEqual(flags.at(-1), { run_id: chats.at(-1).runId, kind: "answer", verdict: "good", corrects_run_id: "run-9" });
  assert.match(await cdp.evaluate(first, `document.querySelector(".flag-said").textContent`), /good/);
  console.log("PASS a correction is saved and sent, then the corrected answer is rated once");

  // a person who left before rating comes back and is asked again
  await cdp.evaluate(first, `localStorage.setItem("thread", "t-due")`);
  await cdp.command("Page.navigate", { url: `${base}/` }, first.sessionId);
  await cdp.waitFor(first, `document.querySelectorAll("[data-rate]").length`, (n) => n === 3, "the question after a reload");
  await cdp.evaluate(first, `document.querySelector("[data-rate='fine']").click()`);
  await cdp.waitFor(first, `document.querySelectorAll("[data-rate]").length`, (n) => n === 0, "the question gone after Fine");
  assert.deepEqual(flags.at(-1), { run_id: "run-8", kind: "answer", verdict: "fine", corrects_run_id: "run-7" });
  console.log("PASS the question comes back after a reload");

  await cdp.evaluate(first, `document.querySelector("#logout").click()`);
  await cdp.waitFor(first, "location.pathname", (value) => value === "/login", "logout redirect");
  assert.equal(await cdp.evaluate(second, "location.pathname"), "/");
  console.log("PASS logout");
  await cdp.command("Browser.close");
} finally {
  if (browser && !browser.killed) browser.kill();
  await new Promise((resolve) => server.close(resolve));
  await delay(300);
  // A temp folder: failing to delete it must never replace the real result. On Windows the browser can still hold files
  // for a moment after it is killed (EPERM), so retry, then give up quietly.
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 }); } catch {}
}
