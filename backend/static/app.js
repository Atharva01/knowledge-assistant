"use strict";
// Document chat page. Talks to /chat (AG-UI events over SSE), /threads and /documents. Needs markdown.js loaded first.
const $ = (s) => document.querySelector(s);

// ---------- small helpers ----------
function store(key, val) { try { return val === undefined ? localStorage.getItem(key) : localStorage.setItem(key, val); } catch { return null; } }
function logout() {
  const leave = () => { try { for (const k of ["token", "username", "thread"]) localStorage.removeItem(k); } catch {} location.replace("/login"); };  // the open thread belongs to this user
  fetch("/auth/logout", { method: "POST" }).then(leave, leave);  // the server forgets the refresh token; leave either way
}

// The access token lives only in this variable (short-lived, gone on reload). The long-lived refresh token is an HttpOnly cookie
// the page cannot read; POST /auth/refresh trades it for a new access token and rotates the cookie.
let access = null, accessExpires = 0, refreshing = null;
function refresh() {
  const rotate = async () => {
    const res = await fetch("/auth/refresh", { method: "POST" });
    if (!res.ok) throw new Error("not logged in");
    const body = await res.json();
    access = body.access_token; accessExpires = Date.now() + body.expires_in * 1000; store("username", body.username);
  };
  // A tab-local promise is not enough: tabs share the refresh cookie but have separate JavaScript state.
  refreshing ||= (navigator.locks
    ? navigator.locks.request("rag-one-shot-refresh", rotate)
    : rotate()
  ).finally(() => { refreshing = null; });
  return refreshing;
}
async function token() {
  if (!access || Date.now() > accessExpires - 60000) await refresh();  // renew a minute early so a long answer is not cut off
  return access;
}
token().catch(logout);  // not logged in: go to the login page before doing anything else

// every request carries the access token; on a 401 refresh once and retry, then give up and go to the login page
async function authed(path, opts = {}) {
  const send = async () => fetch(path, { ...opts, headers: { ...opts.headers, authorization: `Bearer ${await token()}` } });
  let res;
  try {
    res = await send();
    if (res.status === 401) { access = null; res = await send(); }
  } catch { logout(); return new Response(null, { status: 401 }); }
  if (res.status === 401) logout();
  return res;
}
async function api(path, opts) {
  const res = await authed(path, opts);
  if (!res.ok) {
    let detail = ""; try { detail = (await res.json()).detail || ""; } catch {}
    throw new Error(`${res.status} ${typeof detail === "string" ? detail : "request failed"}`.trim());
  }
  return res.status === 204 ? null : res.json();
}
let toastTimer;
function toast(message) {
  $("#toast").textContent = message; $("#toast").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { $("#toast").hidden = true; }, 6000);
}
const later = window.requestAnimationFrame ? (f) => requestAnimationFrame(f) : (f) => setTimeout(f, 16);

// ---------- state ----------
// pause: the question the agent is waiting on, {id, message, options}, or null
// correcting: {runId} while the person writes a correction; due: {runId, earlier} while the page waits for fine/good/wrong; runId: the id the page sent for the run now streaming
// items, in display order: {type:"user"|"bot"|"question", text, runId?, feedback?} | {type:"activity", calls:[...]} | {type:"error"|"note", text}
const state = { pause: null, correcting: null, due: null, runId: "", thread: store("thread") || crypto.randomUUID(), title: "", items: [], status: "", running: null, docs: [], threads: [], open: new Set(), jobs: new Map() };
store("thread", state.thread);

// ---------- what the agent did: friendly labels for its tools ----------
const TOOLS = {
  search_documents: { cat: "search", label: (a) => `Searching ${a.source || "your documents"} for “${a.query ?? ""}”` },
  grep_document: { cat: "search", label: (a) => `Looking for “${a.pattern ?? ""}” in ${a.source ?? "a document"}` },
  read_section: { cat: "read", label: (a) => `Reading “${a.heading ?? "a section"}” in ${a.source ?? "a document"}` },
  read_neighbors: { cat: "read", label: (a) => `Reading more of ${a.source ?? "a document"}` },
  get_outline: { cat: "browse", label: (a) => `Opening the outline of ${a.source ?? "a document"}` },
  list_documents: { cat: "browse", label: () => "Listing your documents" },
};
function parseArgs(call) { try { return JSON.parse(call.args || "{}"); } catch { return {}; } }
function callLabel(call) {
  const spec = TOOLS[call.name], text = spec ? spec.label(parseArgs(call)) : call.name;
  return call.skipped ? `${text} (not run)` : text;
}
// the server's steps, shown as a status line while the agent works
const STEPS = [["Prefetch", "Searching your documents"], ["SummarizationMiddleware", "Condensing earlier conversation"], ["model", "Thinking"]];

// ---------- drawing ----------
// The label icon is an SVG, not the text character ✳: a character is drawn by whatever fallback font the system picks, so its size and baseline varied.
const MARK = '<svg class="mark" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v18M3 12h18M5.6 5.6l12.8 12.8M18.4 5.6L5.6 18.4"/></svg>';
function itemHTML(item) {
  switch (item.type) {
    case "user": return `<div class="message user">${esc(item.text)}</div>`;
    case "bot": return `<div class="message assistant"><div class="message-label">${MARK} Assistant</div><div class="markdown">${markdown(item.text)}</div>${flagsHTML(item)}</div>`;
    case "question": return `<div class="message assistant"><div class="message-label">${MARK} Assistant asks</div><div class="plain">${esc(item.text)}</div></div>`;  // plain text on purpose: the question comes from the model
    case "error": return `<div class="notice error">${esc(item.text)}</div>`;
    case "note": return `<div class="notice">${esc(item.text)}</div>`;
    case "activity": return `<div class="activity"><div class="activity-heading">${MARK} Activity</div>${item.calls.map(callHTML).join("")}</div>`;
  }
  return "";
}
// Feedback is asked for at one moment only. The person says an answer is wrong and writes what it should say; that goes to the agent
// as the next message. Then, under the corrected answer, the page asks once: fine, good or wrong?
const RATINGS = [["fine", "Fine"], ["good", "Good"], ["wrong", "Wrong"]];
function flagsHTML(item) {
  if (!item.runId || state.running) return "";
  const run = esc(item.runId);
  if (state.correcting?.runId === item.runId) {
    return `<form class="flag-note" data-run="${run}"><input maxlength="500" required placeholder="What should it say?" aria-label="Correction" value="${esc(state.correcting.text || "")}">` +
      '<button type="submit">Send correction</button><button type="button" data-correct-cancel>Cancel</button></form>';
  }
  const rate = state.due?.runId === item.runId
    ? `<div class="rate">Is this corrected answer: ${RATINGS.map(([v, label]) => `<button type="button" data-rate="${v}">${label}</button>`).join("")}</div>` : "";
  const said = item.feedback && item.feedback !== "wrong" ? `<span class="flag-said">You rated this: ${esc(item.feedback)}</span>` : "";
  return `${rate}<div class="flags">${said}<button type="button" class="flag" data-correct="${run}">This is wrong</button></div>`;
}
async function postFeedback(body) {
  try { await api("/feedback", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }); return true; }
  catch (err) { toast(`Could not save: ${err.message}`); return false; }
}
async function correct(runId, note) {
  // deliver first, save second: the wrong flag is saved only after the agent answered the correction
  await sendText(`That is wrong. ${note}`, runId, note);  // the agent answers again; the page then asks how the new answer is
}
async function rate(verdict) {
  const { runId, earlier } = state.due;
  if (!(await postFeedback({ run_id: runId, kind: "answer", verdict, corrects_run_id: earlier }))) return;
  const item = state.items.find((i) => i.type === "bot" && i.runId === runId);
  if (item) item.feedback = verdict;
  state.due = null; toast("Thanks, saved."); render();
}
$("#messages").addEventListener("click", (e) => {
  const start = e.target.closest("[data-correct]"), vote = e.target.closest("[data-rate]");
  if (start) { state.correcting = { runId: start.dataset.correct }; render(); }
  if (vote) rate(vote.dataset.rate);
  if (e.target.closest("[data-correct-cancel]")) { state.correcting = null; render(); }
});
$("#messages").addEventListener("submit", (e) => {
  const form = e.target.closest(".flag-note"); if (!form) return;
  e.preventDefault();
  const note = form.querySelector("input").value.trim();
  if (note) correct(form.dataset.run, note);
});

function callHTML(call) {
  const spec = TOOLS[call.name], cat = spec ? spec.cat : "search";
  const args = JSON.stringify(parseArgs(call), null, 2);
  const result = call.done ? esc(call.result) : call.skipped ? "The question's tool-call limit was reached, so this call did not run." : "In progress…";
  return `<div class="event cat-${cat} ${call.done ? "" : call.skipped ? "skipped" : "pending"}"><details data-call="${esc(call.id)}"${state.open.has(call.id) ? " open" : ""}>` +
    `<summary>${esc(callLabel(call))}</summary><div class="caption">${esc(call.name)} · input</div><pre>${esc(args)}</pre><div class="caption">Result</div><pre>${result}</pre></details></div>`;
}
function render() {
  const box = $("#scroll");
  const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 140; // follow the answer only if the reader is at the bottom
  $("#messages").innerHTML = state.items.map(itemHTML).join("");
  $("#run-status").innerHTML = state.status ? `<div class="working"><span class="spinner"></span> ${esc(state.status)}</div>` : "";
  renderPause();
  document.body.classList.toggle("has-messages", state.items.length > 0);
  $("#breadcrumb").textContent = state.title || "New conversation";
  if (stick) box.scrollTop = box.scrollHeight;
  updateComposer();
}
// The answer card: one button per option the agent offered, and a box for a typed answer. Shown while a question is open.
function renderPause() {
  const p = state.pause, box = $("#pause");
  if (!p || state.running) { box.innerHTML = ""; return; }
  box.innerHTML = '<div class="pause-card"><div class="pause-label">Choose an answer, or type your own</div>' +
    (p.options.length ? `<div class="pause-options">${p.options.map((o, i) => `<button type="button" data-answer="${i}">${esc(o)}</button>`).join("")}</div>` : "") +
    '<form id="pause-form"><input id="pause-text" maxlength="500" autocomplete="off" placeholder="Your answer"><button type="submit">Answer</button></form></div>';
  box.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => answer(p.options[+b.dataset.answer])));
  $("#pause-form").addEventListener("submit", (e) => { e.preventDefault(); const t = $("#pause-text").value.trim(); if (t) answer(t); });
}
let drawQueued = false;
function draw() { if (drawQueued) return; drawQueued = true; later(() => { drawQueued = false; render(); }); } // many text deltas, one redraw per frame
$("#messages").addEventListener("toggle", (e) => { // <details> toggle does not bubble: capture it so redraws keep open steps open
  const id = e.target.dataset?.call; if (!id) return;
  e.target.open ? state.open.add(id) : state.open.delete(id);
}, true);

function updateComposer() {
  const running = !!state.running, send = $("#send");
  send.textContent = running ? "■" : "↑"; send.classList.toggle("stop", running);
  send.setAttribute("aria-label", running ? "Stop" : "Send question");
  send.disabled = !running && !$("#prompt").value.trim();
}
function resize() { const t = $("#prompt"); t.style.height = "auto"; t.style.height = Math.min(200, t.scrollHeight) + "px"; }

// ---------- AG-UI event -> state ----------
function handleEvent(e, calls) {
  const last = () => state.items[state.items.length - 1];
  switch (e.type) {
    case "STEP_STARTED": { const s = STEPS.find(([prefix]) => e.stepName.startsWith(prefix)); if (s) state.status = s[1]; break; }
    case "TEXT_MESSAGE_START": state.items.push({ type: "bot", id: e.messageId, text: "", runId: state.runId }); state.status = "Writing the answer"; break;
    case "TEXT_MESSAGE_CONTENT": { const b = state.items.find((i) => i.id === e.messageId); if (b) b.text += e.delta; break; }
    case "TOOL_CALL_START": {
      if (last()?.type !== "activity") state.items.push({ type: "activity", calls: [] });
      const call = { id: e.toolCallId, name: e.toolCallName, args: "", result: "", done: false, skipped: false };
      last().calls.push(call); calls[call.id] = call; break;
    }
    case "TOOL_CALL_ARGS": if (calls[e.toolCallId]) calls[e.toolCallId].args += e.delta; break;
    case "TOOL_CALL_RESULT": if (calls[e.toolCallId]) { calls[e.toolCallId].result = e.content || ""; calls[e.toolCallId].done = true; } break;
    case "RUN_FINISHED": {
      const asked = e.outcome?.type === "interrupt" ? e.outcome.interrupts?.[0] : null;
      if (asked) {  // the agent stopped to ask the person: the question goes into the conversation, the card below it takes the answer
        const raw = asked.metadata?.langgraph?.raw || {};
        state.pause = { id: asked.id, message: String(asked.message || raw.message || ""), options: Array.isArray(raw.options) ? raw.options.map(String) : [] };
        state.items.push({ type: "question", text: state.pause.message });
      } else for (const c of Object.values(calls)) if (!c.done) c.skipped = true; // blocked by the tool-call limit: it never got a result
      break;
    }
    case "RUN_ERROR": state.items.push({ type: "error", text: "Error: " + e.message }); break;
  }
  draw();
}

function chatBody(messages, resume) {
  state.runId = crypto.randomUUID();  // the run's own answer carries it, so it can be flagged before a reload gives the server's id
  return { threadId: state.thread, runId: state.runId, state: {}, tools: [], context: [], forwardedProps: { model: $("#model").value }, messages, ...(resume ? { resume } : {}) };
}
async function stream(body, signal) {
  const calls = {};
  const res = await authed("/chat", { method: "POST", headers: { "content-type": "application/json", accept: "text/event-stream" }, body: JSON.stringify(body), signal });
  if (!res.ok) {
    let detail = ""; try { detail = (await res.json()).detail || ""; } catch {}
    throw new Error(typeof detail === "string" && detail ? detail : `/chat returned ${res.status}`);
  }
  const reader = res.body.getReader(), decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) { // one SSE event per blank-line-separated block
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
      if (data) handleEvent(JSON.parse(data), calls);
    }
  }
}

async function submit() {
  if (state.running) { state.running.abort(); return; } // the button is "stop" while a question is running
  const text = $("#prompt").value.trim();
  if (!text) return;
  $("#prompt").value = ""; resize();
  await sendText(text);
}
// `corrects`: the run the person called wrong; if this run ends well, the page asks how its answer is.
// `note` is the correction text; if the run fails, the correction box opens again with it so the person can resend.
async function sendText(text, corrects, note) {
  if (!state.items.length) state.title = text.slice(0, 60);
  await run(text, chatBody([{ id: crypto.randomUUID(), role: "user", content: text }]), corrects, note);  // a new message also closes an open question (the server does that)
}
function answer(text) { return run(text, chatBody([], [{ interruptId: state.pause.id, status: "resolved", payload: text }])); }
// `corrects` and `note` only come with a correction: see sendText
async function run(text, body, corrects, note) {
  state.pause = null; state.due = null; state.correcting = null;
  state.items.push({ type: "user", text });
  state.running = new AbortController(); state.status = "Getting started"; render();
  let ok = true;
  try { await stream(body, state.running.signal); }
  catch (err) { ok = false; state.items.push(err.name === "AbortError" ? { type: "note", text: "Stopped." } : { type: "error", text: String(err.message || err) }); }
  for (const item of state.items) if (item.type === "activity") for (const c of item.calls) if (!c.done) c.skipped = true;
  const answered = state.items.some((i) => i.type === "bot" && i.runId === state.runId);
  if (corrects && ok && answered) {
    await postFeedback({ run_id: corrects, kind: "answer", verdict: "wrong", note }); // a failed save shows a toast; the person can still rate
    const old = state.items.find((i) => i.type === "bot" && i.runId === corrects);
    if (old) old.feedback = "wrong";
    state.due = { runId: state.runId, earlier: corrects };
  } else if (corrects) state.correcting = { runId: corrects, text: note };
  state.running = null; state.status = ""; render();
  $("#prompt").focus(); loadThreads(); // a new conversation shows up after its first question
}
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
$("#prompt").addEventListener("input", () => { resize(); updateComposer(); });
$("#prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } });

// ---------- conversations ----------
const TRASH = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 10v7M14 10v7"/></svg>';
async function loadThreads() {
  try { state.threads = await api("/threads"); } catch { state.threads = []; }
  $("#history").innerHTML = state.threads.length ? state.threads.map((t) =>
    `<div class="history-row ${t.id === state.thread ? "selected" : ""}"><button data-open="${esc(t.id)}" title="${esc(t.title)}">${esc(t.title)}</button>` +
    `<button class="delete-task" data-delete="${esc(t.id)}" aria-label="Delete ${esc(t.title)}" title="Delete conversation">${TRASH}</button></div>`).join("")
    : '<div class="empty">Your conversations will appear here.</div>';
}
$("#history").addEventListener("click", (e) => {
  const open = e.target.closest("[data-open]"), del = e.target.closest("[data-delete]");
  if (open) openThread(open.dataset.open);
  if (del) confirmDeleteThread(state.threads.find((t) => t.id === del.dataset.delete));
});

function stopRunning() { if (state.running) state.running.abort(); }
async function openThread(id) {
  stopRunning();
  state.thread = id; store("thread", id); state.open.clear(); state.status = ""; state.pause = null; state.due = null; state.correcting = null;
  state.title = state.threads.find((t) => t.id === id)?.title || "";
  state.items = [];
  try {
    const msgs = await api(`/threads/${encodeURIComponent(id)}/messages`);
    state.items = msgs.map((m) => ({ type: m.role === "user" ? "user" : m.role === "question" ? "question" : "bot", text: m.content, runId: m.run_id, feedback: m.feedback }));
    const due = msgs.find((m) => m.verdict_due_for);  // a corrected answer nobody rated yet: ask again
    if (due) state.due = { runId: due.run_id, earlier: due.verdict_due_for };
    state.pause = await api(`/threads/${encodeURIComponent(id)}/pause`);  // a question left open: its card comes back
  } catch (err) { state.items = [{ type: "error", text: String(err.message || err) }]; }
  render(); loadThreads(); closeSidebarIfNarrow();
}
function newThread() {
  stopRunning();
  state.thread = crypto.randomUUID(); store("thread", state.thread);
  state.title = ""; state.items = []; state.status = ""; state.open.clear(); state.pause = null; state.due = null; state.correcting = null;
  render(); loadThreads(); closeSidebarIfNarrow(); $("#prompt").focus();
}
function confirmDeleteThread(t) {
  if (!t) return;
  dialog("YOUR CONVERSATIONS", "Delete this conversation?",
    `<p class="detail-text">Delete <strong>${esc(t.title)}</strong> and its saved messages? This cannot be undone.</p>` +
    '<div class="detail-links"><button id="cancel-delete" type="button">Keep it</button><button id="confirm-delete" class="danger" type="button">Delete</button></div>');
  $("#cancel-delete").onclick = () => $("#detail").close();
  $("#confirm-delete").onclick = async () => {
    $("#confirm-delete").disabled = true;
    try { await api(`/threads/${encodeURIComponent(t.id)}`, { method: "DELETE" }); $("#detail").close(); if (t.id === state.thread) newThread(); else loadThreads(); }
    catch (err) { toast(err.message); $("#confirm-delete").disabled = false; }
  };
}
$("#new").addEventListener("click", newThread);

// ---------- documents ----------
function renderWelcome() {
  const docs = state.docs, first = docs[0]?.source, last = docs[docs.length - 1]?.source;
  const cards = docs.length ? [
    ["▧", "What’s in my library?", "Get a short description of every document.", "List my documents and what each one is about."],
    ["◈", "Summarise a document", first, `Give me a short summary of ${first}.`],
    ["✓", "Find the key results", last, `What are the key results or numbers reported in ${last}?`],
  ] : [["＋", "Add your first document", "Upload a PDF to start asking questions.", null]];
  $("#starters").innerHTML = cards.map(([icon, title, detail, prompt], i) =>
    `<button type="button" data-starter="${i}"><span class="starter-icon">${icon}</span><strong>${esc(title)}</strong><small>${esc(detail)}</small></button>`).join("");
  $("#starters").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    const prompt = cards[+b.dataset.starter][3];
    if (!prompt) return showDocuments();
    $("#prompt").value = prompt; resize(); updateComposer(); $("#prompt").focus();
  }));
}
async function loadDocs() {
  try { state.docs = await api("/documents"); } catch (err) { toast(`Could not load documents: ${err.message}`); state.docs = []; }
  updateBadge();
  renderWelcome();
  if ($("#doc-list")) fillDocList();
}
function dialog(kicker, title, body) {
  $("#detail-kicker").textContent = kicker; $("#detail-title").textContent = title; $("#detail-body").innerHTML = body;
  if (!$("#detail").open) $("#detail").showModal();
}
function fillDocList() {
  $("#doc-list").innerHTML = state.docs.length ? state.docs.map((d, i) =>
    `<div class="doc-row"><span class="file-icon">▧</span><div>${esc(d.source)}</div>` +
    `<button class="quiet" data-doc-delete="${i}" aria-label="Delete ${esc(d.source)}" title="Delete document">${TRASH}</button></div>`).join("")
    : '<div class="empty">No documents yet.</div>';
  $("#doc-list").querySelectorAll("[data-doc-delete]").forEach((b) => b.addEventListener("click", () => confirmDeleteDoc(state.docs[+b.dataset.docDelete])));
}
function showDocuments() {
  dialog("YOUR LIBRARY", "Documents",
    '<div class="dropzone" id="drop">Drop PDFs here or<button id="pick" type="button">Choose files</button></div><div id="upload-log"></div><div class="doc-list" id="doc-list"></div>' +
    '<input id="file" type="file" accept="application/pdf,.pdf" multiple hidden>');
  fillDocList();
  renderJobs();
  $("#pick").onclick = () => $("#file").click();
  $("#file").onchange = (e) => { const fs = [...e.target.files]; e.target.value = ""; if (fs.length) upload(fs); };
  const drop = $("#drop");
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => {
    e.preventDefault(); drop.classList.remove("over");
    const fs = [...e.dataTransfer.files].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (fs.length) upload(fs);
  };
}
function confirmDeleteDoc(d) {
  dialog("YOUR LIBRARY", "Delete this document?",
    `<p class="detail-text">Remove <strong>${esc(d.source)}</strong> from the index? The original PDF stays in docs/raw.</p>` +
    '<div class="detail-links"><button id="cancel-delete" type="button">Keep it</button><button id="confirm-delete" class="danger" type="button">Delete</button></div>');
  $("#cancel-delete").onclick = showDocuments;
  $("#confirm-delete").onclick = async () => {
    $("#confirm-delete").disabled = true;
    try { await api(`/documents/${encodeURIComponent(d.doc_hash)}`, { method: "DELETE" }); await loadDocs(); showDocuments(); }
    catch (err) { toast(err.message); $("#confirm-delete").disabled = false; }
  };
}
// ---------- uploads ----------
// The server ingests in the background; we poll GET /documents/jobs (plain HTTP, no WebSocket) while anything is running.
const active = (j) => j.state === "queued" || j.state === "running";
function jobText(j) {
  if (j.state === "failed") return j.error;
  if (j.state === "done") return j.already_ingested ? "Already in your library" : "✓ Added to your library";
  if (j.stage === "reading") return `Reading page ${j.done} of ${j.total}`;
  if (j.stage === "embedding") return "Indexing…";
  return j.state === "queued" ? "Waiting for earlier uploads…" : "Preparing…";
}
function updateBadge() {  // the Documents button shows the running upload's percent, else the document count
  const now = [...state.jobs.values()].find((j) => j.state === "running");
  $("#doc-count").textContent = now ? `· ${now.percent}%` : [...state.jobs.values()].some(active) ? "· …"
    : state.docs.length ? `· ${state.docs.length}` : "";
}
function renderJobs() {
  updateBadge();
  const log = $("#upload-log");
  if (!log) return;
  log.innerHTML = [...state.jobs.values()].map((j) =>
    `<div class="job ${j.state}"><div class="job-head"><span>${esc(j.source)}</span>` +
    (active(j) ? `<b>${j.percent}%</b>` : `<button class="quiet" data-job-dismiss="${j.id}" aria-label="Dismiss" title="Dismiss">×</button>`) + "</div>" +
    (j.state === "failed" ? "" : `<div class="bar" role="progressbar" aria-valuenow="${j.percent}" aria-valuemin="0" aria-valuemax="100"><i style="width:${j.percent}%"></i></div>`) +
    `<small>${esc(jobText(j))}</small></div>`).join("");
  log.querySelectorAll("[data-job-dismiss]").forEach((b) => b.addEventListener("click", () => { state.jobs.delete(b.dataset.jobDismiss); renderJobs(); }));
}
let polling = false;
async function pollJobs() {
  if (polling) return;
  polling = true;
  try {
    while (true) {
      let list;
      try { list = await api("/documents/jobs"); } catch { break; }  // logged out or server down: stop quietly
      const seen = new Set(list.map((j) => j.id)), before = state.jobs;
      let finished = false;
      for (const j of list) {
        const old = before.get(j.id);
        if (!old && !active(j)) continue;  // an old finished job from an earlier visit: not news
        if (old && active(old) && !active(j)) {
          finished = true;
          if (j.state === "failed") toast(`${j.source}: ${j.error}`);
          else toast(j.already_ingested ? `${j.source} is already in your library` : `${j.source} is ready`);
        }
        before.set(j.id, j);
      }
      for (const [id, j] of before) if (!seen.has(id) && active(j)) {  // the server forgot it: it restarted mid-upload
        before.set(id, { ...j, state: "failed", error: "Interrupted (the server restarted). Upload it again." });
      }
      if (finished) await loadDocs();
      renderJobs();
      if (![...before.values()].some(active)) break;
      await new Promise((r) => setTimeout(r, 700));
    }
  } finally { polling = false; }
}
async function upload(files) {
  for (const f of files) {
    const fd = new FormData(); fd.append("file", f);
    try {
      const j = await api("/documents", { method: "POST", body: fd });
      state.jobs.set(j.id, j);
    } catch (err) { const id = `local-${Date.now()}-${f.name}`; state.jobs.set(id, { id, source: f.name, state: "failed", error: err.message, percent: 0 }); }
  }
  renderJobs();
  pollJobs();
}
$("#docs-button").addEventListener("click", showDocuments);
$("#close-detail").addEventListener("click", () => $("#detail").close());
$("#detail").addEventListener("click", (e) => { if (e.target === $("#detail")) $("#detail").close(); }); // a click on the backdrop

// ---------- sidebar ----------
const narrow = () => window.matchMedia("(max-width: 900px)").matches;
function closeSidebarIfNarrow() { if (narrow()) setSidebar(false); }
function setSidebar(open) {
  document.body.classList.toggle("collapsed", !open);
  $("#toggle").setAttribute("aria-expanded", String(open));
  $("#toggle").title = open ? "Hide sidebar" : "Show sidebar";
  if (!narrow()) store("sidebar", open ? "open" : "closed");
}
$("#toggle").addEventListener("click", () => setSidebar(document.body.classList.contains("collapsed")));
$("#scrim").addEventListener("click", () => setSidebar(false));
setSidebar(narrow() ? false : store("sidebar") !== "closed");

$("#who").textContent = store("username") || "";
$("#logout").addEventListener("click", logout);

// ---------- model picker ----------
async function loadModels() {  // shown only when the server offers a real choice
  const { models } = await api("/models"), pick = $("#model");
  pick.replaceChildren(...models.map((id) => new Option(id.slice(id.indexOf(":") + 1) + " · " + id.slice(0, id.indexOf(":")), id)));
  if (models.includes(store("model"))) pick.value = store("model");
  pick.hidden = models.length < 2;
  pick.onchange = () => store("model", pick.value);
}

// ---------- start ----------
loadModels().catch(() => {});  // no list: the server answers with its default model
(async () => { await loadDocs(); pollJobs(); await loadThreads(); await openThread(state.thread); })();
