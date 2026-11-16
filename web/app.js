import { renderMarkdown } from "./markdown.js";
import { humanizeReply } from "./chat-format.js";
import {
  datasetKey,
  formatDownloads,
  matchReason,
  parseTags,
  passesFilters,
} from "./datasets.js";

const THREAD_KEY = "hf_dataset_assistant_thread_id";
const SHORTLIST_KEY = "hf_workspace_shortlist";
const THEME_KEY = "hf_workspace_theme";

const SUGGESTIONS = [
  "medical imaging classification United States",
  "speech recognition English",
  "tabular fraud detection",
  "instruction tuning code",
  "multilingual sentiment analysis",
  "time series electricity",
];

const state = {
  results: [],
  query: "",
  source: null,
  selected: new Set(),
  focusDataset: null,
};

const $ = (id) => document.getElementById(id);

const searchForm = $("search-form");
const searchQuery = $("search-query");
const searchBtn = $("search-btn");
const suggestionsEl = $("suggestions");
const filterDownloads = $("filter-downloads");
const filterLicense = $("filter-license");
const topKInput = $("top-k");
const clearFiltersBtn = $("clear-filters");
const resultsPane = document.querySelector(".results-pane");
const resultsGrid = $("results-grid");
const resultsEmpty = $("results-empty");
const resultsTitle = $("results-title");
const resultsSub = $("results-sub");
const themeToggle = $("theme-toggle");
const statusEl = $("status");
const messagesEl = $("messages");
const chatForm = $("chat-form");
const messageInput = $("message-input");
const sendBtn = $("send-btn");
const focusBar = $("focus-bar");
const focusName = $("focus-name");
const focusPrompts = $("focus-prompts");
const focusClear = $("focus-clear");
const assistantSection = document.querySelector(".assistant-section");
const pipelineEl = $("pipeline");
const compareBar = $("compare-bar");
const compareLabel = $("compare-label");
const compareOpen = $("compare-open");
const compareClear = $("compare-clear");
const compareDialog = $("compare-dialog");
const compareTable = $("compare-table");
const compareClose = $("compare-close");
const shortlistBtn = $("shortlist-btn");
const shortlistCount = $("shortlist-count");
const shortlistDialog = $("shortlist-dialog");
const shortlistList = $("shortlist-list");
const shortlistClose = $("shortlist-close");
const shortlistClear = $("shortlist-clear");

function getThreadId() {
  let id = sessionStorage.getItem(THREAD_KEY);
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem(THREAD_KEY, id);
  }
  return id;
}

function getFilters() {
  const raw = filterDownloads.value.trim();
  const minDownloads = raw === "" ? 0 : Math.max(0, Number(raw) || 0);
  return {
    minDownloads,
    licenseNeedle: (filterLicense.value || "").trim(),
  };
}

function getDisplayTopK() {
  const k = Number(topKInput.value);
  if (!Number.isFinite(k) || k < 1) return 12;
  return Math.min(50, Math.max(1, Math.floor(k)));
}

function loadShortlist() {
  try {
    return JSON.parse(localStorage.getItem(SHORTLIST_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveShortlist(items) {
  localStorage.setItem(SHORTLIST_KEY, JSON.stringify(items));
  shortlistCount.textContent = String(items.length);
}

function isShortlisted(repoId) {
  return loadShortlist().some((x) => x.repo_id === repoId);
}

function toggleShortlist(hit) {
  let items = loadShortlist();
  const id = hit.repo_id;
  if (items.some((x) => x.repo_id === id)) {
    items = items.filter((x) => x.repo_id !== id);
  } else {
    items = [...items, hit];
  }
  saveShortlist(items);
  renderGrid();
}

function renderSuggestions() {
  suggestionsEl.innerHTML = "";
  for (const q of SUGGESTIONS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => {
      searchQuery.value = q;
      searchForm.requestSubmit();
    });
    suggestionsEl.appendChild(b);
  }
}

function setPipeline(step) {
  if (!step) {
    pipelineEl.classList.add("hidden");
    pipelineEl.querySelectorAll(".pipe-step").forEach((el) => el.classList.remove("active", "done"));
    return;
  }
  pipelineEl.classList.remove("hidden");
  const order = ["plan", "retrieve", "answer"];
  const idx = order.indexOf(step);
  pipelineEl.querySelectorAll(".pipe-step").forEach((el) => {
    const s = el.dataset.step;
    const si = order.indexOf(s);
    el.classList.toggle("done", si < idx);
    el.classList.toggle("active", si === idx);
  });
}

async function animatePipeline(mode) {
  if (mode === "search") {
    setPipeline("retrieve");
    await new Promise((r) => setTimeout(r, 400));
    setPipeline(null);
    return;
  }
  setPipeline("plan");
  await new Promise((r) => setTimeout(r, 500));
  setPipeline("retrieve");
  await new Promise((r) => setTimeout(r, 600));
  setPipeline("answer");
}

function filteredResults() {
  const f = getFilters();
  const matched = state.results.filter((h) => passesFilters(h, f));
  return matched.slice(0, getDisplayTopK());
}

function buildResultsSubtitle(hits) {
  const f = getFilters();
  const total = state.results.length;
  const matchedCount = state.results.filter((h) => passesFilters(h, f)).length;
  const hiddenByFilter = matchedCount - hits.length;
  const filteredOut = total - matchedCount;
  const parts = [`Showing ${hits.length}`];
  if (total > 0) parts.push(`of ${total} retrieved`);
  const filters = [];
  if (f.minDownloads > 0) filters.push(`min downloads ≥ ${f.minDownloads.toLocaleString()}`);
  if (f.licenseNeedle) filters.push(`license “${f.licenseNeedle}”`);
  const k = getDisplayTopK();
  if (matchedCount > k) filters.push(`display limit ${k}`);
  if (filters.length) parts.push(`[${filters.join(" · ")}]`);
  if (filteredOut > 0) parts.push(`(${filteredOut} below filter)`);
  if (hiddenByFilter > 0) parts.push(`(${hiddenByFilter} over display limit)`);
  if (state.source === "search" && state.query) parts.push(`· ${state.query}`);
  return parts.join(" ");
}

function updateCompareBar() {
  const n = state.selected.size;
  compareBar.classList.toggle("hidden", n === 0);
  compareLabel.textContent =
    n === 1 ? "1 dataset selected" : `${n} datasets selected for comparison`;
  compareOpen.disabled = n < 2;
}

function renderGrid() {
  const hits = filteredResults();
  resultsGrid.innerHTML = "";

  const f = getFilters();
  const matchedCount = state.results.filter((h) => passesFilters(h, f)).length;
  resultsEmpty.classList.toggle("hidden", hits.length > 0);
  resultsGrid.classList.toggle("hidden", hits.length === 0);

  if (state.source === "search" && state.query) {
    resultsTitle.textContent = "Search results";
  } else if (state.source === "chat") {
    resultsTitle.textContent = "Retrieved for your request";
  } else {
    resultsTitle.textContent = "Results";
  }

  if (state.results.length === 0) {
    resultsSub.textContent = "Run a search or use the assistant to populate this grid.";
  } else if (hits.length === 0) {
    resultsSub.textContent =
      matchedCount === 0 && (f.minDownloads > 0 || f.licenseNeedle)
        ? `No datasets match filters (min downloads ≥ ${f.minDownloads.toLocaleString()}${f.licenseNeedle ? `, license “${f.licenseNeedle}”` : ""}). Lower filters or clear them.`
        : buildResultsSubtitle(hits);
  } else {
    resultsSub.textContent = buildResultsSubtitle(hits);
  }

  for (const h of hits) {
    const key = datasetKey(h);
    const card = document.createElement("article");
    card.className = "ds-card";
    if (h.rank === 1) card.classList.add("ds-card--top");
    if (state.focusDataset?.repo_id === h.repo_id) {
      card.classList.add("is-focus");
    }
    card.setAttribute("role", "listitem");

    const check = document.createElement("input");
    check.type = "checkbox";
    check.className = "ds-select";
    check.checked = state.selected.has(key);
    check.setAttribute("aria-label", `Select ${h.repo_id} for comparison`);
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(key);
      else state.selected.delete(key);
      updateCompareBar();
    });

    const head = document.createElement("div");
    head.className = "ds-head";
    const rank = document.createElement("span");
    rank.className = "ds-rank";
    rank.textContent = h.rank != null ? `#${h.rank}` : "";
    const title = document.createElement("a");
    title.className = "ds-title";
    title.href = h.url || `https://huggingface.co/datasets/${h.repo_id}`;
    title.target = "_blank";
    title.rel = "noopener noreferrer";
    title.textContent = h.repo_id || "dataset";
    head.appendChild(check);
    head.appendChild(rank);
    head.appendChild(title);
    card.appendChild(head);

    if (h.similarity != null) {
      const meter = document.createElement("div");
      meter.className = "ds-meter";
      const pct = Math.round(Number(h.similarity) * 100);
      meter.innerHTML = `<span class="meter-label">Match</span><div class="meter-track"><div class="meter-fill" style="width:${pct}%"></div></div><span class="meter-pct">${pct}%</span>`;
      card.appendChild(meter);
    }

    const meta = document.createElement("div");
    meta.className = "ds-meta";
    meta.innerHTML = `
      <span title="Downloads">↓ ${formatDownloads(h.downloads)}</span>
      <span title="License">${h.license ? escapeHtml(h.license) : "License unknown"}</span>
    `;
    card.appendChild(meta);

    const tags = parseTags(h.tags);
    if (tags.length) {
      const tagRow = document.createElement("div");
      tagRow.className = "ds-tags";
      for (const t of tags.slice(0, 5)) {
        const span = document.createElement("span");
        span.className = "tag";
        span.textContent = t;
        tagRow.appendChild(span);
      }
      card.appendChild(tagRow);
    }

    const why = document.createElement("p");
    why.className = "ds-why";
    why.textContent = matchReason(h, state.query);
    card.appendChild(why);

    const actions = document.createElement("div");
    actions.className = "ds-actions";
    const star = document.createElement("button");
    star.type = "button";
    star.className = `btn ghost sm${isShortlisted(h.repo_id) ? " on" : ""}`;
    star.textContent = isShortlisted(h.repo_id) ? "Saved" : "Save";
    star.addEventListener("click", () => toggleShortlist(h));
    const ask = document.createElement("button");
    ask.type = "button";
    ask.className = "btn ghost sm";
    ask.textContent = "Ask AI";
    ask.setAttribute("aria-pressed", state.focusDataset?.repo_id === h.repo_id ? "true" : "false");
    if (state.focusDataset?.repo_id === h.repo_id) {
      ask.classList.add("on");
    }
    ask.addEventListener("click", () => setFocusDataset(h));
    actions.appendChild(star);
    actions.appendChild(ask);
    card.appendChild(actions);

    resultsGrid.appendChild(card);
  }
  updateCompareBar();
}

function escapeHtml(s) {
  const d = document.createElement("span");
  d.textContent = s;
  return d.innerHTML;
}

function setResults(hits, { query, source }) {
  state.results = hits || [];
  state.query = query || "";
  state.source = source;
  state.selected.clear();
  if (state.focusDataset && !hits.some((x) => x.repo_id === state.focusDataset.repo_id)) {
    state.focusDataset = null;
    updateFocusBar();
  }
  renderGrid();
}

function userHasPriorChat() {
  return messagesEl.querySelectorAll(".msg.user").length > 0;
}

function focusPromptOptions() {
  if (userHasPriorChat()) {
    return [
      "How does this relate to what I asked earlier?",
      "Would this work for that task? What are the trade-offs?",
      "Compare this to the other results in my list.",
    ];
  }
  return [
    "What is this dataset about?",
    "What license and access rules apply?",
    "When would researchers typically use this?",
  ];
}

function defaultFocusQuestion() {
  return focusPromptOptions()[0];
}

function composeMessageForApi(visibleText, focus) {
  const question = (visibleText || "").trim() || (focus ? defaultFocusQuestion() : "");
  if (!question) return "";
  if (!focus) return question;

  const parts = [
    "The user selected one dataset from the current result list. Answer using catalog metadata only.",
    `Dataset: ${focus.repo_id}`,
  ];
  if (focus.url) parts.push(`URL: ${focus.url}`);
  if (focus.license) parts.push(`License: ${focus.license}`);
  if (focus.downloads != null) parts.push(`Downloads: ${focus.downloads}`);
  if (focus.description_snippet) {
    parts.push(`Description: ${focus.description_snippet.slice(0, 500)}`);
  }
  parts.push(`Question: ${question}`);
  return parts.join("\n");
}

function visibleUserText(typed) {
  const t = (typed || "").trim();
  if (t) return t;
  if (state.focusDataset) return defaultFocusQuestion();
  return "";
}

function updateFocusBar() {
  const focus = state.focusDataset;
  if (!focus) {
    focusBar.classList.add("hidden");
    focusPrompts.innerHTML = "";
    messageInput.placeholder =
      "e.g. Which of these is best for fine-tuning a classifier? Or describe the project you are building…";
    return;
  }

  focusBar.classList.remove("hidden");
  focusName.textContent = focus.repo_id || "dataset";
  messageInput.placeholder =
    "Type your question, or pick a suggestion — the assistant already knows this dataset.";

  focusPrompts.innerHTML = "";
  for (const q of focusPromptOptions()) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => {
      messageInput.value = q;
      messageInput.focus();
    });
    focusPrompts.appendChild(b);
  }
}

function setFocusDataset(hit) {
  state.focusDataset = hit;
  updateFocusBar();
  renderGrid();
  messageInput.value = "";
  assistantSection?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  messageInput.focus();
}

focusClear?.addEventListener("click", () => {
  state.focusDataset = null;
  updateFocusBar();
  renderGrid();
});

function formatAssistantHtml(raw) {
  const cleaned = humanizeReply(raw);
  let html = renderMarkdown(cleaned);
  html = html.replace(/<code>[\s\S]*?<\/code>/gi, (chunk) => {
    const inner = chunk.replace(/<\/?code>/gi, "");
    if (/[{[\]}]/.test(inner) && /"\w+"\s*:/.test(inner)) return "";
    if (inner.length > 120 && /^\s*[\[{]/.test(inner.trim())) return "";
    return chunk;
  });
  return html;
}

function appendMessage(role, text, options = {}) {
  const div = document.createElement("div");
  div.className = `msg ${role}${options.loading ? " loading" : ""}`;

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.className = "msg-body";
  if (role === "assistant" && !options.loading && !options.plain) {
    body.classList.add("md");
    body.innerHTML = formatAssistantHtml(text);
  } else {
    body.textContent = text;
  }

  div.appendChild(meta);
  div.appendChild(body);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function getTheme() {
  const t = document.documentElement.getAttribute("data-theme");
  return t === "dark" ? "dark" : "light";
}

function updateThemeToggleLabel() {
  if (!themeToggle) return;
  const dark = getTheme() === "dark";
  themeToggle.textContent = dark ? "☀ Light" : "☾ Dark";
  themeToggle.setAttribute("aria-pressed", dark ? "true" : "false");
  themeToggle.title = dark ? "Switch to light mode" : "Switch to dark mode";
}

function setTheme(theme) {
  const t = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem(THEME_KEY, t);
  updateThemeToggleLabel();
}

function initTheme() {
  let t = localStorage.getItem(THEME_KEY);
  if (t !== "light" && t !== "dark") {
    t = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  setTheme(t);
}

themeToggle?.addEventListener("click", () => {
  setTheme(getTheme() === "dark" ? "light" : "dark");
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.chat_available) {
      statusEl.innerHTML =
        '<span class="status-dot ok" aria-hidden="true"></span> Catalog + AI ready';
      statusEl.className = "pill ok";
    } else if (data.chroma_ok) {
      statusEl.innerHTML =
        '<span class="status-dot warn" aria-hidden="true"></span> Catalog ready · AI off';
      statusEl.className = "pill warn";
    } else {
      statusEl.innerHTML =
        '<span class="status-dot warn" aria-hidden="true"></span> Index missing';
      statusEl.className = "pill warn";
    }
    statusEl.title = data.chroma_message || "";
  } catch {
    statusEl.innerHTML = '<span class="status-dot warn" aria-hidden="true"></span> Offline';
    statusEl.className = "pill warn";
    statusEl.title = "Run python scripts/run_web.py";
  }
}

searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = searchQuery.value.trim();
  if (!q) return;
  searchBtn.disabled = true;
  resultsPane?.classList.add("is-loading");
  await animatePipeline("search");
  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, k: Number(topKInput.value) || 12 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    setResults(data.results || [], { query: q, source: "search" });
  } catch (err) {
    resultsSub.textContent = `Error: ${err.message}`;
  } finally {
    searchBtn.disabled = false;
    resultsPane?.classList.remove("is-loading");
    setPipeline(null);
  }
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const typed = messageInput.value.trim();
  const display = visibleUserText(typed);
  if (!display) return;

  const apiMessage = composeMessageForApi(typed, state.focusDataset);
  let userBubble = display;
  if (state.focusDataset) {
    userBubble = `${display}\n\n(About: ${state.focusDataset.repo_id})`;
  }

  appendMessage("user", userBubble);
  messageInput.value = "";
  sendBtn.disabled = true;
  const pending = appendMessage("assistant", "Working on your request…", { loading: true, plain: true });

  const pipelinePromise = animatePipeline("chat");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: apiMessage,
        thread_id: getThreadId(),
        top_k: Number(topKInput.value) || 12,
      }),
    });
    const data = await res.json();
    await pipelinePromise;
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (data.thread_id) sessionStorage.setItem(THREAD_KEY, data.thread_id);

    pending.remove();
    const reply = data.reply || "(empty reply)";
    appendMessage("assistant", reply, { plain: false });
  setResults(data.hits || [], { query: display, source: "chat" });
  } catch (err) {
    await pipelinePromise;
    pending.remove();
    appendMessage("assistant", `Error: ${err.message}`, { plain: true });
  } finally {
    sendBtn.disabled = false;
    setPipeline(null);
    messageInput.focus();
  }
});

function openCompare() {
  const keys = [...state.selected];
  const hits = filteredResults().filter((h) => keys.includes(datasetKey(h)));
  if (hits.length < 2) return;

  let html = '<table class="cmp"><thead><tr>';
  html += "<th>Field</th>";
  for (const h of hits) {
    html += `<th><a href="${escapeAttr(h.url)}" target="_blank" rel="noopener">${escapeHtml(h.repo_id)}</a></th>`;
  }
  html += "</tr></thead><tbody>";

  const rows = [
    ["Match %", (h) => (h.similarity != null ? `${(h.similarity * 100).toFixed(1)}%` : "—")],
    ["Downloads", (h) => formatDownloads(h.downloads)],
    ["License", (h) => h.license || "—"],
    ["Tags", (h) => parseTags(h.tags).join(", ") || "—"],
    ["Why it matched", (h) => matchReason(h, state.query)],
    ["Description", (h) => (h.description_snippet || "—").slice(0, 220)],
  ];

  for (const [label, fn] of rows) {
    html += `<tr><th>${escapeHtml(label)}</th>`;
    for (const h of hits) {
      html += `<td>${escapeHtml(String(fn(h)))}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table>";
  compareTable.innerHTML = html;
  compareDialog.showModal();
}

function escapeAttr(s) {
  return String(s || "#").replace(/"/g, "&quot;");
}

compareOpen.addEventListener("click", openCompare);
compareClose.addEventListener("click", () => compareDialog.close());
compareClear.addEventListener("click", () => {
  state.selected.clear();
  updateCompareBar();
  renderGrid();
});
compareDialog.addEventListener("click", (e) => {
  if (e.target === compareDialog) compareDialog.close();
});

shortlistBtn.addEventListener("click", () => {
  const items = loadShortlist();
  shortlistList.innerHTML = "";
  if (!items.length) {
    shortlistList.innerHTML = '<p class="muted">No saved datasets yet. Use Save on a result card.</p>';
  } else {
    for (const h of items) {
      const row = document.createElement("div");
      row.className = "sl-row";
      row.innerHTML = `<a href="${escapeAttr(h.url)}" target="_blank" rel="noopener">${escapeHtml(h.repo_id)}</a>
        <span class="muted">${formatDownloads(h.downloads)} · ${escapeHtml(h.license || "—")}</span>
        <button type="button" class="btn ghost sm">Remove</button>`;
      row.querySelector("button").addEventListener("click", () => {
        saveShortlist(items.filter((x) => x.repo_id !== h.repo_id));
        shortlistBtn.click();
      });
      shortlistList.appendChild(row);
    }
  }
  shortlistDialog.showModal();
});
shortlistClose.addEventListener("click", () => shortlistDialog.close());
shortlistClear.addEventListener("click", () => {
  saveShortlist([]);
  shortlistList.innerHTML = '<p class="muted">Shortlist cleared.</p>';
});
shortlistDialog.addEventListener("click", (e) => {
  if (e.target === shortlistDialog) shortlistDialog.close();
});

clearFiltersBtn.addEventListener("click", () => {
  filterDownloads.value = "";
  filterLicense.value = "";
  renderGrid();
});
for (const el of [filterDownloads, filterLicense, topKInput]) {
  el.addEventListener("input", renderGrid);
  el.addEventListener("change", renderGrid);
}

saveShortlist(loadShortlist());
renderSuggestions();
updateFocusBar();
initTheme();
loadHealth();
renderGrid();