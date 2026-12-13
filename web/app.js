import { renderMarkdown } from "./markdown.js?v=2";
import { humanizeReply } from "./chat-format.js";

const THREAD_KEY = "hf_dataset_assistant_thread_id";
const THEME_KEY = "hf_workspace_theme";
const DEFAULT_TOP_K = 12;

const SUGGESTIONS = [
  "medical imaging classification United States",
  "speech recognition English",
  "tabular fraud detection",
  "instruction tuning code",
  "multilingual sentiment analysis",
  "time series electricity",
];

const $ = (id) => document.getElementById(id);

const suggestionsEl = $("suggestions");
const themeToggle = $("theme-toggle");
const statusEl = $("status");
const messagesEl = $("messages");
const chatForm = $("chat-form");
const messageInput = $("message-input");
const sendBtn = $("send-btn");
const pipelineEl = $("pipeline");

function getThreadId() {
  let id = sessionStorage.getItem(THREAD_KEY);
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem(THREAD_KEY, id);
  }
  return id;
}

function renderSuggestions() {
  if (!suggestionsEl) return;
  suggestionsEl.innerHTML = "";
  for (const q of SUGGESTIONS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => {
      messageInput.value = `Find Hugging Face datasets for: ${q}`;
      messageInput.focus();
      chatForm.requestSubmit();
    });
    suggestionsEl.appendChild(b);
  }
}

function setPipeline(step) {
  if (!pipelineEl) return;
  if (!step) {
    pipelineEl.classList.add("hidden");
    return;
  }
  pipelineEl.classList.remove("hidden");
}

async function animatePipeline() {
  setPipeline("plan");
  await new Promise((r) => setTimeout(r, 500));
  setPipeline("retrieve");
  await new Promise((r) => setTimeout(r, 600));
  setPipeline("answer");
}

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

messageInput?.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  chatForm.requestSubmit();
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = messageInput.value.trim();
  if (!message) return;

  appendMessage("user", message);
  messageInput.value = "";
  sendBtn.disabled = true;
  const pending = appendMessage("assistant", "Working on your request…", { loading: true, plain: true });

  const pipelinePromise = animatePipeline();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        thread_id: getThreadId(),
        top_k: DEFAULT_TOP_K,
      }),
    });
    const data = await res.json();
    await pipelinePromise;
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (data.thread_id) sessionStorage.setItem(THREAD_KEY, data.thread_id);

    pending.remove();
    const reply = data.reply || "(empty reply)";
    appendMessage("assistant", reply, { plain: false });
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

renderSuggestions();
initTheme();
loadHealth();