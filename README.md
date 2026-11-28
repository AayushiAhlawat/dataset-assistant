# Hugging Face Dataset Discovery

Conversational assistant for finding and discussing datasets on the [Hugging Face Hub](https://huggingface.co/datasets) using metadata sync, semantic search, RAG chat (LangGraph), and a chat-only web UI (Phases 1–4).

**Deep dive (architecture, every file/function, flows):** [PROJECT_COMPLETE_STUDY_GUIDE.md](./PROJECT_COMPLETE_STUDY_GUIDE.md)

## Phase 1: Catalog ingest

Sync metadata from the full Hub into **PostgreSQL** (`sync_hub_to_postgres.py`). Ingest uses Hub list/API metadata (descriptions, tags, `card_json`, etc.) — **not** dataset file downloads.

### Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `DATABASE_URL`. Optional: `HF_TOKEN` for higher Hub rate limits.

**Start Postgres (local)**

```bash
brew services start postgresql@14   # or your installed version
createdb hf_datasets
```

Set `DATABASE_URL` in `.env` to match your local user and database (see `.env.example`).

```bash
python scripts/init_postgres_schema.py
python scripts/verify_postgres_catalog.py
```

### PostgreSQL sync modes (metadata only — no dataset file downloads)

| Mode | Command | Purpose |
|------|---------|---------|
| **initial** | `python scripts/sync_hub_to_postgres.py --mode initial` | First 500 by **downloads** (you already did this) |
| **daily** | `python scripts/sync_hub_to_postgres.py --mode daily` | **All** datasets **new or updated** since the last **successful** sync |
| **full** | `python scripts/sync_hub_to_postgres.py --mode full` | **Entire** public catalog (`--max-rows 0`) — long background job |

Daily mode walks the Hub **newest-first** and stops when it reaches datasets older than the watermark (`finished_at` of the last successful sync). First run with no prior sync uses the last **24 hours**. Override watermark: `--since 2025-11-01T00:00:00Z`. Cap for testing: `--max-rows 500`.

**Manual daily sync** (schedule on a server later):

```bash
source .venv/bin/activate
./scripts/run_daily_sync.sh
# or: python scripts/sync_hub_to_postgres.py --mode daily
```

### Phase 1 checklist

1. Postgres running, `DATABASE_URL` in `.env`
2. `init_postgres_schema.py` — tables created
3. `sync_hub_to_postgres.py --mode initial` — bootstrap catalog
4. `verify_postgres_catalog.py` — counts look right
5. (Optional) `--mode full` when you want the whole Hub in the background
6. (Optional) run `--mode daily` manually until server cron is set up

### Catalog schema (`datasets` table)

Core columns (see `catalog_db/schema.sql` for the full list):

| Column | Description |
|--------|-------------|
| `repo_id` | Hub dataset id (e.g. `owner/name`) |
| `title`, `description` | Display title and card/API description |
| `tags` | JSON array of lowercase tags |
| `url`, `license`, `downloads`, `likes`, `gated` | Hub links and stats |
| `card_json`, `siblings_json`, `raw_hub_json` | Extra Hub card metadata (stored at sync; not all sent to the LLM today) |
| `hub_synced_at` | Last upsert time |

## Phase 2: Semantic search (Chroma + MiniLM)

Embeds catalog rows with local **[sentence-transformers](https://www.sbert.net/)** (`all-MiniLM-L6-v2`) and stores vectors in **[ChromaDB](https://www.trychroma.com/)** under `data/chroma/` (regenerable; gitignored).

Indexes **PostgreSQL** rows (public datasets with a non-empty description by default). Rebuild after Hub syncs.

```bash
source .venv/bin/activate
python scripts/build_vector_index.py --limit 500      # smoke test
python scripts/build_vector_index.py                  # ~438k rows, hours on CPU
python scripts/build_vector_index.py --min-downloads 1000
```

Search:

```bash
python scripts/semantic_search.py "youth unemployment in Africa"
python scripts/semantic_search.py "housing price time series" -k 8
python scripts/semantic_search.py "medical imaging" --json
```

## Phase 3: LangGraph agent (OpenAI + retrieval)

**Nodes:** `plan` → optional `retrieve` → `answer` (hydration runs inside `answer` via Postgres, not a separate node).

**Planner actions:** `clarify` | `search` | `compare_previous` | **`focus`**

| Action | What happens |
|--------|----------------|
| **clarify** | Assistant asks a question; graph ends (no Chroma). |
| **search** | New `semantic_search` → hydrate → recommend datasets. |
| **compare_previous** | Reuse **`last_hits`** from the prior search turn; compare without a new Chroma query. |
| **focus** | Q&A on **named** `owner/name` id(s); **no Chroma**. Hits come from `last_hits` and/or **Postgres** (`catalog_agent/focus.py`). Sets **`active_focus`** for short follow-ups. |

**Focus triggers (before the planner LLM):** explicit `owner/name` or Hub URL in the message; `active_focus` + short follow-up; dataset name matched against `last_hits`; or planner returns `action=focus` with `focus_repo_ids`.

| File | Role |
|------|------|
| `catalog_agent/graph.py` | LangGraph: `plan` → `retrieve` → `answer`; `MemorySaver` + `thread_id` |
| `catalog_agent/focus.py` | Extract repo ids, resolve hits from Postgres, follow-up heuristics |
| `catalog_search/hydrate.py` | Load Postgres rows for hits; `format_hits_for_llm` (description cap 2800 chars) |
| `catalog_search/health.py` | Verify Chroma index exists before chat starts |
| `scripts/chat_agent.py` | CLI REPL or single `-m` message |

**Requires:** `OPENAI_API_KEY` in `.env`, built Chroma index (for **search** paths), Postgres (`DATABASE_URL` for hydration and focus).

Copy `.env.example` to `.env`. Optional: `OPENAI_MODEL` (default `gpt-4o-mini`).

```bash
python scripts/chat_agent.py
python scripts/chat_agent.py -m "datasets about youth unemployment in Africa"
python scripts/chat_agent.py -m "What's the license on luviner/industrial-faults?" -v
python scripts/chat_agent.py -m "housing time series" -k 10 -v
```

## Phase 4: Web UI (FastAPI + chat-only frontend)

**Browser:** single **Research assistant** chat (no catalog grid, compare, or shortlist in the current UI). Discovery and follow-ups go through **`POST /api/chat`** (same LangGraph agent as the CLI).

**API:** semantic search is still available for scripts and integrations via **`POST /api/search`**.

```bash
pip install -r requirements.txt
python scripts/run_web.py
# Open http://127.0.0.1:8000
# Dev reload: python scripts/run_web.py --reload
```

### What you can do in the browser

| Feature | Description |
|---------|-------------|
| **Chat** | Multi-turn assistant; `thread_id` in **sessionStorage** (`hf_dataset_assistant_thread_id`) |
| **Starter chips** | Example discovery prompts (submit a “find datasets …” message) |
| **Enter to send** | **Enter** submits; **Shift+Enter** newline |
| **Light / dark** | Theme toggle; preference in **localStorage** (`hf_workspace_theme`) |
| **Status pill** | `/api/health` — Chroma + OpenAI readiness |

### API

| Endpoint | Purpose |
|----------|---------|
| `GET /api/health` | Chroma + OpenAI readiness |
| `POST /api/search` | Semantic search only (no OpenAI); body `{ "query", "k" }` (k ≤ 50) |
| `POST /api/chat` | LangGraph agent; body `{ "message", "thread_id?", "top_k?" }` |

### Layout (code)

| Path | Role |
|------|------|
| `catalog_api/app.py` | FastAPI routes + static mounts |
| `catalog_api/runner.py` | Shared `run_chat_turn`, `run_semantic_search` (CLI + API) |
| `web/index.html`, `styles.css`, `app.js` | Chat-only UI |
| `web/markdown.js`, `web/chat-format.js` | Reply markdown + cleanup |
| `web/datasets.js` | Helpers (legacy; not wired in chat-only `index.html`) |
| `scripts/run_web.py` | Uvicorn entry |

**Prerequisites:** Postgres + Chroma index for search paths; `OPENAI_API_KEY` for chat. Focus-only questions still need Postgres for metadata; discovery search needs Chroma.

### Example: browser chat flow

After `python scripts/run_web.py` and opening http://127.0.0.1:8000:

1. Click a starter chip or type: `Find medical imaging classification datasets in English`.
2. Follow up: `Which of these is best for fine-tuning a small CNN?` (uses `compare_previous` + `last_hits`).
3. Ask about one dataset: `What's the license on owner/name?` or name a repo from the prior list (uses **focus**).

### Example: API (curl)

Health:

```bash
curl -s http://127.0.0.1:8000/api/health | python -m json.tool
```

Semantic search (no OpenAI):

```bash
curl -s -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "tabular fraud detection", "k": 8}' | python -m json.tool
```

Chat (requires `OPENAI_API_KEY`):

```bash
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Find healthcare datasets for text classification in English",
    "top_k": 8
  }' | python -m json.tool
```

Use the returned `thread_id` on the next call for follow-ups:

```bash
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Which one has the most permissive license?",
    "thread_id": "PASTE_THREAD_ID_HERE",
    "top_k": 8
  }' | python -m json.tool
```

Focus (no new Chroma search):

```bash
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is the license on luviner/industrial-faults?"
  }' | python -m json.tool
```

### Example: CLI (same backend logic)

```bash
python scripts/semantic_search.py "speech recognition English" -k 12
python scripts/chat_agent.py -m "youth unemployment datasets in Africa" -k 8
```

### Roadmap

1. **Phase 1** — HF metadata ETL — **implemented**
2. **Phase 2** — Embeddings + semantic search — **implemented**
3. **Phase 3** — LangGraph agent (search, compare, focus) — **implemented**
4. **Phase 4** — FastAPI + chat-only web UI — **implemented**