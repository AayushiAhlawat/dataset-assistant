# Hugging Face Dataset Discovery

Conversational assistant for finding and discussing datasets on the [Hugging Face Hub](https://huggingface.co/datasets). Discovery uses a local catalog and semantic search. Questions about one named dataset also use that catalog, plus a cached README or Dataset Viewer lookup when the question needs columns, labels, or counts. Phases 1–4: PostgreSQL sync, Chroma search, a LangGraph agent, and a chat-only web UI.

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

Focused questions also cache Hugging Face README and Dataset Viewer responses in **`dataset_evidence`** (dataset id, evidence type, subset, split, source URL, revision, fetch time, payload, status). Re-run `python scripts/init_postgres_schema.py` after pulling this change. The table is created with `CREATE TABLE IF NOT EXISTS`, so existing `datasets` rows stay in place.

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

## Phase 3: LangGraph agent (OpenAI + retrieval + evidence)

**Nodes:** `plan` → `retrieve` or `enrich` → `answer`. Hydration still runs inside `answer`. Enrichment runs only for a named dataset.

**Planner actions:** `clarify` | `search` | `compare_previous` | **`focus`**

| Action | Path | What happens |
|--------|------|----------------|
| **clarify** | `plan` → end | Assistant asks one question. No Chroma and no Hugging Face fetch. |
| **search** | `plan` → `retrieve` → `answer` | New semantic search, then a recommendation from those hits. |
| **compare_previous** | `plan` → `answer` | Rank the previous search results. No new Chroma query and no enrich. |
| **focus** | `plan` → `enrich` → `answer` | Q&A on named `owner/name` id(s). No Chroma. `enrich` loads catalog facts and, when the question needs them, README or Dataset Viewer evidence. |

**Focus triggers (before the planner LLM):** explicit `owner/name` or Hub URL; `active_focus` plus a short follow-up; a name matched against `last_hits`; or the planner returns `action=focus`.

Each turn clears `evidence`. Enrichment uses only the `repo_id`s on the current `hits`, so switching from dataset A to dataset B does not carry A's evidence into the answer.

### What `enrich` loads

Python rules pick the evidence type. Live Hugging Face calls run only when the PostgreSQL cache is missing or older than `EVIDENCE_MAX_AGE_SECONDS` (default 24 hours).

| Question | Source |
|----------|--------|
| License or gated access | Catalog column. A stored `false` stays false. A missing flag stays unknown. |
| Purpose, collection, or documented limitations | Catalog description when it already covers the question; otherwise the dataset README. |
| Columns, types, or class names | Dataset Viewer `/splits` and `/info`. Only declared `ClassLabel` names count. A string column named `label` does not establish its values. |
| Counts or class balance | Dataset Viewer `/statistics` for one subset and split. Partial statistics are not totals. If several subsets or splits would change the answer, the assistant asks which one. |

README text is source material for the model, not instructions. The chat link labeled **source** opens a Hugging Face dataset or viewer page. The `datasets-server` URL is stored as the API the fact was read from, and the page rewrites that API link so a click does not open raw JSON.

| File | Role |
|------|------|
| `catalog_agent/graph.py` | LangGraph: `plan` → `retrieve` or `enrich` → `answer`; `MemorySaver` + `thread_id` |
| `catalog_agent/focus.py` | Extract repo ids, resolve hits from Postgres, follow-up heuristics |
| `catalog_search/enrich.py` | Question rules, Hugging Face fetches, cache freshness |
| `catalog_db/evidence.py` | Read and write `dataset_evidence` |
| `catalog_search/hydrate.py` | Catalog rows for the LLM, evidence formatting, human source page |
| `catalog_search/health.py` | Verify Chroma index exists before chat starts |
| `web/markdown.js` | Render replies; rewrite Dataset Viewer API links to the viewer page |
| `scripts/chat_agent.py` | CLI REPL or single `-m` message |
| `tests/test_enrich.py` | Mocked Hugging Face coverage for enrich routing and evidence |

**Requires:** `OPENAI_API_KEY` in `.env`, a built Chroma index for **search**, and Postgres (`DATABASE_URL`) for hydration, focus, and the evidence cache. Optional: `HF_TOKEN` for gated README or Viewer requests, plus `EVIDENCE_MAX_AGE_SECONDS`, `EVIDENCE_HTTP_TIMEOUT` (default 10), and `EVIDENCE_MAX_BYTES` (default 500000).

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

**Prerequisites:** Postgres + Chroma index for search paths; `OPENAI_API_KEY` for chat. Focus questions need Postgres. Discovery search needs Chroma. README and Viewer lookups need outbound HTTPS.

### Example: browser chat flow

After `python scripts/run_web.py` and opening http://127.0.0.1:8000, stay in one tab so the thread continues:

1. `Find datasets about movie reviews` — discovery. Chroma retrieval, no Hugging Face call.
2. `Which of these is best for sentiment classification?` — `compare_previous` on `last_hits`. No enrich.
3. `What is the license for stanfordnlp/imdb?` — focus. License comes from PostgreSQL. **Source** opens the dataset page.
4. `Does nyu-mll/glue have a neutral label?` — focus plus schema evidence. **Source** opens `https://huggingface.co/datasets/nyu-mll/glue/viewer`.
5. Ask that glue question again — fresh `dataset_evidence` is reused, so there is no new Viewer request.
6. `How many examples are in each class for nyu-mll/glue?` — several subsets each have train, validation, and test, so the assistant asks which one.
7. `mnli train` — statistics for that subset and split. A partial response is not described as a total.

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

Focus (no new Chroma search; license is read from PostgreSQL):

```bash
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is the license for stanfordnlp/imdb?"
  }' | python -m json.tool
```

Schema evidence (Dataset Viewer, then cache on a repeat):

```bash
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Does nyu-mll/glue have a neutral label?"
  }' | python -m json.tool
```

Mocked tests, with no live OpenAI, Postgres, or Hugging Face calls:

```bash
python -m unittest tests.test_enrich -v
```

### Example: CLI (same backend logic)

```bash
python scripts/semantic_search.py "speech recognition English" -k 12
python scripts/chat_agent.py -m "youth unemployment datasets in Africa" -k 8
```

### Roadmap

1. **Phase 1** — HF metadata ETL — **implemented**
2. **Phase 2** — Embeddings + semantic search — **implemented**
3. **Phase 3** — LangGraph agent (search, compare, focus, enrich) — **implemented**
4. **Phase 4** — FastAPI + chat-only web UI — **implemented**