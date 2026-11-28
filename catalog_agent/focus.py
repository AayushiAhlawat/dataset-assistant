"""Resolve user-named Hub datasets for focused Q&A (not whole search grid)."""

from __future__ import annotations

import re
from typing import Any

from catalog_db.connection import connect
from catalog_db.index_queries import fetch_datasets_by_repo_ids
from catalog_search.search import SearchHit

# owner/name with at least one char each side; allows digits, dots, dashes
_REPO_ID_RE = re.compile(
    r"(?:https?://(?:www\.)?huggingface\.co/datasets/)?"
    r"([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)"
)


def extract_repo_ids_from_text(text: str) -> list[str]:
    """Find explicit Hub dataset ids or URLs in user text."""
    if not text.strip():
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for m in _REPO_ID_RE.finditer(text):
        rid = m.group(1).strip().strip("/")
        if rid and rid not in seen:
            seen.add(rid)
            ordered.append(rid)
    return ordered


def match_repo_ids_against_last_hits(text: str, last_hits: list[SearchHit]) -> list[str]:
    """If the user names a dataset from the prior turn without the full owner/name path."""
    if not text.strip() or not last_hits:
        return []
    lower = text.lower()
    matched: list[str] = []
    for hit in last_hits:
        rid = str(hit.get("repo_id") or "").strip()
        if not rid:
            continue
        if rid.lower() in lower:
            matched.append(rid)
            continue
        short = rid.split("/")[-1].lower()
        if len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", lower):
            matched.append(rid)
    return list(dict.fromkeys(matched))


def _row_to_search_hit(repo_id: str, row: dict[str, Any]) -> SearchHit:
    desc = str(row.get("description") or "").strip()
    snippet = desc[:400] + ("…" if len(desc) > 400 else "")
    return SearchHit(
        repo_id=repo_id,
        url=str(row.get("url") or f"https://huggingface.co/datasets/{repo_id}"),
        title=str(row.get("title") or repo_id),
        license=str(row.get("license") or ""),
        downloads=int(row["downloads"]) if row.get("downloads") is not None else None,
        tags=str(row.get("tags") or "[]"),
        description_snippet=snippet,
        similarity=None,
    )


def resolve_focus_hits(
    repo_ids: list[str],
    last_hits: list[SearchHit],
) -> list[SearchHit]:
    """Build SearchHit list for named ids, preferring rows from the last retrieval turn."""
    if not repo_ids:
        return []

    by_id = {str(h.get("repo_id")): h for h in last_hits if h.get("repo_id")}
    resolved: list[SearchHit] = []
    missing: list[str] = []

    for rid in repo_ids:
        if rid in by_id:
            resolved.append(by_id[rid])
        else:
            missing.append(rid)

    if missing:
        with connect() as conn:
            rows = fetch_datasets_by_repo_ids(conn, missing)
        for rid in missing:
            row = rows.get(rid)
            if row:
                resolved.append(_row_to_search_hit(rid, row))

    if len(resolved) < len(repo_ids):
        have = {h.get("repo_id") for h in resolved}
        for rid in repo_ids:
            if rid not in have:
                resolved.append(stub_search_hit(rid))
    return resolved


def stub_search_hit(repo_id: str) -> SearchHit:
    """Minimal hit when the id is named but not in Postgres yet."""
    return SearchHit(
        repo_id=repo_id,
        url=f"https://huggingface.co/datasets/{repo_id}",
        title=repo_id,
        license="",
        description_snippet="",
        tags="[]",
        similarity=None,
    )


def is_follow_up_question(text: str) -> bool:
    """Short reply in an ongoing thread (e.g. answering a clarifying question)."""
    t = text.strip()
    if not t or len(t) > 400:
        return False
    lower = t.lower()
    if re.search(
        r"\b(find|search|show me|recommend|discover|list datasets|datasets for)\b",
        lower,
    ):
        return False
    if extract_repo_ids_from_text(t):
        return False
    return True


def repo_ids_from_conversation(
    messages: list[object],
    *,
    human_message_class: type,
) -> list[str]:
    """Last explicit owner/name the user mentioned in the thread."""
    for msg in reversed(messages):
        if isinstance(msg, human_message_class):
            content = msg.content
            text = content if isinstance(content, str) else str(content)
            ids = extract_repo_ids_from_text(text)
            if ids:
                return ids
    return []


def detect_focus_repo_ids(user_text: str, last_hits: list[SearchHit]) -> list[str]:
    """Ids the user is asking about (explicit paths + names from last turn)."""
    ids = extract_repo_ids_from_text(user_text)
    ids.extend(match_repo_ids_against_last_hits(user_text, last_hits))
    return list(dict.fromkeys(ids))


def user_wants_comparison(question: str) -> bool:
    q = question.lower()
    hints = (
        "compare",
        "versus",
        " vs ",
        "which is best",
        "which one",
        "better",
        "contrast",
        "rank",
        "pick between",
        "difference between",
    )
    return any(h in q for h in hints)