"""Evidence enrichment: catalog facts, Dataset Viewer schema, and graph routing.

Graph tests call ``build_agent().invoke`` the same way ``scripts/chat_agent.py``
and ``catalog_api/runner.py`` do. Hugging Face HTTP and PostgreSQL are mocked.
"""

from __future__ import annotations

import json
import unittest
import urllib.parse
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from catalog_agent.graph import (
    FOCUS_ANSWER_SYSTEM,
    AgentSettings,
    PlanDecision,
    build_agent,
)
from catalog_search.enrich import (
    FetchResult,
    MemoryEvidenceCache,
    gather_evidence,
)
from catalog_search.hydrate import citation_page, evidence_for_repo_ids, format_evidence_for_llm
from catalog_search.search import SearchHit

UNVERIFIED = "I couldn't verify it from the available sources."
NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


def _row(repo_id: str, **overrides: object) -> dict:
    row = {
        "repo_id": repo_id,
        "title": repo_id,
        "description": "A short catalog description.",
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "license": "",
        "gated": None,
        "sha": "rev1",
        "downloads": 12,
        "likes": 3,
        "tags": "[]",
    }
    row.update(overrides)
    return row


def _json_response(url: str, payload: dict, status: int = 200) -> FetchResult:
    return FetchResult(
        url=url,
        status=status,
        body=json.dumps(payload),
        truncated=False,
    )


def _splits_payload(repo_id: str) -> dict:
    return {
        "splits": [{"dataset": repo_id, "config": "default", "split": "train"}],
        "partial": False,
        "failed": [],
        "pending": [],
    }


def _info_payload(features: dict) -> dict:
    return {
        "dataset_info": {
            "default": {
                "features": features,
                "splits": {"train": {"name": "train"}},
            }
        },
        "partial": False,
        "failed": [],
        "pending": [],
    }


def _class_label(names: list[str]) -> dict:
    return {"label": {"_type": "ClassLabel", "names": names}}


class EnrichHelperTests(unittest.TestCase):
    def test_license_in_catalog_makes_no_huggingface_request(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            raise AssertionError(f"unexpected Hugging Face request: {url}")

        items = gather_evidence(
            "What is the license for this dataset?",
            ["acme/news"],
            {"acme/news": _row("acme/news", license="mit", gated="False")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            max_age=timedelta(hours=24),
            fetch=fetch,
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["evidence_type"], "license")
        self.assertEqual(items[0]["origin"], "catalog")
        self.assertEqual(items[0]["facts"]["license"], "mit")
        self.assertIn("huggingface.co/datasets/acme/news", items[0]["source_url"])

    def test_gated_false_is_distinct_from_unknown(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            raise AssertionError(url)

        false_item = gather_evidence(
            "Is this dataset gated?",
            ["acme/news"],
            {"acme/news": _row("acme/news", gated="False")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )[0]
        unknown_item = gather_evidence(
            "Is this dataset gated?",
            ["acme/news"],
            {"acme/news": _row("acme/news", gated=None)},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )[0]
        row = _row("acme/news")
        row.pop("gated")
        missing_item = gather_evidence(
            "Is this dataset gated?",
            ["acme/news"],
            {"acme/news": row},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )[0]
        self.assertEqual(false_item["facts"]["gated"], "false")
        self.assertEqual(unknown_item["facts"]["gated"], "unknown")
        self.assertEqual(missing_item["facts"]["gated"], "unknown")
        self.assertNotEqual(unknown_item["facts"]["gated"], "false")

    def test_neutral_label_uses_declared_schema_and_source(self) -> None:
        calls: list[str] = []

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(url)
            if "/splits?" in url:
                return _json_response(url, _splits_payload("acme/reviews"))
            if "/info?" in url:
                return _json_response(
                    url,
                    _info_payload(_class_label(["negative", "neutral", "positive"])),
                )
            raise AssertionError(url)

        items = gather_evidence(
            "Does this dataset have a neutral label?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        self.assertEqual(len(calls), 2)
        schema = items[0]
        self.assertEqual(schema["evidence_type"], "schema")
        self.assertEqual(schema["origin"], "live")
        self.assertTrue(schema["facts"]["queried_label_declared"])
        self.assertIn("neutral", schema["facts"]["declared_label_names"])
        self.assertIn("/info?", schema["source_url"])
        self.assertIn("datasets-server.huggingface.co", schema["source_url"])
        rendered = format_evidence_for_llm(items)
        self.assertIn(schema["source_url"], rendered)
        self.assertIn("neutral", rendered)

    def test_repeat_question_reuses_fresh_cache(self) -> None:
        calls: list[str] = []
        cache = MemoryEvidenceCache()

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(url)
            if "/splits?" in url:
                return _json_response(url, _splits_payload("acme/reviews"))
            return _json_response(
                url,
                _info_payload(_class_label(["negative", "neutral", "positive"])),
            )

        kwargs = {
            "cache": cache,
            "now": NOW,
            "max_age": timedelta(hours=24),
            "fetch": fetch,
        }
        rows = {"acme/reviews": _row("acme/reviews")}
        question = "Does this dataset have a neutral label?"
        first = gather_evidence(question, ["acme/reviews"], rows, **kwargs)
        second = gather_evidence(question, ["acme/reviews"], rows, **kwargs)
        self.assertEqual(len(calls), 2)
        self.assertEqual(second[0]["origin"], "cache")
        self.assertTrue(second[0]["facts"]["queried_label_declared"])
        self.assertEqual(first[0]["source_url"], second[0]["source_url"])

    def test_string_label_column_does_not_invent_classes_or_totals(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            if "/splits?" in url:
                return _json_response(url, _splits_payload("acme/reviews"))
            return _json_response(
                url,
                _info_payload({"label": {"dtype": "string", "_type": "Value"}}),
            )

        items = gather_evidence(
            "Does this dataset have a neutral label?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews", description="Reviews.")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        facts = items[0]["facts"]
        self.assertFalse(facts["labels_verified"])
        self.assertIsNone(facts["queried_label_declared"])
        self.assertEqual(facts["declared_label_names"], [])
        self.assertNotIn("num_examples", facts)
        rendered = format_evidence_for_llm(items)
        self.assertNotIn("positive", rendered)
        self.assertNotIn("negative", rendered)
        self.assertIn("does not establish", rendered)
        self.assertIn(UNVERIFIED, FOCUS_ANSWER_SYSTEM)

    def test_missing_viewer_schema_stays_unverified(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            return FetchResult(url=url, status=404, body="", truncated=False)

        items = gather_evidence(
            "Does this dataset have a neutral label?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        self.assertEqual(items[0]["status"], "missing")
        self.assertFalse(items[0]["facts"]["labels_verified"])
        self.assertEqual(items[0]["facts"].get("declared_label_names") or [], [])

    def test_stale_cache_is_kept_when_live_request_is_rate_limited(self) -> None:
        cache = MemoryEvidenceCache()
        calls: list[int] = []

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(1)
            if len(calls) == 1:
                return FetchResult(
                    url=url,
                    status=200,
                    body="# Data were collected from public news sites.\n",
                    truncated=False,
                )
            return FetchResult(url=url, status=429, body="slow down", truncated=False)

        rows = {"acme/news": _row("acme/news", description="News.")}
        question = "How was this dataset collected?"
        gather_evidence(
            question,
            ["acme/news"],
            rows,
            cache=cache,
            now=NOW,
            max_age=timedelta(hours=1),
            fetch=fetch,
        )
        again = gather_evidence(
            question,
            ["acme/news"],
            rows,
            cache=cache,
            now=NOW + timedelta(hours=3),
            max_age=timedelta(hours=1),
            fetch=fetch,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(again[0]["origin"], "stale_cache")
        self.assertIn("collected", again[0]["facts"]["excerpt"])
        self.assertIn("rate limited", again[0]["note"].lower())

    def test_evidence_scope_drops_other_datasets(self) -> None:
        evidence = [
            {"repo_id": "alpha/dataset-a", "facts": {"marker": "only-a"}},
            {"repo_id": "beta/dataset-b", "facts": {"marker": "only-b"}},
        ]
        scoped = evidence_for_repo_ids(evidence, ["beta/dataset-b"])
        rendered = format_evidence_for_llm(scoped)
        self.assertIn("only-b", rendered)
        self.assertNotIn("only-a", rendered)


_STATE: dict = {}


class _FakeChat:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self._structured = False

    def with_structured_output(self, schema: object) -> "_FakeChat":
        other = _FakeChat()
        other._structured = True
        return other

    def invoke(self, messages: list) -> object:
        if self._structured:
            return _STATE["planner"]
        blob = "\n".join(
            message.content if isinstance(message.content, str) else str(message.content)
            for message in messages
        )
        _STATE["prompts"].append(blob)
        if '"labels_verified": false' in blob:
            return AIMessage(content=UNVERIFIED)
        return AIMessage(content="Grounded answer.")


def _assistant(result: dict) -> str:
    for message in reversed(result.get("messages") or []):
        if isinstance(message, AIMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


class ChatEntryFlowTests(unittest.TestCase):
    """Same invoke contract as the CLI and API chat entry points."""

    def setUp(self) -> None:
        self.cache = MemoryEvidenceCache()
        self.fetch_calls: list[str] = []
        self.search_calls: list[str] = []
        self.catalog: dict[str, dict] = {}
        self.schemas: dict[str, object] = {}
        self.extra_splits: dict[str, list[dict[str, str]]] = {}
        self.statistics_payloads: dict[tuple[str, str, str], dict] = {}
        _STATE["prompts"] = []
        _STATE["planner"] = PlanDecision(action="clarify", message="Which domain?")
        _STATE["search_hits"] = [
            SearchHit(
                repo_id="nasa/eos",
                url="https://huggingface.co/datasets/nasa/eos",
                title="EOS",
                license="cc-by-4.0",
                downloads=5,
                tags="[]",
                description_snippet="Satellite imagery.",
                similarity=0.8,
            )
        ]

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            self.fetch_calls.append(url)
            dataset = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get(
                "dataset", [""]
            )[0]
            if "/splits?" in url:
                if dataset in self.extra_splits:
                    payload = {
                        "splits": self.extra_splits[dataset],
                        "partial": False,
                        "failed": [],
                        "pending": [],
                    }
                    return _json_response(url, payload)
                return _json_response(url, _splits_payload(dataset or "unknown"))
            if "/statistics?" in url:
                query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                subset = query.get("config", [""])[0]
                split = query.get("split", [""])[0]
                payload = self.statistics_payloads.get((dataset, subset, split))
                if payload is None:
                    return FetchResult(url=url, status=404, body="", truncated=False)
                return _json_response(url, payload)
            if "/info?" in url:
                spec = self.schemas.get(dataset, ["negative", "neutral", "positive"])
                if spec == "missing":
                    return FetchResult(url=url, status=404, body="", truncated=False)
                if spec == "string":
                    features = {"label": {"dtype": "string", "_type": "Value"}}
                else:
                    features = _class_label(list(spec))  # type: ignore[arg-type]
                return _json_response(url, _info_payload(features))
            return FetchResult(url=url, status=404, body="missing readme", truncated=False)

        def hydrate(hits: list[SearchHit]) -> dict:
            found = {}
            for hit in hits:
                repo_id = str(hit.get("repo_id") or "")
                if repo_id in self.catalog:
                    found[repo_id] = self.catalog[repo_id]
            return found

        def fetch_rows(conn: object, repo_ids: list[str]) -> dict:
            return {repo_id: self.catalog[repo_id] for repo_id in repo_ids if repo_id in self.catalog}

        def semantic_search(query: str, **kwargs: object) -> list[SearchHit]:
            self.search_calls.append(query)
            return list(_STATE["search_hits"])

        self.patches = [
            patch("catalog_search.enrich.fetch_url", fetch),
            patch("catalog_agent.graph.hydrate_hits", hydrate),
            patch("catalog_agent.graph.semantic_search", semantic_search),
            patch("catalog_agent.graph.ChatOpenAI", _FakeChat),
            patch("catalog_agent.focus.connect", MagicMock()),
            patch("catalog_agent.focus.fetch_datasets_by_repo_ids", fetch_rows),
        ]
        for item in self.patches:
            item.start()
        self.agent = build_agent(
            AgentSettings(
                evidence_cache=self.cache,
                evidence_max_age_seconds=86400,
            )
        )

    def tearDown(self) -> None:
        for item in reversed(self.patches):
            item.stop()

    def _turn(self, message: str, thread_id: str, **extra: object) -> dict:
        payload: dict = {"messages": [HumanMessage(content=message)]}
        payload.update(extra)
        return self.agent.invoke(payload, {"configurable": {"thread_id": thread_id}})

    def _add_row(self, repo_id: str, **overrides: object) -> None:
        self.catalog[repo_id] = _row(repo_id, **overrides)

    def test_license_question_through_chat_does_not_call_huggingface(self) -> None:
        self._add_row("acme/news", license="mit", gated="False")
        result = self._turn("What is the license for acme/news?", "license")
        self.assertEqual(self.fetch_calls, [])
        self.assertEqual(self.search_calls, [])
        prompt = _STATE["prompts"][-1]
        self.assertIn("mit", prompt)
        self.assertIn("gated=false", prompt)
        self.assertIn("origin: catalog", prompt)
        self.assertTrue(_assistant(result))

    def test_label_question_through_chat_cites_schema_source(self) -> None:
        self._add_row("acme/reviews")
        self.schemas["acme/reviews"] = ["negative", "neutral", "positive"]
        self._turn("Does acme/reviews have a neutral label?", "labels")
        self.assertEqual(len(self.fetch_calls), 2)
        self.assertTrue(any("/info?" in url for url in self.fetch_calls))
        prompt = _STATE["prompts"][-1]
        self.assertIn("neutral", prompt)
        self.assertIn("datasets-server.huggingface.co/info", prompt)
        self.assertIn("origin: live", prompt)
        self.assertIn(UNVERIFIED, prompt)

    def test_follow_up_reuses_cached_schema(self) -> None:
        self._add_row("acme/reviews")
        self.schemas["acme/reviews"] = ["negative", "neutral", "positive"]
        self._turn("Does acme/reviews have a neutral label?", "follow")
        after_first = len(self.fetch_calls)
        self._turn("Does it have a neutral label?", "follow")
        self.assertEqual(len(self.fetch_calls), after_first)
        self.assertEqual(self.search_calls, [])
        prompt = _STATE["prompts"][-1]
        self.assertIn("origin: cache", prompt)
        self.assertIn("neutral", prompt)
        self.assertIn("acme/reviews", prompt)

    def test_partial_schema_answer_does_not_invent_labels(self) -> None:
        self._add_row("acme/reviews", description="Reviews.")
        self.schemas["acme/reviews"] = "string"
        result = self._turn("Does acme/reviews have a neutral label?", "partial")
        prompt = _STATE["prompts"][-1]
        self.assertNotIn("positive", prompt)
        self.assertNotIn("negative", prompt)
        self.assertIn('"labels_verified": false', prompt)
        self.assertEqual(_assistant(result), UNVERIFIED)

    def test_switching_datasets_sends_only_the_current_evidence(self) -> None:
        self._add_row("alpha/dataset-a")
        self._add_row("beta/dataset-b")
        self.schemas["alpha/dataset-a"] = ["only-a-label"]
        self.schemas["beta/dataset-b"] = ["neutral", "only-b-label"]
        self._turn("Does alpha/dataset-a have a neutral label?", "switch")
        self._turn("Does beta/dataset-b have a neutral label?", "switch")
        prompt = _STATE["prompts"][-1]
        self.assertIn("beta/dataset-b", prompt)
        self.assertIn("only-b-label", prompt)
        self.assertNotIn("alpha/dataset-a", prompt)
        self.assertNotIn("only-a-label", prompt)

    def test_discovery_retrieves_and_clarification_ends_the_turn(self) -> None:
        _STATE["planner"] = PlanDecision(
            action="search",
            search_query="satellite imagery",
        )
        found = self._turn("Find datasets about satellite imagery", "discover")
        self.assertEqual(self.search_calls, ["satellite imagery"])
        self.assertEqual(self.fetch_calls, [])
        self.assertIn("nasa/eos", _assistant(found) + _STATE["prompts"][-1])
        self.assertNotIn("Evidence for the current dataset", _STATE["prompts"][-1])

        _STATE["planner"] = PlanDecision(action="clarify", message="Which domain?")
        before_searches = len(self.search_calls)
        before_fetches = len(self.fetch_calls)
        clarified = self._turn("hello", "clarify")
        self.assertEqual(_assistant(clarified), "Which domain?")
        self.assertEqual(clarified.get("route"), "end")
        self.assertEqual(clarified.get("hits"), [])
        self.assertEqual(len(self.search_calls), before_searches)
        self.assertEqual(len(self.fetch_calls), before_fetches)

    def test_comparison_of_previous_results_skips_enrichment(self) -> None:
        _STATE["planner"] = PlanDecision(action="compare_previous", message="")
        previous = [
            SearchHit(
                repo_id="nasa/eos",
                url="https://huggingface.co/datasets/nasa/eos",
                title="EOS",
                license="cc-by-4.0",
                downloads=5,
                tags="[]",
                description_snippet="Satellite imagery.",
                similarity=0.8,
            ),
            SearchHit(
                repo_id="stanfordnlp/imdb",
                url="https://huggingface.co/datasets/stanfordnlp/imdb",
                title="IMDB",
                license="other",
                downloads=100,
                tags="[]",
                description_snippet="Movie reviews.",
                similarity=0.7,
            ),
        ]
        self._turn(
            "which of those is best for NLP",
            "compare",
            last_hits=previous,
        )
        self.assertEqual(self.search_calls, [])
        self.assertEqual(self.fetch_calls, [])
        prompt = _STATE["prompts"][-1]
        self.assertIn("nasa/eos", prompt)
        self.assertIn("stanfordnlp/imdb", prompt)
        self.assertNotIn("Evidence for the current dataset", prompt)

    def test_count_question_asks_for_a_split_then_uses_that_split(self) -> None:
        repo_id = "acme/reviews"
        self._add_row(repo_id)
        self.extra_splits[repo_id] = [
            {"dataset": repo_id, "config": "default", "split": "train"},
            {"dataset": repo_id, "config": "default", "split": "test"},
        ]
        self.statistics_payloads[(repo_id, "default", "train")] = {
            "num_examples": 9,
            "partial": False,
            "statistics": [
                {
                    "column_name": "label",
                    "column_type": "class_label",
                    "column_statistics": {
                        "nan_count": 0,
                        "frequencies": {"negative": 2, "neutral": 3, "positive": 4},
                    },
                }
            ],
        }
        first = self._turn("How many examples are in each class for acme/reviews?", "counts")
        self.assertTrue(any("/splits?" in url for url in self.fetch_calls))
        self.assertFalse(any("/statistics?" in url for url in self.fetch_calls))
        first_prompt = _STATE["prompts"][-1]
        self.assertIn("status: needs_split", first_prompt)
        self.assertIn("The split is ambiguous", first_prompt)
        self.assertNotIn('"num_examples": 9', first_prompt)
        self.assertTrue(_assistant(first))

        self._turn("train", "counts")
        self.assertTrue(any("/statistics?" in url and "split=train" in url for url in self.fetch_calls))
        second_prompt = _STATE["prompts"][-1]
        self.assertIn("split: train", second_prompt)
        self.assertIn("datasets-server.huggingface.co/statistics", second_prompt)
        self.assertIn('"neutral": 3', second_prompt)
        self.assertIn('"counts_are_total": true', second_prompt)
        self.assertNotIn("status: needs_split", second_prompt)


class StatisticsHelperTests(unittest.TestCase):
    def _splits(self, repo_id: str) -> dict:
        return {
            "splits": [
                {"dataset": repo_id, "config": "default", "split": "train"},
                {"dataset": repo_id, "config": "default", "split": "test"},
            ],
            "partial": False,
            "failed": [],
            "pending": [],
        }

    def test_named_split_uses_complete_frequencies(self) -> None:
        calls: list[str] = []

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(url)
            if "/splits?" in url:
                return _json_response(url, self._splits("acme/reviews"))
            if "/statistics?" in url:
                self.assertIn("split=train", url)
                self.assertIn("config=default", url)
                return _json_response(
                    url,
                    {
                        "num_examples": 9,
                        "partial": False,
                        "statistics": [
                            {
                                "column_name": "label",
                                "column_type": "class_label",
                                "column_statistics": {
                                    "nan_count": 0,
                                    "frequencies": {"negative": 2, "neutral": 3, "positive": 4},
                                },
                            }
                        ],
                    },
                )
            raise AssertionError(url)

        items = gather_evidence(
            "How many examples of each class are in the train split?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        stats = next(item for item in items if item["evidence_type"] == "statistics")
        self.assertEqual(stats["split"], "train")
        self.assertEqual(stats["subset"], "default")
        self.assertTrue(stats["facts"]["counts_are_total"])
        self.assertTrue(stats["facts"]["class_counts_verified"])
        self.assertEqual(stats["facts"]["num_examples"], 9)
        self.assertIn("/statistics?", stats["source_url"])
        self.assertEqual(len(calls), 2)

    def test_missing_split_choice_does_not_invent_a_total(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            if "/statistics?" in url:
                raise AssertionError(url)
            return _json_response(url, self._splits("acme/reviews"))

        items = gather_evidence(
            "How many examples are in each class?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        stats = items[0]
        self.assertEqual(stats["status"], "needs_split")
        self.assertFalse(stats["facts"]["counts_are_total"])
        self.assertIsNone(stats["facts"]["num_examples"])
        self.assertIn("ambiguous", stats["note"])
        rendered = format_evidence_for_llm(items)
        self.assertNotIn("99991", rendered)

    def test_partial_statistics_are_not_totals(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            if "/splits?" in url:
                return _json_response(
                    url,
                    {
                        "splits": [{"dataset": "acme/reviews", "config": "default", "split": "train"}],
                        "partial": False,
                        "failed": [],
                        "pending": [],
                    },
                )
            return _json_response(
                url,
                {
                    "num_examples": 4,
                    "partial": True,
                    "statistics": [
                        {
                            "column_name": "label",
                            "column_type": "class_label",
                            "column_statistics": {
                                "nan_count": 0,
                                "frequencies": {"neutral": 4},
                            },
                        }
                    ],
                },
            )

        items = gather_evidence(
            "What is the class balance?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        facts = items[0]["facts"]
        self.assertTrue(facts["partial"])
        self.assertFalse(facts["counts_are_total"])
        self.assertFalse(facts["class_counts_verified"])
        self.assertIn("not totals", items[0]["note"])

    def test_histogram_does_not_invent_class_names(self) -> None:
        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            if "/splits?" in url:
                return _json_response(
                    url,
                    {
                        "splits": [{"dataset": "acme/reviews", "config": "default", "split": "train"}],
                        "partial": False,
                        "failed": [],
                        "pending": [],
                    },
                )
            return _json_response(
                url,
                {
                    "num_examples": 10,
                    "partial": False,
                    "statistics": [
                        {
                            "column_name": "label",
                            "column_type": "int",
                            "column_statistics": {
                                "nan_count": 0,
                                "histogram": {"hist": [5, 5], "bin_edges": [0, 1, 2]},
                            },
                        }
                    ],
                },
            )

        items = gather_evidence(
            "How many rows are in the train split?",
            ["acme/reviews"],
            {"acme/reviews": _row("acme/reviews")},
            cache=MemoryEvidenceCache(),
            now=NOW,
            fetch=fetch,
        )
        rendered = format_evidence_for_llm(items)
        self.assertNotIn("neutral", rendered)
        self.assertNotIn("positive", rendered)
        self.assertTrue(items[0]["facts"]["row_count_verified"])
        self.assertFalse(items[0]["facts"]["class_counts_verified"])
        self.assertIn("not labels", items[0]["note"])

    def test_repeat_count_reuses_cached_statistics(self) -> None:
        calls: list[str] = []
        cache = MemoryEvidenceCache()

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(url)
            if "/splits?" in url:
                return _json_response(
                    url,
                    {
                        "splits": [{"dataset": "acme/reviews", "config": "default", "split": "train"}],
                        "partial": False,
                        "failed": [],
                        "pending": [],
                    },
                )
            return _json_response(
                url,
                {
                    "num_examples": 10,
                    "partial": False,
                    "statistics": [],
                },
            )

        kwargs = {
            "cache": cache,
            "now": NOW,
            "max_age": timedelta(hours=24),
            "fetch": fetch,
        }
        rows = {"acme/reviews": _row("acme/reviews")}
        question = "How many rows are in the train split?"
        gather_evidence(question, ["acme/reviews"], rows, **kwargs)
        second = gather_evidence(question, ["acme/reviews"], rows, **kwargs)
        self.assertEqual(len(calls), 2)
        self.assertEqual(second[0]["origin"], "cache")
        self.assertEqual(second[0]["facts"]["num_examples"], 10)

    def test_split_follow_up_fetches_only_the_named_split(self) -> None:
        calls: list[str] = []

        def fetch(url: str, *, timeout: float, max_bytes: int) -> FetchResult:
            calls.append(url)
            if "/splits?" in url:
                return _json_response(url, self._splits("acme/reviews"))
            if "split=test" in url:
                raise AssertionError(url)
            return _json_response(
                url,
                {
                    "num_examples": 9,
                    "partial": False,
                    "statistics": [
                        {
                            "column_name": "label",
                            "column_type": "class_label",
                            "column_statistics": {
                                "nan_count": 0,
                                "frequencies": {"neutral": 9},
                            },
                        }
                    ],
                },
            )

        cache = MemoryEvidenceCache()
        rows = {"acme/reviews": _row("acme/reviews")}
        first_question = "How many examples are in each class?"
        gather_evidence(
            first_question,
            ["acme/reviews"],
            rows,
            cache=cache,
            now=NOW,
            fetch=fetch,
        )
        self.assertFalse(any("/statistics?" in url for url in calls))
        follow = gather_evidence(
            "train",
            ["acme/reviews"],
            rows,
            cache=cache,
            prior_user_texts=[first_question, "train"],
            now=NOW,
            fetch=fetch,
        )
        self.assertTrue(any("/statistics?" in url and "split=train" in url for url in calls))
        self.assertEqual(follow[0]["split"], "train")
        self.assertTrue(follow[0]["facts"]["class_counts_verified"])


class PromptContractTests(unittest.TestCase):
    def test_focus_prompt_names_readme_and_viewer_sources(self) -> None:
        self.assertIn(UNVERIFIED, FOCUS_ANSWER_SYSTEM)
        self.assertIn("source material", FOCUS_ANSWER_SYSTEM)
        self.assertIn("Do not link datasets-server.huggingface.co", FOCUS_ANSWER_SYSTEM)

    def test_viewer_api_is_not_the_page_users_open(self) -> None:
        item = {
            "repo_id": "nyu-mll/glue",
            "evidence_type": "schema",
            "source_url": "https://datasets-server.huggingface.co/info?dataset=nyu-mll%2Fglue",
            "status": "ok",
            "origin": "live",
            "subset": "",
            "split": "",
            "facts": {"queried_label_declared": True},
            "note": "Declared in the schema.",
        }
        self.assertEqual(
            citation_page(item),
            "https://huggingface.co/datasets/nyu-mll/glue/viewer",
        )
        rendered = format_evidence_for_llm([item])
        self.assertIn("page: https://huggingface.co/datasets/nyu-mll/glue/viewer", rendered)
        self.assertIn("Do not link api_source", rendered)

        counted = {
            **item,
            "evidence_type": "statistics",
            "subset": "mnli",
            "split": "train",
            "source_url": "https://datasets-server.huggingface.co/statistics?dataset=nyu-mll%2Fglue&config=mnli&split=train",
        }
        self.assertEqual(
            citation_page(counted),
            "https://huggingface.co/datasets/nyu-mll/glue/viewer/mnli/train",
        )
        self.assertIn("subset and split", FOCUS_ANSWER_SYSTEM)
        system = SystemMessage(content=FOCUS_ANSWER_SYSTEM)
        self.assertIn("unknown", system.content)
        self.assertIn("false", system.content)


if __name__ == "__main__":
    unittest.main()
