"""LangGraph flow: plan (clarify or search) → retrieve → answer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from catalog_agent.focus import (
    detect_focus_repo_ids,
    extract_repo_ids_from_text,
    is_follow_up_question,
    repo_ids_from_conversation,
    resolve_focus_hits,
    user_wants_comparison,
)
from catalog_search.catalog import DEFAULT_CHROMA_PATH
from catalog_search.hydrate import format_hits_for_llm, hydrate_hits
from catalog_search.search import SearchHit, semantic_search

_PLAN_RULES = """Rules:
- If the user greets you or asks what you can do, set action=clarify with a short helpful reply.
- If the request is too vague to search (e.g. "data" or "ML dataset" with no topic), ask ONE short clarifying question (action=clarify).
- If the user names specific Hub dataset id(s) (owner/name) or asks about ONE dataset from the prior list (e.g. "what about squad", "license on imdb"), use action=focus with focus_repo_ids — NOT compare_previous for the whole list.
- If the user wants to compare or rank MANY prior results without naming ids ("which of those is best for NLP"), use action=compare_previous.
- If you need a fresh discovery search (new topic or no prior results to compare), set action=search with search_query: a concise English phrase for semantic search (include region, domain, modality, format when the user mentioned them).
- Do not invent dataset names; you only decide clarify vs search vs compare_previous vs focus.
"""


def _plan_system(catalog_note: str) -> str:
    return (
        "You route user messages for a Hugging Face dataset discovery assistant.\n"
        f"{catalog_note}\n\n"
        + _PLAN_RULES
    )


ANSWER_SYSTEM = """You recommend Hugging Face datasets ONLY from the retrieved list below.
Write for a human researcher in plain English — no JSON, no code fences, no raw key names (do not say "repo_id").
For each good match use a numbered list item: the dataset id as bold text, then short bullets for why it fits, license, and a markdown link labeled "Open on Hugging Face" with the URL.
Prefer higher-download datasets when relevance is similar. Mention gated access if listed.
If none fit well, say so and suggest how the user could refine their ask.
Never cite datasets that are not in the retrieved list."""

COMPARE_ANSWER_SYSTEM = """You compare Hugging Face datasets ONLY from the retrieved list below.
The user is asking a follow-up about datasets already shown in this conversation (e.g. which is best for machine learning, NLP, or fine-tuning).
Rank or contrast them using only the metadata provided (description, tags, license, downloads, gated).
Use plain English — no JSON, no code blocks, no field names like repo_id.
Use standard markdown only: **Section:** text (never mix * and ** on the same label).
Bold each dataset id with **owner/name**; use bullets for trade-offs.
State which is the best fit and why; mention trade-offs honestly.
You do not have column names, label fields, or sample rows — say when ML suitability cannot be verified from metadata alone.
Never cite datasets that are not in the retrieved list."""

FOCUS_ANSWER_SYSTEM = """You answer questions about the specific Hugging Face dataset(s) listed below — and ONLY those.

Use a direct Q&A style. Never title your reply as a comparison. Do not compare, rank, or discuss other datasets unless the user explicitly asked to compare.

Use catalog metadata only (description, tags, license, downloads). For questions about algorithms, statistical methods, or mathematical formulation: report only what the description or tags say; if the catalog does not document it, say clearly that this metadata does not specify formulations or methods (you do not have the actual data files).

Write in plain English with standard markdown. Bold each dataset id with **owner/name**.
Never cite datasets that are not in the list below."""


class PlanDecision(BaseModel):
    """Structured output from the planner: clarify, search, or compare prior results."""

    action: Literal["clarify", "search", "compare_previous", "focus"] = Field(
        description=(
            "clarify = ask user one question; "
            "search = new semantic retrieval; "
            "compare_previous = rank/compare the full prior result set; "
            "focus = answer about specific dataset id(s) only"
        )
    )
    message: str = Field(
        default="",
        description="When action=clarify, the full assistant reply to the user",
    )
    search_query: str = Field(
        default="",
        description="When action=search, query string for vector search",
    )
    focus_repo_ids: list[str] = Field(
        default_factory=list,
        description="When action=focus, one or more owner/name Hub dataset ids",
    )


class AgentState(TypedDict, total=False):
    """LangGraph state passed between plan, retrieve, and answer nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    search_query: str
    hits: list[SearchHit]
    last_hits: list[SearchHit]
    active_focus: list[str]
    route: str
    answer_mode: str


@dataclass
class AgentSettings:
    """Runtime configuration for retrieval and OpenAI models."""

    chroma_path: Path = DEFAULT_CHROMA_PATH
    top_k: int = 8
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    catalog_note: str = (
        "The catalog is a local semantic index over Hugging Face dataset metadata "
        "(PostgreSQL + Chroma), not a live Hub API search."
    )
    verbose_retrieval: bool = False


def _latest_user_text(messages: list[BaseMessage]) -> str:
    """Return the content of the most recent human message, or an empty string."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            content = msg.content
            if isinstance(content, str):
                return content
            return str(content)
    return ""


def _conversation_transcript(messages: list[BaseMessage], limit: int = 12) -> str:
    """Format recent user/assistant turns as plain text for the planner prompt."""
    lines: list[str] = []
    for msg in messages[-limit:]:
        if isinstance(msg, HumanMessage):
            role = "User"
        elif isinstance(msg, AIMessage):
            role = "Assistant"
        else:
            continue
        content = msg.content
        text = content if isinstance(content, str) else str(content)
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _format_last_hits_for_planner(last_hits: list[SearchHit]) -> str:
    if not last_hits:
        return "(none — first turn or nothing retrieved yet)"
    lines = []
    for hit in last_hits:
        repo = hit.get("repo_id") or ""
        if repo:
            lines.append(f"- {repo}")
    return "\n".join(lines) if lines else "(none)"


def build_agent(settings: AgentSettings | None = None):
    """Build and compile the LangGraph agent with in-memory conversation checkpointing."""
    settings = settings or AgentSettings()
    llm_cache: dict[str, object] = {}

    def planner_structured():
        """Return a cached OpenAI client that outputs structured ``PlanDecision`` objects."""
        if "planner" not in llm_cache:
            llm_cache["planner"] = ChatOpenAI(
                model=settings.openai_model, temperature=0
            ).with_structured_output(PlanDecision)
        return llm_cache["planner"]

    def answer_llm():
        """Return a cached OpenAI client used to write the final dataset recommendations."""
        if "answer" not in llm_cache:
            llm_cache["answer"] = ChatOpenAI(
                model=settings.openai_model, temperature=0.2
            )
        return llm_cache["answer"]

    plan_system = _plan_system(settings.catalog_note)

    def _plan_focus(
        focus_ids: list[str],
        last_hits: list[SearchHit],
        user_text: str,
    ) -> dict:
        focus_hits = resolve_focus_hits(focus_ids, last_hits)
        compare = user_wants_comparison(user_text) and len(focus_hits) > 1
        if settings.verbose_retrieval:
            print(
                f"Focus: {len(focus_hits)} dataset(s) "
                f"({', '.join(focus_ids)}), mode={'compare' if compare else 'focus'}"
            )
        return {
            "route": "answer",
            "search_query": "",
            "hits": focus_hits,
            "answer_mode": "compare" if compare else "focus",
            "active_focus": list(focus_ids),
        }

    def plan_node(state: AgentState) -> dict:
        """Decide whether to clarify with the user or proceed with semantic search."""
        user_text = _latest_user_text(state["messages"])
        last_hits = state.get("last_hits") or []
        active_focus = list(state.get("active_focus") or [])

        explicit_ids = extract_repo_ids_from_text(user_text)
        if explicit_ids:
            return _plan_focus(explicit_ids, last_hits, user_text)

        if active_focus and is_follow_up_question(user_text):
            return _plan_focus(active_focus, last_hits, user_text)

        if is_follow_up_question(user_text):
            prior_named = repo_ids_from_conversation(
                state["messages"], human_message_class=HumanMessage
            )
            if prior_named:
                return _plan_focus(prior_named, last_hits, user_text)

        focus_ids = detect_focus_repo_ids(user_text, last_hits)
        if focus_ids:
            return _plan_focus(focus_ids, last_hits, user_text)

        transcript = _conversation_transcript(state["messages"])
        prior = _format_last_hits_for_planner(last_hits)
        decision: PlanDecision = planner_structured().invoke(
            [
                SystemMessage(content=plan_system),
                HumanMessage(
                    content=(
                        f"Conversation:\n{transcript}\n\n"
                        f"Datasets recommended in the last search turn (for follow-ups):\n{prior}\n\n"
                        "Decide the next step."
                    )
                ),
            ]
        )
        if decision.action == "clarify":
            text = decision.message.strip() or "What kind of dataset are you looking for?"
            return {
                "messages": [AIMessage(content=text)],
                "route": "end",
                "search_query": "",
                "hits": [],
                "answer_mode": "recommend",
                "active_focus": active_focus,
            }
        if decision.action == "focus" and decision.focus_repo_ids:
            return _plan_focus(decision.focus_repo_ids, last_hits, user_text)

        if (
            decision.action == "compare_previous"
            and active_focus
            and is_follow_up_question(user_text)
        ):
            return _plan_focus(active_focus, last_hits, user_text)

        if decision.action == "compare_previous" and last_hits:
            if settings.verbose_retrieval:
                print(
                    "Follow-up: comparing previous retrieval "
                    f"({len(last_hits)} datasets), no new Chroma search"
                )
            return {
                "route": "answer",
                "search_query": "",
                "hits": list(last_hits),
                "answer_mode": "compare",
                "active_focus": [],
            }
        if decision.action == "compare_previous" and not last_hits:
            if settings.verbose_retrieval:
                print("compare_previous requested but no last_hits; falling back to search")
        query = decision.search_query.strip() or _latest_user_text(state["messages"])
        return {
            "route": "retrieve",
            "search_query": query,
            "hits": [],
            "answer_mode": "recommend",
            "active_focus": [],
        }

    def retrieve_node(state: AgentState) -> dict:
        """Run Phase 2 vector search and store top-k hits in state."""
        query = (state.get("search_query") or _latest_user_text(state["messages"])).strip()
        if settings.verbose_retrieval:
            print(f"Retrieving datasets for query: {query!r}")
        hits = semantic_search(
            query,
            k=settings.top_k,
            chroma_path=settings.chroma_path,
        )
        if settings.verbose_retrieval:
            print(f"  Retrieved {len(hits)} hit(s)")
        return {"hits": hits, "search_query": query}

    def answer_node(state: AgentState) -> dict:
        """Generate a grounded reply using only retrieved catalog entries."""
        hits = state.get("hits") or []
        context = format_hits_for_llm(hits, hydrate_hits(hits))
        user_ask = _latest_user_text(state["messages"])
        mode = state.get("answer_mode") or "recommend"
        if mode == "focus":
            system = FOCUS_ANSWER_SYSTEM
            query_note = f"(focused Q&A on {len(hits)} named dataset(s) only)"
        elif mode == "compare":
            system = COMPARE_ANSWER_SYSTEM
            query_note = "(comparison of datasets from the previous search in this thread)"
        else:
            system = ANSWER_SYSTEM
            query_note = state.get("search_query", "")
        reply = answer_llm().invoke(
            [
                SystemMessage(content=system),
                HumanMessage(
                    content=(
                        f"User request: {user_ask}\n\n"
                        f"Search query used: {query_note}\n\n"
                        f"Retrieved datasets:\n{context}"
                    )
                ),
            ]
        )
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        prior = state.get("last_hits") or []
        if mode == "focus" and prior:
            keep_last_hits = list(prior)
        else:
            keep_last_hits = list(hits)
        if mode == "focus":
            next_focus = list(state.get("active_focus") or [])
            if not next_focus:
                next_focus = [str(h.get("repo_id")) for h in hits if h.get("repo_id")]
        elif mode == "compare":
            next_focus = []
        else:
            next_focus = []
        return {
            "messages": [AIMessage(content=content)],
            "last_hits": keep_last_hits,
            "active_focus": next_focus,
        }

    def route_after_plan(state: AgentState) -> str:
        """Route to END, answer (skip retrieve), or new retrieval."""
        route = state.get("route")
        if route == "end":
            return END
        if route in ("compare", "answer"):
            return "answer"
        return "retrieve"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan",
        route_after_plan,
        {"retrieve": "retrieve", "answer": "answer", END: END},
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)

    memory = MemorySaver()
    return graph.compile(checkpointer=memory)
