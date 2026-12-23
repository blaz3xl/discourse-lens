"""Laboratory tools for the conversation, limited to the documents attached to it."""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import ProjectError
from ..linguistics.annotate import located_text
from .mcp_tools import build_server

if TYPE_CHECKING:
    from ..project import Project

LABORATORY = ("search_text", "word_profile", "frequencies", "keywords", "grammar_profile", "social_actors", "compare_groups",
              "describe_texts", "statistics", "analysis_report")
# From the previous catalogue: reading with exact locations, outside context and saved work.
READING = ("read_document", "get_page", "get_paragraph", "get_context", "search_exact", "run_scope_question_candidates", "get_document_revision",
           "research_web_context", "fetch_web_source", "get_external_context", "get_linguistic_method", "search_semantic_passages")
# What the researcher keeps: notes, codes, metadata and earlier analyses. Used only when they ask for it.
RECORDS = ("list_documents", "get_document_metadata", "set_document_metadata", "annotate_span", "list_annotations", "create_codebook",
           "create_code", "list_codebooks", "list_codes", "create_research_memo", "list_research_memos", "add_user_context_evidence",
           "ask_question", "get_analysis_report", "get_finding_sources")

_ROOT: ContextVar[Path] = ContextVar("discourselens_chat_root")
_ATTACHED: ContextVar[frozenset[str]] = ContextVar("discourselens_chat_attached", default=frozenset())


@lru_cache(maxsize=8)
def _server(language: str) -> Any:
    return build_server(_ROOT.get, read_only=lambda: True, only=_ATTACHED.get, language=language, log_level="WARNING")


@lru_cache(maxsize=8)
def laboratory_catalog(language: str) -> dict[str, dict[str, object]]:
    """Name, description and arguments of each tool, as the planner reads them."""
    tools = asyncio.run(_server(language).list_tools())
    return {t.name: {"name": t.name, "description": t.description or "", "arguments": t.input_schema} for t in tools if t.name in LABORATORY}


async def call_laboratory(root: Path, attached: Collection[str], language: str, name: str, arguments: dict[str, Any]) -> Any:
    root_token, attached_token = _ROOT.set(root), _ATTACHED.set(frozenset(attached))
    try:
        return await _server(language).call_tool(name, arguments)
    finally:
        _ATTACHED.reset(attached_token)
        _ROOT.reset(root_token)


def read_for_conversation(project: Project, revision_id: str, start_offset: int = 0, max_chars: int = 100_000) -> dict[str, Any]:
    """A continuous reading in paragraphs, with the locations that the laboratory and the studio also use."""
    if type(start_offset) is not int or start_offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= 100_000:
        raise ProjectError("reading bounds are outside the supported range")
    text = located_text(project, revision_id)
    units: list[dict[str, Any]] = []
    index = used = 0
    next_start: int | None = None
    for _, end in text.paragraphs:
        first = index
        while index < len(text.tokens) and text.tokens[index].start < end:
            index += 1
        if index == first or text.tokens[first].start < start_offset:
            continue
        body = text.render(first, index)
        start = text.tokens[first].start
        if units and used + len(body) > max_chars:
            next_start = start
            break
        used += len(body)
        page = text.page_label(start)
        units.append({"revision_id": revision_id, "start_offset": start, "end_offset": text.tokens[index - 1].end,
                      "citation": f"[{text.name} · {text.location(start)}]", "text": body} | ({"page_label": page} if page else {}))
    complete = start_offset == 0 and next_start is None
    return {"revision_id": revision_id, "display_name": text.name, "total_characters": len(text.text), "total_pages": len(text.pages),
            "start_offset": units[0]["start_offset"] if units else start_offset, "end_offset": units[-1]["end_offset"] if units else start_offset,
            "coverage": "complete_document" if complete else "partial_document", "has_more": next_start is not None,
            "next_start_offset": next_start, "units": units}


def compact_reading(reading: dict[str, Any]) -> dict[str, Any]:
    """The same reading as running text: the model sees every word without repeated identifiers."""
    units = reading.get("units")
    if not isinstance(units, list):
        return reading
    lines, previous = [], None
    for unit in units:
        citation, body = str(unit.get("citation", "")), str(unit.get("text", ""))
        place = citation.strip("[]").rpartition(" · ")[2]
        lines.append(f"[{place}] {body}" if place != previous else body)
        previous = place
    return {k: v for k, v in reading.items() if k != "units"} | {
        "citation_form": f"[{reading.get('display_name')} · LOCATION]", "text": "\n".join(lines)}
