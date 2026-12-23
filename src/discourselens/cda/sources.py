"""Outside information that a researcher asks for: encyclopedic context and literature.

Only the words typed in the search leave the machine, never the documents.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from html import unescape
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from ..errors import ProjectError
from ..locales import LocalizedError
from ..web_context import _request_public_url

if TYPE_CHECKING:
    from ..project import Project

_TAGS = re.compile(r"<[^>]+>")


def _get(project: Project, name: str, url: str) -> Any:
    if project.offline_mode:
        raise LocalizedError("sources.offline")
    try:
        status, _, body = _request_public_url(url, accept="application/json")
        if status == 200:
            return json.loads(body)
    except (ProjectError, ValueError):
        pass
    raise LocalizedError("sources.unavailable", name=name)


def _terms(query: str) -> str:
    cleaned = " ".join(query.split())
    if not 3 <= len(cleaned) <= 200:
        raise LocalizedError("sources.query")
    return cleaned


def encyclopedia(project: Project, query: str, language: str) -> list[dict[str, str]]:
    """Introductions of the closest Wikipedia articles, with the date of consultation."""
    base = f"https://{language}.wikipedia.org"
    data = _get(project, "Wikipedia", f"{base}/w/api.php?" + urlencode({
        "action": "query", "generator": "search", "gsrsearch": _terms(query), "gsrlimit": 5, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "exlimit": 5, "format": "json", "formatversion": 2}))
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
    today = datetime.now(UTC).date().isoformat()
    return [{"title": p["title"], "url": f"{base}/wiki/{quote(p['title'].replace(' ', '_'))}", "retrieved": today,
             "text": p["extract"].strip()[:4_000]} for p in pages if p.get("extract", "").strip()]


def literature(project: Project, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """Academic works in Crossref, with their DOI."""
    data = _get(project, "Crossref", "https://api.crossref.org/works?" + urlencode({
        "query.bibliographic": _terms(query), "rows": max(1, min(limit, 50)),
        "select": "title,author,issued,DOI,container-title,publisher,is-referenced-by-count,type,abstract"}))
    works = []
    for item in data.get("message", {}).get("items", []):
        if not item.get("title") or not item.get("DOI"):
            continue
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        works.append({
            "title": _clean(item["title"][0]), "year": year, "doi": item["DOI"], "url": f"https://doi.org/{item['DOI']}",
            "authors": [", ".join(filter(None, (a.get("family") or a.get("name"), a.get("given")))) for a in item.get("author", [])[:12]],
            "venue": _clean((item.get("container-title") or [item.get("publisher", "")])[0]),
            "cited": item.get("is-referenced-by-count", 0), "type": item.get("type", ""), "abstract": _clean(item.get("abstract", ""))[:1_500]})
    return works


def _clean(value: str) -> str:
    return " ".join(unescape(_TAGS.sub(" ", value)).split())
