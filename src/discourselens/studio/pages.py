"""The studio page and its files: one page, with its texts in the language of the reader."""

from __future__ import annotations

import hashlib
import html
import json
import re
from functools import lru_cache
from importlib import resources

from fastapi import FastAPI, HTTPException, Request, Response

from ..locales import catalog, languages, text
from .language import LANGUAGE_COOKIE, request_language

_SCRIPT, _STYLE = "text/javascript; charset=utf-8", "text/css; charset=utf-8"
# Only these files leave the folder; the rest of it is not public.
ASSETS = {
    "studio.css": _STYLE,
    **{
        f"{name}.js": _SCRIPT
        for name in (
            "studio",
            "core",
            "charts",
            "texts",
            "studies",
            "study",
            "views",
            "evidence",
            "reading",
            "lab",
            "tools",
            "library",
            "screening",
            "answers",
            "thermometer",
            "compare",
            "markers",
        )
    },
}
_IMPORT = re.compile(r'(from "\./|import\("\./)([a-z]+\.js)"')
_PLACEHOLDER = re.compile(r"\{\{([a-z_.]+)\}\}")
_SECURITY = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


@lru_cache(maxsize=1)
def _assets() -> tuple[dict[str, bytes], str]:
    """Contents of every file and one version for all, so that modules never mix versions."""
    folder = resources.files("discourselens.studio").joinpath("assets")
    sources = {name: folder.joinpath(name).read_text("utf-8") for name in ASSETS}
    version = hashlib.sha256("\0".join(sources.values()).encode()).hexdigest()[:16]
    return {
        name: _IMPORT.sub(rf'\g<1>\g<2>?v={version}"', source).encode()
        for name, source in sources.items()
    }, version


def _as_script(value: object) -> str:
    """JSON for a script element: no text in it can close the element or open a comment."""
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    for character in "<>&\u2028\u2029":
        encoded = encoded.replace(character, f"\\u{ord(character):04x}")
    return encoded


@lru_cache(maxsize=16)
def _page(language: str) -> tuple[str, str]:
    texts = catalog(language, "studio")
    names = {code: catalog(code, "connect")["language_name"] for code in languages()}
    data = {
        "language": language,
        "languages": names,
        "texts": texts,
        "codes": catalog(language, "codes"),
        "methods": catalog(language, "methods"),
        "screening": catalog(language, "screening"),
        "sections": {
            key: text(language, f"cda.section.{key}")
            for key in ("planteamiento", "actores", "estrategias", "ideologia", "cierre")
        },
    }
    values = {"lang": language, "version": _assets()[1], "data": _as_script(data)}

    def fill(match: re.Match[str]) -> str:
        key = match[1]
        if key in values:
            return values[key]
        found: object = texts
        for part in key.split("."):
            found = found[part]  # type: ignore[index]
        return html.escape(str(found))

    template = (
        resources.files("discourselens.studio").joinpath("assets", "studio.html").read_text("utf-8")
    )
    page = _PLACEHOLDER.sub(fill, template)
    return page, f'W/"{hashlib.sha256(page.encode()).hexdigest()[:32]}"'


def register_pages(app: FastAPI) -> None:
    """Add the page, at its Spanish and English addresses, and the files it loads."""

    @app.get("/estudio", include_in_schema=False)
    @app.get("/studio", include_in_schema=False)
    def studio(request: Request) -> Response:
        language = request_language(request)
        page, tag = _page(language)
        headers = {
            "ETag": tag,
            "Cache-Control": "no-cache",
            "Vary": "Accept-Language, Cookie",
            **_SECURITY,
        }
        if tag in request.headers.get("if-none-match", ""):
            response = Response(status_code=304, headers=headers)
        else:
            response = Response(page, media_type="text/html; charset=utf-8", headers=headers)
        if request.query_params.get("lang") in languages():
            # Keep the choice, so the requests of the page answer in the same language.
            response.set_cookie(
                LANGUAGE_COOKIE, language, max_age=31_536_000, path="/", samesite="lax"
            )
        return response

    @app.get("/studio-assets/{name}", include_in_schema=False)
    def asset(request: Request, name: str) -> Response:
        if name not in ASSETS:
            raise HTTPException(404, catalog(request_language(request), "studio")["app"]["no_file"])
        contents, version = _assets()
        current = request.query_params.get("v") == version
        return Response(
            contents[name],
            media_type=ASSETS[name],
            headers={
                "Cache-Control": "public, max-age=31536000, immutable" if current else "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )
