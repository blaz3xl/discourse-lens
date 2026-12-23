"""One rule for the language of a page or an answer, shared by every web surface."""

from __future__ import annotations

from starlette.requests import HTTPConnection

from ..locales import resolve

LANGUAGE_COOKIE = "dl_lang"


def request_language(request: HTTPConnection) -> str:
    """Choose the language: the page address, the app's cookie, then the browser."""
    return resolve(
        request.query_params.get("lang"),
        request.cookies.get(LANGUAGE_COOKIE),
        request.headers.get("accept-language"),
    )
