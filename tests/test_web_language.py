from __future__ import annotations

import json
import re
import unicodedata
from html.parser import HTMLParser
from importlib import resources
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discourselens.locales import LocalizedError, catalog, text
from discourselens.web import _INDEX_HTML, _error_text, create_app

TOKEN = "language-test-token-0123456789-abcdefgh"

# Endonyms of the language switch and the title the server stores for a new conversation.
ALLOWED = ("Español", "Nueva conversación")
SPANISH_LETTERS = re.compile("[áéíóúüñ¿¡]", re.IGNORECASE)
SPANISH_WORDS = re.compile(
    r"\b(el|la|los|las|del|una|que|con|para|por|sin|pero|este|esta|ese|esa|sus|como|más|"
    r"abrir|buscar|guardar|eliminar|cerrar|cargar|fuentes|fuente|proyecto|proyectos|clave|"
    r"modelo|modelos|saldo|revisión|adjuntar|cancelar|selecciona)\b",
    re.IGNORECASE,
)


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path / "project", TOKEN)) as test_client:
        yield test_client


def _template() -> str:
    assets = resources.files("discourselens.studio").joinpath("assets", "conversation.html")
    return assets.read_text("utf-8")


class _Visible(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.scripts: list[str] = []
        self._inside = ""

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self._inside = tag
        for name, value in attrs:
            if value and name in {"aria-label", "title", "placeholder", "alt", "value"}:
                self.parts.append(value)

    def handle_endtag(self, tag):
        if tag == self._inside:
            self._inside = ""

    def handle_data(self, data):
        if self._inside == "script":
            self.scripts.append(data)
        elif not self._inside:
            self.parts.append(data)


def _javascript_strings(script: str) -> list[str]:
    """String and template literals, skipping comments and regular expressions."""
    token = re.compile(
        r"""/\*.*?\*/ | //[^\n]*
        | (?<=[(,=:\[!&|?{};]) \s* / (?:\\. | \[(?:\\.|[^\]\\])*\] | [^/\\\n])+ /
        | '((?:\\.|[^'\\\n])*)' | "((?:\\.|[^"\\\n])*)" | `((?:\\.|[^`\\])*)`""",
        re.VERBOSE | re.DOTALL,
    )
    return [
        next(group for group in match.groups() if group is not None)
        for match in token.finditer(script)
        if any(group is not None for group in match.groups())
    ]


def _spanish_in(value: str) -> bool:
    for allowed in ALLOWED:
        value = value.replace(allowed, "")
    value = unicodedata.normalize("NFC", value)
    return bool(SPANISH_LETTERS.search(value) or SPANISH_WORDS.search(value))


def test_both_languages_have_the_same_sorted_keys_and_placeholders():
    spanish, english = catalog("es", "conversation"), catalog("en", "conversation")
    assert list(spanish) == sorted(spanish) == list(english)
    for key in spanish:
        assert set(re.findall(r"\{(\w+)\}", spanish[key])) == set(
            re.findall(r"\{(\w+)\}", english[key])
        ), key


def test_every_key_used_by_the_page_and_the_server_exists():
    keys = set(catalog("es", "conversation"))
    template = _template()
    markup = set(re.findall(r"\{\{(?:js:)?(\w+)\}\}", template)) - {"lang"}
    direct = set(re.findall(r"\bt\('(\w+)'", template))
    for first, second in re.findall(r"\bt\([^()'`]*(?:\([^()]*\))?[^()'`]*\?'(\w+)':'(\w+)'", template):
        direct |= {first, second}
    direct |= {"clock_running", "clock_done"}  # chosen by the state of the analysis
    plural = {
        f"{key}_{number}"
        for key in re.findall(r"\btn\('(\w+)'", template)
        for number in ("one", "many")
    }
    source = resources.files("discourselens").joinpath("web.py").read_text("utf-8")
    server = set(re.findall(r'\b_t\(\s*"([\w.]+)"', source))
    assert markup and direct and plural and server
    assert not (markup | direct | plural | server) - keys
    assert "{{" not in _INDEX_HTML and "__PAGE_TEXTS__" not in _INDEX_HTML


def test_english_page_has_no_spanish_left(client: TestClient):
    page = client.get("/", params={"lang": "en"}).text
    assert '<html lang="en">' in page
    parser = _Visible()
    parser.feed(page)
    assert [part for part in parser.parts if _spanish_in(part)] == []
    script = "\n".join(parser.scripts)
    catalog_line = re.search(r"const T=(\{.*?\}),LANG=", script)
    assert catalog_line
    texts = json.loads(catalog_line.group(1))
    assert [value for value in texts.values() if _spanish_in(value)] == []
    literals = _javascript_strings(script.replace(catalog_line.group(1), "{}"))
    assert len(literals) > 500
    assert [literal for literal in literals if _spanish_in(literal)] == []


@pytest.mark.parametrize(
    ("query", "cookie", "header", "expected"),
    [
        (None, None, None, "es"),
        (None, None, "en-GB,en;q=0.9", "en"),
        (None, None, "fr-FR", "es"),
        (None, "es", "en", "es"),
        (None, "en", "es", "en"),
        ("en", "es", "es", "en"),
        ("es", "en", "en", "es"),
        ("xx", "en", "es", "en"),
    ],
)
def test_language_comes_from_address_then_cookie_then_browser(
    client: TestClient, query, cookie, header, expected
):
    if cookie:
        client.cookies.set("dl_lang", cookie)
    headers = {"Accept-Language": header or ""}
    params = {"lang": query} if query else {}
    page = client.get("/", params=params, headers=headers)
    assert f'<html lang="{expected}">' in page.text
    assert "Accept-Language, Cookie" in page.headers["vary"]
    detail = client.get("/api/documents", params=params, headers=headers).json()["detail"]
    assert detail == catalog(expected, "conversation")["error.token_invalid"]


def test_each_language_is_revalidated_with_its_own_tag(client: TestClient):
    spanish = client.get("/", headers={"Accept-Language": "es"}).headers["etag"]
    english = client.get("/", headers={"Accept-Language": "en", "If-None-Match": spanish})
    assert english.status_code == 200 and english.headers["etag"] != spanish
    again = client.get(
        "/", headers={"Accept-Language": "en", "If-None-Match": english.headers["etag"]}
    )
    assert again.status_code == 304


def test_an_address_choice_is_remembered_for_the_page_requests(client: TestClient):
    response = client.get("/", params={"lang": "en"})
    assert "dl_lang=en" in response.headers["set-cookie"]
    detail = client.get("/api/documents").json()["detail"]
    assert detail == catalog("en", "conversation")["error.token_invalid"]


def test_localized_document_errors_follow_the_request_language():
    from discourselens import web

    error = LocalizedError("lab.unit")
    reset = web._LANGUAGE.set("en")
    try:
        assert _error_text(error) == text("en", "lab.unit")
    finally:
        web._LANGUAGE.reset(reset)
    assert _error_text(error) == text("es", "lab.unit")
