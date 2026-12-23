"""The studio page: its language, its texts, its files and its security headers."""

import json
import re
from importlib import resources
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from discourselens.cda.screening import ITEMS, MODES, QUESTIONS
from discourselens.linguistics.markers import MARKERS
from discourselens.locales import catalog
from discourselens.studio.pages import ASSETS, _as_script, register_pages

FOLDER = resources.files("discourselens.studio").joinpath("assets")
SCRIPTS = {
    name: FOLDER.joinpath(name).read_text("utf-8") for name in ASSETS if name.endswith(".js")
}


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    register_pages(app)
    return TestClient(app)


def _data(page: str) -> dict:
    found = re.search(
        r'<script type="application/json" id="studio-data">(.*?)</script>', page, re.DOTALL
    )
    assert found
    return json.loads(found[1])


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        return {
            k: v
            for name, item in value.items()
            for k, v in _leaves(item, f"{prefix}.{name}" if prefix else name).items()
        }
    return {prefix: value}


@pytest.mark.parametrize("address", ["/estudio", "/studio"])
@pytest.mark.parametrize("language", ["es", "en"])
def test_page_is_served_in_the_language_of_the_reader(client, address, language):
    answer = client.get(address, headers={"Accept-Language": language})
    assert answer.status_code == 200
    assert f'<html lang="{language}">' in answer.text
    assert {"Accept-Language", "Cookie"} <= {
        part.strip() for part in answer.headers["vary"].split(",")
    }
    data = _data(answer.text)
    assert data["language"] == language
    assert data["texts"] == catalog(language, "studio")
    assert data["codes"] == catalog(language, "codes")
    assert data["methods"] == catalog(language, "methods")
    assert data["screening"] == catalog(language, "screening")
    assert "{{" not in answer.text


def test_language_in_the_address_is_remembered(client):
    answer = client.get("/estudio?lang=en")
    assert '<html lang="en">' in answer.text
    assert "dl_lang=en" in answer.headers["set-cookie"]
    client.cookies.clear()


def test_page_is_not_sent_again_when_it_has_not_changed(client):
    first = client.get("/studio", headers={"Accept-Language": "en"})
    again = client.get(
        "/studio", headers={"Accept-Language": "en", "If-None-Match": first.headers["etag"]}
    )
    assert again.status_code == 304
    other = client.get(
        "/studio", headers={"Accept-Language": "es", "If-None-Match": first.headers["etag"]}
    )
    assert other.status_code == 200


def test_page_allows_no_inline_code(client):
    page = client.get("/studio")
    policy = page.headers["content-security-policy"]
    assert "unsafe" not in policy and "default-src 'none'" in policy
    assert not re.search(r"<style|\sstyle=|\son[a-z]+=", page.text.split('id="studio-data"')[0])
    assert all(
        '<script type="application/json"' in tag or " src=" in tag
        for tag in re.findall(r"<script[^>]*>", page.text)
    )


def test_data_cannot_close_its_element():
    encoded = _as_script({"a": "</script><!-- & \u2028"})
    assert "<" not in encoded and "&" not in encoded and "\u2028" not in encoded
    assert json.loads(encoded) == {"a": "</script><!-- & \u2028"}


def test_files_have_their_type_and_one_version(client):
    page = client.get("/studio").text
    versions = set(re.findall(r"\?v=([0-9a-f]+)", page))
    assert len(versions) == 1
    version = versions.pop()
    for name, kind in ASSETS.items():
        answer = client.get(f"/studio-assets/{name}?v={version}")
        assert answer.status_code == 200 and answer.headers["content-type"] == kind
        assert "immutable" in answer.headers["cache-control"]
        assert client.get(f"/studio-assets/{name}").headers["cache-control"] == "no-cache"
        for imported, used in re.findall(
            r'from "\./([a-z]+\.js)(?:\?v=([0-9a-f]+))?"', answer.text
        ):
            assert imported in ASSETS and used == version


@pytest.mark.parametrize(
    "name", ["studio.html", "conversation.html", "nothing.js", "..%2Fpages.py"]
)
def test_other_files_are_not_public(client, name):
    assert client.get(f"/studio-assets/{name}").status_code == 404


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_text_used_in_the_scripts_exists(name):
    texts = catalog("es", "studio")
    known = _leaves(texts)
    source = SCRIPTS[name]
    fixed = set(re.findall(r'\bt\("([\w.]+)"', source))
    # Keys chosen by a condition, such as t(x ? "a.b" : "a.c").
    for inside in re.findall(r"\bt\(([^()`]*\?[^()`]*)", source):
        fixed |= {
            key
            for key in re.findall(r'"([\w.]+)"', inside)
            if key.split(".")[0] in texts and "." in key
        }
    counted = set(re.findall(r'\btn\("([\w.]+)"', source))
    assert not {key for key in fixed if key not in known}
    assert not {key for key in counted for form in ("one", "other") if f"{key}_{form}" not in known}
    for start in re.findall(r"\b(?:t|has)\(`([a-z]\w*\.[\w.]*)\$\{", source):
        assert any(key.startswith(start) for key in known), start


def test_every_code_has_its_text():
    """Keys made from a value: every value the server can send has a text."""
    texts, codes = catalog("es", "studio"), catalog("es", "codes")
    assert codes["layers"].keys() == texts["layer"].keys()
    tools = re.findall(r"^  (\w+): \{$|^  (\w+): \{ group:", SCRIPTS["tools.js"], re.MULTILINE)
    names = {first or second for first, second in tools}
    assert len(names) == 21 and names == texts["tool"].keys()
    fields = set(re.findall(r'\{ key: "(\w+)", kind:', SCRIPTS["tools.js"])) | {"query"}
    assert fields <= texts["lab"]["field"].keys()
    assert set(re.findall(r'help: "(\w+)"', SCRIPTS["tools.js"])) <= texts["lab"]["help"].keys()
    assert (
        set(re.findall(r'\b(?:col|amount)\("(\w+)"', SCRIPTS["tools.js"]))
        <= texts["lab"]["col"].keys()
    )
    assert {
        "context",
        "segment",
        "recode",
        "consolidation",
        "findings",
        "ideology",
        "silences",
        "challenge",
        "essay",
        "hypothesis",
    } == texts["stage"].keys()
    assert {"ready", "running", "paused", "error", "done"} == texts["status"].keys()


def test_the_screen_and_the_markers_have_every_text_they_need():
    for language in ("es", "en"):
        texts, given = catalog(language, "studio")["screening"], catalog(language, "screening")
        assert set(given["items"]) == set(QUESTIONS[1]) | set(ITEMS) and set(given["markers"]) == set(MARKERS)
        for problem in ("missing", "quote", "no_quote", "no_note", "no_target", "no_form", "crossing", "no_voice", "no_relation", "no_reason", "no_place", "no_date"):
            assert texts[f"problem_{problem}"]
        for mode in MODES:
            assert texts[f"mode_{mode}"]
        for status in ("draft", "running", "complete", "error"):
            assert texts[f"status_{status}"]
        assert catalog(language, "codes")["marker_status"].keys() == {
            "few",
            "no_reference",
            "below",
            "within",
            "above",
        }


def test_the_scripts_name_no_marker_or_question():
    """Both lists belong to the server: the page shows whatever arrives."""
    for name in ("markers.js", "screening.js", "answers.js", "thermometer.js", "compare.js", "tools.js"):
        for key in {*MARKERS, *ITEMS} - {"groups", "opposition", "power", "agency"}:
            assert not re.search(rf"\b{key}\b", SCRIPTS[name]), f"{name}: {key}"


def test_the_screen_suggests_no_cut_off_and_no_risk():
    for language, words in (("es", r"riesgo|diagn[oó]stic"), ("en", r"risk|diagnos")):
        texts = catalog(language, "studio")["screening"]
        assert not {k: v for k, v in texts.items() if re.search(words, v, re.IGNORECASE)}


def test_no_text_is_left_unused():
    """A text that nothing mentions is a leftover: its last part has to appear in some file."""
    everything = "\n".join([*SCRIPTS.values(), FOLDER.joinpath("studio.html").read_text("utf-8")])
    dynamic = {
        "terms",
        "layer",
        "pos",
        "relation",
        "syntax",
        "person",
        "status",
        "stage",
        "pending",
        "review",
    }
    for key in _leaves(catalog("es", "studio")):
        group, last = key.split(".")[0], re.sub(r"_(one|other|help)$", "", key.split(".")[-1])
        if group not in dynamic and not key.startswith(
            (
                "lab.cell.",
                "lab.example.",
                "tool.",
                "evidence.salience",
                "reliability.field",
                "reliability.segment_",
                "screening.mode_",
                "screening.status_",
                "screening.problem_",
                "screening.warn_",
                "screening.as_",
            )
        ):
            assert re.search(rf"\b{last}\b|{re.escape(key)}", everything) or last in {"no_file"}, (
                key
            )


def test_english_page_has_no_spanish(client):
    texts = _leaves(catalog("en", "studio"))
    spanish = re.compile(
        r"[ñ¿¡]|\b(el|los|las|una|del|para|texto|textos|palabra|palabras|análisis|qué|cómo)\b",
        re.IGNORECASE,
    )
    assert not {key: value for key, value in texts.items() if spanish.search(value)}
    page = client.get("/studio", headers={"Accept-Language": "en"}).text
    shell = re.sub(r"<script.*?</script>", "", page, flags=re.DOTALL)
    assert not spanish.search(re.sub(r"<[^>]+>", " ", shell))


def test_scripts_carry_no_text_of_their_own():
    """Accented letters outside comments would be a text that escaped the catalogues."""
    allowed = {'"sí": 1'}
    for name, source in SCRIPTS.items():
        code = re.sub(r"/\*.*?\*/|(?<!:)//[^\n]*", "", source, flags=re.DOTALL)
        for value in allowed:
            code = code.replace(value, "")
        assert not re.search(r"[áéíóúñ¿¡]", code, re.IGNORECASE), name


def test_texts_follow_the_house_style():
    for language in ("es", "en"):
        for key, value in _leaves(catalog(language, "studio")).items():
            assert "—" not in value and "!" not in value.replace("!=", ""), f"{language}: {key}"
            assert not re.search(r"\b(por favor|please)\b", value, re.IGNORECASE), (
                f"{language}: {key}"
            )
