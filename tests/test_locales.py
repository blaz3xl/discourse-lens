"""Every language has the same files, keys and placeholders."""

import json
import re
from pathlib import Path

import pytest

from discourselens import locales
from discourselens.locales import catalog, instruction, languages, resolve

ROOT = Path(locales.__file__).parent
FILES = sorted(p.relative_to(ROOT / "es").as_posix() for p in (ROOT / "es").rglob("*.*"))


def _flat(value, prefix=""):
    if isinstance(value, dict):
        return {k: v for name, item in value.items() for k, v in _flat(item, f"{prefix}/{name}").items()}
    return {prefix: value}


def test_spanish_and_english_are_available():
    assert {"es", "en"} <= set(languages())


@pytest.mark.parametrize("language", [code for code in languages() if code != "es"])
@pytest.mark.parametrize("name", FILES)
def test_same_keys_and_placeholders(language, name):
    other = ROOT / language / name
    assert other.is_file()
    if not name.endswith(".json"):
        assert set(re.findall(r"\{codes:\w+\}", (ROOT / "es" / name).read_text("utf-8"))) == set(
            re.findall(r"\{codes:\w+\}", other.read_text("utf-8")))
        return
    spanish, translated = (_flat(json.loads((ROOT / code / name).read_text("utf-8"))) for code in ("es", language))
    if name == "quality.json":  # word lists differ on purpose
        assert spanish.keys() == translated.keys()
        return
    assert spanish.keys() == translated.keys()
    for key, value in spanish.items():
        if isinstance(value, str):
            assert value.strip(), key
            assert set(re.findall(r"\{\w+\}", value)) == set(re.findall(r"\{\w+\}", translated[key])), key


def test_instructions_expand_every_code_group():
    for language in languages():
        for path in (ROOT / language / "instructions").glob("*.md"):
            assert "{codes:" not in instruction(language, path.stem)[1]


def test_language_resolution():
    assert resolve("fr", "en-GB,en;q=0.9") == "en"
    assert resolve(None, "") == "es"
    assert catalog("xx", "messages") == catalog("es", "messages")
