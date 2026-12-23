"""Texts of the application, one folder per language. Code only refers to keys.

Adding a language means adding a folder with the same files; a test compares the keys.
Three languages stay independent: the interface, the analysed text and the report.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from typing import Any

from ..errors import DocumentError

DEFAULT_LANGUAGE = "es"
_ROOT = resources.files("discourselens.locales")


@lru_cache(maxsize=1)
def languages() -> tuple[str, ...]:
    return tuple(sorted(item.name for item in _ROOT.iterdir() if item.joinpath("messages.json").is_file()))


def resolve(*candidates: str | None) -> str:
    """First supported language in a list of tags or Accept-Language headers."""
    for candidate in candidates:
        for item in (candidate or "").split(","):
            code = item.split(";")[0].strip().casefold().replace("_", "-").split("-")[0]
            if code in languages():
                return code
    return DEFAULT_LANGUAGE


@lru_cache(maxsize=64)
def catalog(language: str, name: str) -> Mapping[str, Any]:
    return json.loads(_ROOT.joinpath(resolve(language), f"{name}.json").read_text("utf-8"))


def text(language: str, key: str, /, **values: object) -> str:
    """Message by key, with named values. A missing key is a programming error."""
    message = catalog(language, "messages")[key]
    return message.format(**values) if values else message


def labels(language: str, group: str) -> Mapping[str, str]:
    return catalog(language, "codes")[group]


@lru_cache(maxsize=128)
def instruction(language: str, name: str) -> tuple[str, str]:
    """Title and body of a stage instruction; {codes:group} expands to its labels."""
    title, _, body = _ROOT.joinpath(resolve(language), "instructions", f"{name}.md").read_text("utf-8").partition("\n")
    for group, options in catalog(language, "codes").items():
        body = body.replace("{codes:" + group + "}", "; ".join(f"{code} = {label}" for code, label in options.items()))
    return title.lstrip("# ").strip(), body.strip()


class LocalizedError(DocumentError):
    """An error a person will read: it carries its key so each interface can translate it."""

    def __init__(self, key: str, /, **values: object) -> None:
        self.key, self.values = key, values
        super().__init__(text(DEFAULT_LANGUAGE, key, **values))

    def localized(self, language: str) -> str:
        return text(language, self.key, **self.values)
