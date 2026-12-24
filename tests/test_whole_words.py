"""A word is found as it is written, also when the tokenizer has cut it. What is reported as absent has to be absent."""

from __future__ import annotations

import pytest

from discourselens.linguistics.annotate import Token
from discourselens.linguistics.query import TokenIndex, compile_query
from discourselens.linguistics.repair import has_frequencies, repair_lemma


def _tokens(cut: str, lemmas: dict[str, str] | None = None) -> list[Token]:
    """Tokens from a text where ``|`` marks a cut inside a written word."""
    tokens: list[Token] = []
    position = 0
    for word in cut.split(" "):
        for piece in word.split("|"):
            lemma = (lemmas or {}).get(piece, piece.casefold())
            tokens.append(Token(len(tokens), piece, piece.casefold(), lemma, "X", "", len(tokens), "", position, position + len(piece), 0))
            position += len(piece)
        position += 1
    return tokens


TEXT = _tokens(
    "Do|n’t believe him|? We can|not accept a full|-|blown racist|, or the right|-|wing press and left|-|wing press|. "
    "The anti|-|immigrant marchers met counter|-|protesters at l'|homme|. The full story", {"protesters": "protester"})


def _found(query: str, tokens: list[Token] = TEXT) -> list[str]:
    compiled = compile_query(query)
    hits = list(compiled.find(tokens))
    assert hits == list(compiled.find(tokens, None, TokenIndex(tokens))), "the index changes the answer"
    return ["|".join(t.text for t in tokens[first:last]) for first, last in hits]


@pytest.mark.parametrize(("query", "expected"), [
    ("Don’t believe him", ["Do|n’t|believe|him"]), ("don't believe him?", ["Do|n’t|believe|him|?"]),
    ("cannot", ["can|not"]), ("cannot accept", ["can|not|accept"]), ("full-blown", ["full|-|blown"]), ("racist,", ["racist|,"]),
    ("*-wing", ["right|-|wing", "left|-|wing"]), ("anti-*", ["anti|-|immigrant"]), ("right-w?ng", ["right|-|wing"]),
    ("right-wing|left-wing press", ["right|-|wing|press", "left|-|wing|press"]), ("@counter-protester", ["counter|-|protesters"]),
    ("l’homme", ["l'|homme"]), ("don’t|cannot *{0,2} a", ["can|not|accept|a"]),
])
def test_a_word_is_found_as_it_is_written(query, expected):
    assert _found(query) == expected


def test_what_is_not_in_the_text_is_still_absent():
    # Pieces that do not touch are other words, and a longer word is not the one asked for.
    for query in ("right-win", "full-story", "wing-press", "believehim", "far-right-wing", "press?", "@protester-counter"):
        assert _found(query) == [], query
    assert _found("full") == ["full", "full"]
    assert _found("can") == ["can"]


def test_the_way_of_writing_an_apostrophe_or_a_hyphen_does_not_matter():
    for written in ("don't", "don’t", "donʼt"):
        for token in ("don't", "don’t"):
            assert _found(written, _tokens(f"they {token} know")) == [token]
    assert _found("right‑wing", _tokens("the right-wing press")) == ["right-wing"]


@pytest.mark.skipif(not has_frequencies("es"), reason="needs the frequency list")
def test_a_plural_left_without_its_singular_is_repaired():
    noun = {"cobardes": "cobarde", "manos": "mano", "veces": "vez", "dólares": "dólar", "naciones": "nación", "jóvenes": "joven", "exámenes": "examen",
            "intereses": "interés", "leyes": "ley", "cafés": "café", "menús": "menú"}
    for form, lemma in noun.items():
        assert repair_lemma("es", form, form, "NOUN", "") == lemma
    for same in ("crisis", "país", "dios", "caos", "cosmos", "martes", "lunes", "virus", "análisis", "interés", "inglés", "través", "mes", "caries", "torn-us"):
        assert repair_lemma("es", same, same, "NOUN", "") == same


@pytest.mark.skipif(not has_frequencies("es"), reason="needs the frequency list")
def test_a_feminine_adjective_has_the_lemma_of_the_masculine():
    for form, given, lemma in (("proletarias", "proletaria", "proletario"), ("políticas", "política", "político"), ("americanas", "americana", "americano")):
        assert repair_lemma("es", form, given, "ADJ", "") == lemma
    for same in ("indígena", "apátrida", "agrícola", "maya", "socialista", "naranja", "hipócrita", "casa", "belga"):
        assert repair_lemma("es", same, same, "ADJ", "") == same
    assert repair_lemma("es", "política", "política", "NOUN", "") == "política"
    assert repair_lemma("ca", "polítiques", "política", "ADJ", "") == "política"
