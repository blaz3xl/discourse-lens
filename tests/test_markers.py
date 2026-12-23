"""Markers are proportions that can be recounted by hand in short sentences."""

import json
from pathlib import Path

import pytest

from discourselens.linguistics.annotate import annotate_text, available_model
from discourselens.linguistics.markers import MARKERS, MIN_REFERENCE, count, markers, quoted_tokens
from discourselens.locales import LocalizedError, catalog, languages

LEXICONS = Path(__file__).resolve().parents[1] / "src" / "discourselens" / "linguistics" / "lexicons"
SPANISH = (
    "Los extranjeros son delincuentes. Los inmigrantes roban en los barrios. Ayer fueron desalojadas tres familias. "
    "La policía detuvo a dos jóvenes. Se expulsó a los refugiados. El país sufre una avalancha de inmigrantes. "
    "El desalojo dejó una muerte. Sin duda, nosotros defenderemos a nuestra gente. "
    "«Ellos nos roban el trabajo todos los días y nadie hace nada», dijo un vecino. Quizá haya otra salida, según los expertos."
)
ENGLISH = (
    "Immigrants are criminals. Foreigners steal our jobs. Three families were evicted yesterday. The police arrested two young men. "
    "Refugees were deported. The country faces a flood of migrants. The killing of a man led to violence. "
    "Clearly, we will protect our people. Perhaps there is another way, according to experts."
)


def _need(language):
    if available_model(language) is None:
        pytest.skip(f"no parser for {language}")


def _forms(annotated, key, **options):
    return [annotated.tokens[i].text for i in count(annotated, **options)[key].cases]


def test_spanish_cases():
    _need("es")
    text = annotate_text(SPANISH, language="es")
    assert _forms(text, "hidden_agent") == ["desalojadas", "expulsó"]
    assert {text.tokens[i].text for i in count(text)["hidden_agent"].harm} == {"desalojadas", "expulsó"}
    assert _forms(text, "actions_as_nouns") == ["desalojo", "muerte"]
    assert "extranjeros" in _forms(text, "qualified_groups")
    assert "refugiados" not in _forms(text, "qualified_groups")
    assert {"extranjeros", "inmigrantes", "refugiados"} <= set(_forms(text, "blanket_groups"))
    assert "jóvenes" not in _forms(text, "blanket_groups")
    assert _forms(text, "named_actors") == ["policía"]
    assert _forms(text, "dehumanising") == ["avalancha"]
    assert _forms(text, "unsourced_certainty") == ["Sin"]


def test_english_cases():
    _need("en")
    text = annotate_text(ENGLISH, language="en")
    assert _forms(text, "hidden_agent") == ["evicted", "deported"]
    assert _forms(text, "actions_as_nouns") == ["killing", "violence"]
    assert "Immigrants" in _forms(text, "qualified_groups")
    assert {"Immigrants", "Foreigners", "Refugees"} <= set(_forms(text, "blanket_groups"))
    assert "men" not in _forms(text, "blanket_groups")
    assert _forms(text, "dehumanising") == ["flood"]


def test_quoted_words_belong_to_someone_else():
    _need("es")
    text = annotate_text(SPANISH, language="es")
    quoted = {text.tokens[i].text for i in quoted_tokens(text)}
    assert {"Ellos", "roban"} <= quoted
    assert "vecino" not in quoted
    assert count(text)["loaded_words"].base < count(text, quotations=True)["loaded_words"].base
    scare = annotate_text("Hablan de «libertad» sin parar. «Esto empieza y nunca termina de cerrarse.\n\nOtro párrafo.", language="es")
    assert not quoted_tokens(scare)


def test_focus_limits_the_groups():
    _need("es")
    text = annotate_text(SPANISH, language="es")
    assert set(_forms(text, "blanket_groups", focus=["inmigrante"])) == {"inmigrantes"}
    assert count(text, ["marciano"])["dehumanising"].base == 0


def test_reference_values_place_each_text():
    _need("es")
    calm = [annotate_text("El vecino abrió la tienda. La vecina compró pan y leche en la calle. " * 4 + f"Hoy es el día {n}. " + "Es muy bueno. " * (n % 3),
                          language="es", revision_id=f"r{n}") for n in range(MIN_REFERENCE)]
    loud = annotate_text("Es un desastre absoluto, un crimen, un fraude brutal y una traición. " * 5, language="es", revision_id="loud")
    result = markers([loud], calm)
    rows = {m["marker"]: m for m in result["documents"][0]["markers"]}
    assert list(rows) == list(MARKERS)
    assert rows["loaded_words"]["status"] == "above"
    assert rows["loaded_words"]["percentile"] == 100
    assert rows["loaded_words"]["low"] < rows["loaded_words"]["value"] < rows["loaded_words"]["high"]
    assert rows["hidden_agent"]["status"] == "few"
    assert result["reference_texts"] == MIN_REFERENCE
    assert {"marker_not_diagnosis", "small_reference"} <= set(result["warnings"])
    alone = markers([loud], [loud])
    assert alone["reference_texts"] == 0
    assert {m["marker"]: m for m in alone["documents"][0]["markers"]}["loaded_words"]["status"] == "no_reference"


def test_a_language_without_grammar_is_refused():
    with pytest.raises(LocalizedError):
        markers([annotate_text("Lorem ipsum dolor sit amet.", language="la")])


@pytest.mark.parametrize("path", sorted(LEXICONS.glob("*.json")), ids=lambda p: p.stem)
def test_word_lists_of_every_language(path):
    data = json.loads(path.read_text("utf-8"))
    for name in ("harm_verbs", "harm_nouns", "dehumanising"):
        words = data[name]
        assert len(words) >= 35
        assert len(set(words)) == len(words)
        assert all(w == w.lower().strip() for w in words)


def test_every_marker_is_explained():
    for language in languages():
        assert set(catalog(language, "screening")["markers"]) == set(MARKERS)
