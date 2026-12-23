"""Which language a text is in, from its function words."""

import pytest

from discourselens.linguistics.annotate import detect_language

RESULTS = (
    "Labour gained two seats on the council after the elections. The Conservatives kept their majority. "
    "Abbey North: Smith 512, Jones 498, Patel 233. Abbey South: Brown 604, Green 377, Khan 120. "
    "Braunston: Taylor 701, Evans 288, Hughes 95. Brixworth: Clark 655, Lewis 402, Walker 310. "
)


@pytest.mark.parametrize(("text", "language"), [
    (RESULTS * 3, "en"),  # mostly names, but what is left is English
    ("El Gobierno aprobó ayer la ley y los vecinos salieron a la calle.", "es"),
    ("Zenta kravol mirudo stebla " * 60, None),
    ("Madrid Barcelona Sevilla 1 2 3 " * 50, None),
])
def test_language_of_a_text(text, language):
    assert detect_language(text)[0] == language
