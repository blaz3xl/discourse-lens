"""Citations of a report point to places in the text, never to internal codes alone."""

from discourselens.cda.report import _docx_inline, html_inline

PLACES = {"P1.7": "§ 11", "P2.3": "p. 4"}


def test_a_code_in_the_middle_of_a_sentence_becomes_its_place():
    source = "En P1.7 atribuye la crisis al Estado [P2.3, P1.7]. La versión P9.99 no existe."
    shown = html_inline(source, PLACES)
    assert 'En <a class="cite" href="#P1.7" data-id="P1.7">§ 11</a> atribuye' in shown
    assert '<span class="cites">(<a class="cite" href="#P2.3" data-id="P2.3">p. 4</a>; ' in shown
    document = _docx_inline(source, PLACES)
    assert document.count("§ 11") == 2 and document.count(">(<") == 1
