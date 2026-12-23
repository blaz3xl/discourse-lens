"""Searches written by people and models: same answers as ``re``, but never a stalled server."""

from __future__ import annotations

import random
import re
import time

import pytest

from discourselens.linguistics.annotate import annotate_text
from discourselens.linguistics.patterns import PatternError, regular, wildcard
from discourselens.linguistics.query import compile_query
from discourselens.linguistics.stats import _log_choose, fisher_exact
from discourselens.locales import LocalizedError

WORDS = ["", "a", "b", "ab", "aab", "abab", "ba", "bb", "aaaa", "abc", "a1", "1", "-", "a-b", "ñandú"]


@pytest.mark.parametrize("pattern", [
    "a", "a|b", "(a|b)*", "(?:ab)+", "a?b", "a{2}", "a{1,3}b?", "a{2,}", "[ab]+", "[^a]", "[a-c]{2,3}", r"\w+", r"\W", r"a\d", r".*b", "(a*)*b?",
    "(a|ab)(c|bcd)?", "[]a]", "[a-]+", r"\-", "", "a||b", "^ab$", "a*?b", r"[\w-]+",
])
def test_patterns_answer_like_the_standard_library(pattern):
    ours, theirs = regular(pattern), re.compile(pattern)
    for word in WORDS:
        assert ours(word) == (theirs.fullmatch(word) is not None), word


def test_random_patterns_answer_like_the_standard_library():
    chance = random.Random(7)

    def expression(depth: int) -> str:
        if depth == 0 or chance.random() < 0.3:
            return chance.choice("ab.")
        kind = chance.randrange(4)
        if kind == 0:
            return expression(depth - 1) + expression(depth - 1)
        if kind == 1:
            return f"({expression(depth - 1)}|{expression(depth - 1)})"
        return f"({expression(depth - 1)}){chance.choice(['*', '+', '?', '{1,2}', '{2}'])}"

    for _ in range(300):
        pattern = expression(3)
        ours, theirs = regular(pattern), re.compile(pattern)
        for word in ("", "a", "b", "ab", "ba", "aab", "abb", "bab"):
            assert ours(word) == (theirs.fullmatch(word) is not None), (pattern, word)


@pytest.mark.parametrize("pattern", ["(", "a)", "[a", "*a", "a**", "(?=a)", r"\1", "a{3,1}", "[b-a]", "\\"])
def test_wrong_patterns_are_refused(pattern):
    with pytest.raises(PatternError):
        regular(pattern)


def test_a_wildcard_stands_for_any_letters():
    assert wildcard("inmigra*")("inmigrantes") and not wildcard("inmigra*")("emigrantes")
    assert wildcard("p?so")("piso") and not wildcard("p?so")("pso")
    assert wildcard("**a.b")("xa.b") and not wildcard("**a.b")("xacb")


@pytest.mark.parametrize("query", [
    '[word="(a|a)*b"]', '[word="(a*)*(a*)*(a*)*b"]', "*a*a*a*a*a*a*a*a*a*b", '[word="(a|b)*a(a|b){60}c"]',
    "*{0,20} " * 8 + "ausente", "[]{0,20}" * 8 + '[word="ausente"]',
])
def test_hostile_searches_finish_quickly(query):
    text = annotate_text(("a" * 118 + " ") * 3 + "y luego nada más que palabras sueltas sin punto final " * 60, language="und")
    started = time.process_time()
    assert not list(compile_query(query).find(text.tokens, text.sentences, text.index))
    assert not list(compile_query(query).find(text.tokens, text.sentences))
    assert time.process_time() - started < 6


def test_a_pattern_that_grows_too_much_is_refused():
    with pytest.raises(LocalizedError) as refused:
        compile_query('[word="((a{20}){20}){20}"]')
    assert refused.value.key == "query.regex_complex"


def test_fisher_is_exact_and_fast_with_large_counts():
    def slow(a, b, c, d):
        row, column, total = a + b, a + c, a + b + c + d
        weights = {x: _log_choose(row, x) + _log_choose(total - row, column - x) - _log_choose(total, column)
                   for x in range(max(0, column - total + row), min(row, column) + 1)}
        return sum(2.718281828459045 ** w for w in weights.values() if w <= weights[a] + 1e-7)

    chance = random.Random(3)
    for _ in range(200):
        table = [chance.randrange(0, 40) for _ in range(4)]
        if sum(table):
            assert fisher_exact(*table) == pytest.approx(min(1.0, slow(*table)), abs=1e-9), table
    started = time.process_time()
    assert fisher_exact(10**9, 10**9, 10**9, 10**9) == 1.0
    assert 0 < fisher_exact(500_000_000, 500_020_000, 500_020_000, 500_000_000) < 1
    assert time.process_time() - started < 3
