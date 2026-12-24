"""Token queries: a compact syntax for everyday use and a CQL subset for experts.

Simple syntax, one item per token::

    inmigra*            word form with wildcard (case and accents as written)
    @deber              lemma
    @deber /VERB        lemma followed by a verb
    @ley/NOUN           lemma restricted by part of speech
    crimen|delito       alternatives
    *{0,3}              up to three arbitrary tokens

A word is written as in the text, also when the tokenizer cuts it: "don't" is found as
"do" and "n't", and "right-wing" as three tokens.

CQL subset, as in Sketch Engine or CQPweb::

    [lemma="deber"] []{0,2} [pos="VERB" & word!="ser"]
    [dep="nsubj" & lemma="estado|gobierno"]
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from ..locales import LocalizedError
from .patterns import PatternError, regular, wildcard

MAX_QUERY_CHARS = 500
MAX_QUERY_ITEMS = 24
MAX_GAP = 20
_MAX_PIECES = 12  # tokens that one written word may have been cut into
_SAME_MARK = str.maketrans("’‘ʼ‐‑", "'''--")
_ATTRIBUTES = {"word", "lemma", "pos", "tag", "dep", "ent", "head"}


class TokenLike:
    """Structural type of a queryable token (see annotate.Token)."""

    text: str
    norm: str
    lemma: str
    pos: str
    dep: str
    ent: str
    head_lemma: str
    sentence: int
    start: int
    end: int


Predicate = Callable[["TokenLike"], bool]


class TokenIndex:
    """Positions of every form, lemma and category, so a query visits few tokens."""

    def __init__(self, tokens: Sequence) -> None:
        self.tables: dict[str, dict[str, list[int]]] = {
            "norm": defaultdict(list), "lemma": defaultdict(list), "pos": defaultdict(list),
            "plain": defaultdict(list), "pair": defaultdict(list),
        }
        norm, lemma, pos = self.tables["norm"], self.tables["lemma"], self.tables["pos"]
        for i, token in enumerate(tokens):
            norm[token.norm].append(i)
            lemma[token.lemma.casefold()].append(i)
            pos[token.pos].append(i)
            if (plain := _plain(token.norm)) != token.norm:
                self.tables["plain"][plain].append(i)
            if i and token.start == tokens[i - 1].end and token.norm.isalpha() and tokens[i - 1].norm.isalpha():
                self.tables["pair"][tokens[i - 1].norm + token.norm].append(i - 1)

    def positions(self, table: str, test: str | Callable[[str], bool]) -> list[int]:
        values = self.tables[table]
        if isinstance(test, str):
            return values.get(test, [])
        return [i for value, found in values.items() if test(value) for i in found]


# What an item can be looked up by: (table, literal value or test on the value).
Lookup = tuple[str, "str | Callable[[str], bool]"]


def _plain(word: str) -> str:
    """A word with one kind of apostrophe and one kind of hyphen."""
    return word.translate(_SAME_MARK)


@dataclass(frozen=True)
class _Whole:
    """A word as it is written, which the tokenizer may have cut into tokens that touch each other."""

    source: str
    pattern: Callable[[str], bool] | None = None
    lemma: bool = False  # the last piece may be any form of the word

    def length(self, tokens: Sequence, position: int, limit: int) -> int:
        """How many tokens it takes from ``position``, or 0."""
        if self.pattern is None and not self.lemma and _plain(tokens[position].norm[:1]) != self.source[0]:
            return 0
        built = ""
        for n in range(position, min(limit, position + _MAX_PIECES)):
            if n > position and tokens[n].start != tokens[n - 1].end:
                break
            if self.lemma and self._is(built + _plain(tokens[n].lemma.casefold())):
                return n - position + 1
            built += _plain(tokens[n].norm)
            if self._is(built):
                return n - position + 1
            if self.pattern is None and not self.source.startswith(built):
                break
        return 0

    def _is(self, built: str) -> bool:
        if self.pattern is None:
            return built == self.source
        # "anti-*" stands for the word that follows, not for the hyphen alone or for a comma after it.
        return self.pattern(built) and (built[-1:].isalnum() or not self.source.endswith("*"))


@dataclass(frozen=True)
class QueryItem:
    predicate: Predicate
    minimum: int = 1
    maximum: int = 1
    lookups: tuple[Lookup, ...] = ()
    wholes: tuple[_Whole, ...] = ()

    def length(self, tokens: Sequence, position: int, limit: int) -> int:
        """How many tokens one repetition takes from ``position``, or 0."""
        if self.predicate(tokens[position]):
            return 1
        return next((n for whole in self.wholes if (n := whole.length(tokens, position, limit))), 0)


@dataclass(frozen=True)
class TokenQuery:
    source: str
    items: tuple[QueryItem, ...]

    def match_at(
        self, tokens: Sequence, start: int, limit: int | None = None, failed: set[tuple[int, int]] | None = None
    ) -> int | None:
        """Return the exclusive end of the shortest match at ``start``, or None.

        ``failed`` remembers which items cannot match from which token. Sharing it between
        the starts of a search keeps several gaps in a row from multiplying the work.
        """
        items = self.items
        limit = len(tokens) if limit is None else limit
        failed = set() if failed is None else failed

        def walk(position: int, index: int) -> int | None:
            if index == len(items):
                return position
            if (position, index) in failed:
                return None
            end = attempt(position, index)
            if end is None and index:
                failed.add((position, index))
            return end

        def attempt(position: int, index: int) -> int | None:
            item = items[index]
            current, taken = position, 0
            while taken < item.minimum:
                if current >= limit or not (length := item.length(tokens, current, limit)):
                    return None
                current += length
                taken += 1
            while True:
                end = walk(current, index + 1)
                if end is not None:
                    return end
                if taken >= item.maximum or current >= limit:
                    return None
                if not (length := item.length(tokens, current, limit)):
                    return None
                current += length
                taken += 1

        end = walk(start, 0)
        return end if end is not None and end > start else None

    def _starts(self, index: TokenIndex) -> list[int] | None:
        """Candidate start positions from the first item that can be looked up."""
        shift = 0
        for item in self.items:
            if item.minimum >= 1 and item.lookups:
                found = {i - shift for table, test in item.lookups for i in index.positions(table, test)}
                return sorted(i for i in found if i >= 0)
            if item.minimum != item.maximum:
                return None
            shift += item.minimum
        return None

    def find(
        self,
        tokens: Sequence,
        boundaries: Sequence[tuple[int, int]] | None = None,
        index: TokenIndex | None = None,
    ) -> Iterator[tuple[int, int]]:
        """Yield non-overlapping (start, end) token ranges, never crossing a boundary.

        With an ``index``, ``boundaries`` must be the sentences the tokens point to.
        """
        starts = self._starts(index) if index is not None else None
        failed: set[tuple[int, int]] = set()
        if starts is not None:
            done = 0
            for start in starts:
                if start < done:
                    continue
                limit = boundaries[tokens[start].sentence][1] if boundaries else len(tokens)
                end = self.match_at(tokens, start, limit, failed)
                if end is not None:
                    yield start, end
                    done = end
            return
        for low, high in boundaries or [(0, len(tokens))]:
            position = low
            while position < high:
                end = self.match_at(tokens, position, high, failed)
                if end is None:
                    position += 1
                else:
                    yield position, end
                    position = end


def _wildcard(pattern: str) -> Callable[[str], bool]:
    pattern = pattern.casefold()
    if "*" not in pattern and "?" not in pattern:
        return lambda value: value == pattern
    try:
        return wildcard(pattern)
    except PatternError:
        raise LocalizedError("query.regex_complex") from None


def _literal(pattern: str) -> str | None:
    return None if "*" in pattern or "?" in pattern else pattern.casefold()


def _written(body: str) -> tuple[list[_Whole], list[Lookup]]:
    """The readings of a word that take several tokens, and the forms that their first token may have."""
    lemma = body.startswith("@")
    word = _plain(body.removeprefix("@").casefold())
    joint = any(not c.isalnum() and c not in "*?_" for c in word) and any(c.isalnum() for c in word)
    wholes: list[_Whole] = []
    lookups: list[Lookup] = []
    if joint and _literal(word) is None:
        stem = re.split(r"[*?]", word)[0]
        wholes.append(_Whole(word, _wildcard(word), lemma))
        lookups.append(("norm", lambda value: (plain := _plain(value)).startswith(stem) or stem.startswith(plain)))
    if "*" not in word and (joint or "?" in word):
        # "him?" can also be a word with its question mark.
        wholes.append(_Whole(word, None, lemma))
        lookups += [(table, word[:n]) for n in range(1, len(word) + 1) for table in ("norm", "plain")]
    elif word.isalpha() and not lemma:
        wholes.append(_Whole(word))  # "cannot" is "can" and "not"
        lookups.append(("pair", word))
    return wholes, lookups


def _simple_item(source: str) -> QueryItem:
    minimum = maximum = 1
    quantifier = re.search(r"\{(\d{1,2})(?:,(\d{1,2}))?\}\Z", source)
    if quantifier:
        minimum = int(quantifier[1])
        maximum = int(quantifier[2] or quantifier[1])
        source = source[: quantifier.start()]
        if maximum > MAX_GAP or minimum > maximum:
            raise LocalizedError("query.gap", n=MAX_GAP)
    tests: list[Predicate] = []
    lookups: list[Lookup] = []
    wholes: list[_Whole] = []
    for alternative in source.split("|"):
        body, slash, pos = alternative.partition("/")
        checks: list[Predicate] = []
        if body and body != "*":
            if body.startswith("@"):
                if len(body) < 2:
                    raise LocalizedError("query.lemma")
                test = _wildcard(body[1:])
                checks.append(lambda token, test=test: test(token.lemma.casefold()))
                lookups.append(("lemma", _literal(body[1:]) or test))
            else:
                test = _wildcard(body)
                checks.append(lambda token, test=test: test(token.norm))
                lookups.append(("norm", _literal(body) or test))
        if slash:
            wanted = pos.upper()
            if not wanted.isalpha():
                raise LocalizedError("query.pos")
            checks.append(lambda token, wanted=wanted: token.pos == wanted)
            if not body or body == "*":
                lookups.append(("pos", wanted))
        elif not checks:
            return QueryItem(lambda token: True, minimum, maximum)
        else:
            longer, first = _written(body)
            wholes += longer
            lookups += first
        tests.append(lambda token, checks=tuple(checks): all(check(token) for check in checks))
    if len(tests) == 1:
        return QueryItem(tests[0], minimum, maximum, tuple(lookups), tuple(wholes))
    return QueryItem(lambda token: any(test(token) for test in tests), minimum, maximum, tuple(lookups), tuple(wholes))


_CQL_TOKEN = re.compile(r"\s*\[([^\]]*)\](?:\{(\d{1,2})(?:,(\d{1,2}))?\})?")
_CQL_CONDITION = re.compile(r'\s*([a-z]+)\s*(!?=)\s*"([^"]*)"\s*')


def _cql_condition(source: str) -> Predicate:
    match = _CQL_CONDITION.fullmatch(source)
    if match is None or match[1] not in _ATTRIBUTES:
        raise LocalizedError("query.condition")
    attribute, operator, value = match[1], match[2], match[3]
    try:
        # Escapes such as \\W keep their case; everything else is compared in lower case.
        compiled = regular(re.sub(r"\\.|[^\\]+", lambda m: m[0] if m[0][0] == "\\" else m[0].lower(), value))
    except PatternError as error:
        raise LocalizedError("query.regex_complex" if error.complex else "query.regex") from None
    field = {"word": "text", "tag": "pos", "head": "head_lemma"}.get(attribute, attribute)
    wanted = operator == "="
    known: dict[str, bool] = {}

    def test(token: TokenLike) -> bool:
        value = getattr(token, field)[:120].lower()
        if value not in known:
            known[value] = compiled(value)
        return known[value] == wanted

    return test


def _cql(source: str) -> list[QueryItem]:
    items: list[QueryItem] = []
    position = 0
    while position < len(source):
        if not source[position:].strip():
            break
        match = _CQL_TOKEN.match(source, position)
        if match is None:
            raise LocalizedError("query.cql")
        minimum = int(match[2]) if match[2] else 1
        maximum = int(match[3] or match[2]) if match[2] else 1
        if maximum > MAX_GAP or minimum > maximum:
            raise LocalizedError("query.gap", n=MAX_GAP)
        groups: list[list[Predicate]] = []
        if match[1].strip():
            for option in re.split(r'\|(?=(?:[^"]*"[^"]*")*[^"]*$)', match[1]):
                groups.append(
                    [
                        _cql_condition(condition)
                        for condition in re.split(r'&(?=(?:[^"]*"[^"]*")*[^"]*$)', option)
                    ]
                )
        if groups:
            items.append(
                QueryItem(
                    lambda token, groups=groups: any(all(c(token) for c in g) for g in groups),
                    minimum,
                    maximum,
                )
            )
        else:
            items.append(QueryItem(lambda token: True, minimum, maximum))
        position = match.end()
    return items


def compile_query(source: object) -> TokenQuery:
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_QUERY_CHARS:
        raise LocalizedError("query.length", n=MAX_QUERY_CHARS)
    source = " ".join(source.split())
    items = _cql(source) if source.startswith("[") else [_simple_item(p) for p in source.split(" ")]
    if not items or len(items) > MAX_QUERY_ITEMS:
        raise LocalizedError("query.items", n=MAX_QUERY_ITEMS)
    if all(item.minimum == 0 for item in items):
        raise LocalizedError("query.optional")
    return TokenQuery(source, tuple(items))


def is_query(source: object) -> bool:
    try:
        compile_query(source)
    except LocalizedError:
        return False
    return True
