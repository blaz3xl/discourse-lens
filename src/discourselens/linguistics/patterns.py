"""Patterns on single words that cannot stall the server.

The regular expressions of the standard library backtrack: a short pattern can need
years on a short word. Searches come from people and from models, so patterns are
matched here with an automaton, in time proportional to the length of the word.
Supported: literals, ``.``, classes, ``\\w \\d \\s``, groups, ``|`` and ``* + ? {m,n}``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

MAX_STATES = 400
_MAX_CACHED = 20_000
_CLASSES: dict[str, Callable[[str], bool]] = {
    "d": str.isdecimal, "s": str.isspace, "w": lambda c: c.isalnum() or c == "_",
    "D": lambda c: not c.isdecimal(), "S": lambda c: not c.isspace(), "W": lambda c: not (c.isalnum() or c == "_"),
}
_REPEAT = re.compile(r"(?:([*+?])|\{(\d{1,2})(?:(,)(\d{1,2})?)?\})\??")
Node = tuple[Any, ...]


class PatternError(ValueError):
    """The pattern is wrong; ``complex`` when it is only too large."""

    def __init__(self, *, complex: bool = False) -> None:
        super().__init__("complex" if complex else "invalid")
        self.complex = complex


class _Parser:
    """Pattern to tree. Nodes: char(test), cat(parts), alt(options), rep(part, low, high)."""

    def __init__(self, source: str) -> None:
        self.source, self.at = source, 0

    def peek(self) -> str:
        return self.source[self.at] if self.at < len(self.source) else ""

    def take(self) -> str:
        if self.at >= len(self.source):
            raise PatternError
        self.at += 1
        return self.source[self.at - 1]

    def options(self) -> Node:
        found = [self.sequence()]
        while self.peek() == "|":
            self.take()
            found.append(self.sequence())
        return found[0] if len(found) == 1 else ("alt", found)

    def sequence(self) -> Node:
        parts: list[Node] = []
        while self.peek() not in {"", "|", ")"}:
            if self.peek() == "^" and self.at == 0 or self.peek() == "$" and self.at == len(self.source) - 1:
                self.take()  # the whole word is always matched
                continue
            part = self.atom()
            if repeat := _REPEAT.match(self.source, self.at):
                self.at = repeat.end()
                low, high = {"*": (0, None), "+": (1, None), "?": (0, 1)}.get(repeat[1] or "", (0, 0))
                if repeat[2]:
                    low = int(repeat[2])
                    high = int(repeat[4]) if repeat[4] else None if repeat[3] else low
                    if high is not None and high < low:
                        raise PatternError
                part = ("rep", part, low, high)
            parts.append(part)
        return ("cat", parts)

    def atom(self) -> Node:
        char = self.take()
        if char == "(":
            if self.peek() == "?":
                if self.source[self.at : self.at + 2] != "?:":
                    raise PatternError
                self.at += 2
            inner = self.options()
            if self.take() != ")":
                raise PatternError
            return inner
        if char == "[":
            return ("char", self.char_class())
        if char == ".":
            return ("char", lambda c: True)
        if char == "\\":
            return ("char", self.escape())
        if char in "*+?{":
            raise PatternError
        return ("char", char.__eq__)

    def escape(self) -> Callable[[str], bool]:
        char = self.take()
        if char in _CLASSES:
            return _CLASSES[char]
        if char.isalnum():
            raise PatternError
        return char.__eq__

    def char_class(self) -> Callable[[str], bool]:
        negated = self.peek() == "^"
        if negated:
            self.take()
        tests: list[Callable[[str], bool]] = []
        first = True
        while first or self.peek() != "]":
            first = False
            low = self.take()
            if low == "\\":
                tests.append(self.escape())
            elif self.peek() == "-" and self.source[self.at + 1 : self.at + 2] not in {"", "]"}:
                self.take()
                high = self.take()
                if high < low:
                    raise PatternError
                tests.append(lambda c, low=low, high=high: low <= c <= high)
            else:
                tests.append(low.__eq__)
        self.take()
        return lambda c: any(test(c) for test in tests) != negated


class Pattern:
    """Tests whether a pattern matches a whole word. States are visited as sets, never one path at a time."""

    def __init__(self, tree: Node) -> None:
        self._tests: list[Callable[[str], bool] | None] = [None]  # state 0 accepts
        self._next: list[list[int]] = [[]]
        self._start = self._closure([self._build(tree, 0)])
        self._cache: dict[tuple[frozenset[int], str], frozenset[int]] = {}

    def _state(self, test: Callable[[str], bool] | None, following: list[int]) -> int:
        if len(self._tests) >= MAX_STATES:
            raise PatternError(complex=True)
        self._tests.append(test)
        self._next.append(following)
        return len(self._tests) - 1

    def _build(self, node: Node, out: int) -> int:
        """Add the states of a node that continue in ``out``; return where it starts."""
        kind = node[0]
        if kind == "char":
            return self._state(node[1], [out])
        if kind == "cat":
            for part in reversed(node[1]):
                out = self._build(part, out)
            return out
        if kind == "alt":
            return self._state(None, [self._build(option, out) for option in node[1]])
        _, part, low, high = node
        if high is None:
            loop = self._state(None, [out])
            self._next[loop].append(self._build(part, loop))
            out = loop
        else:
            end = out
            for _ in range(high - low):
                out = self._state(None, [end, self._build(part, out)])
        for _ in range(low):
            out = self._build(part, out)
        return out

    def _closure(self, states: Iterable[int]) -> frozenset[int]:
        """The states that read a character, or accept, reachable without reading any."""
        pending, seen = list(states), set()
        while pending:
            state = pending.pop()
            if state not in seen:
                seen.add(state)
                if state and self._tests[state] is None:
                    pending += self._next[state]
        return frozenset(s for s in seen if not s or self._tests[s] is not None)

    def __call__(self, word: str) -> bool:
        current = self._start
        for char in word:
            key = (current, char)
            following = self._cache.get(key)
            if following is None:
                reached = [self._next[s][0] for s in current if (test := self._tests[s]) is not None and test(char)]
                following = self._closure(reached)
                if len(self._cache) >= _MAX_CACHED:
                    self._cache.clear()
                self._cache[key] = following
            if not following:
                return False
            current = following
        return 0 in current


def regular(source: str) -> Pattern:
    """A regular expression, without backreferences or lookaround. Compare it with lower-case words."""
    parser = _Parser(source)
    tree = parser.options()
    if parser.at != len(source):
        raise PatternError
    return Pattern(tree)


def wildcard(source: str) -> Pattern:
    """A word where ``*`` stands for any letters and ``?`` for exactly one."""
    anything: Node = ("char", lambda c: True)
    parts = [("rep", anything, 0, None) if c == "*" else anything if c == "?" else ("char", c.__eq__)
             for c in re.sub(r"\*+", "*", source)]
    return Pattern(("cat", parts))
