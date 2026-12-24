"""Reading text, tokens and syntactic annotation tied to canonical offsets.

The canonical text of a PDF keeps the line breaks and hyphenation of the page.
Parsing it as it stands breaks sentences in the middle, so annotation runs on a
*reading text* (joined lines, no running headers) and every token is mapped back
to the canonical offsets. Citations therefore always point at the stored source.
"""

from __future__ import annotations

import gzip
import json
import re
import statistics
import threading
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from ..locales import LocalizedError
from .query import TokenIndex
from .repair import GLUED_LANGUAGES, repair_lemma, split_glued_words

if TYPE_CHECKING:
    from ..project import Project

ANNOTATION_VERSION = "annotation-v3"
# Larger model first: quality matters more than load time for a single reader.
PARSER_MODELS: dict[str, tuple[str, ...]] = {
    "es": ("es_core_news_lg", "es_core_news_md", "es_core_news_sm"),
    "en": ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"),
    "ca": ("ca_core_news_lg", "ca_core_news_md", "ca_core_news_sm"),
    "pt": ("pt_core_news_lg", "pt_core_news_md", "pt_core_news_sm"),
    "fr": ("fr_core_news_lg", "fr_core_news_md", "fr_core_news_sm"),
    "it": ("it_core_news_lg", "it_core_news_md", "it_core_news_sm"),
    "de": ("de_core_news_lg", "de_core_news_md", "de_core_news_sm"),
    "nl": ("nl_core_news_lg", "nl_core_news_md", "nl_core_news_sm"),
    "sv": ("sv_core_news_lg", "sv_core_news_md", "sv_core_news_sm"),
}
_PARSE_BLOCK_CHARS = 60_000
_WORD = re.compile(r"[^\W_]+(?:['’\-·][^\W_]+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"»”')\]]*\s+(?=[\"«“¿¡(\[]?[A-ZÁÉÍÓÚÜÑÀÈÒÇ0-9])")
_FUNCTION_POS = {"ADP", "AUX", "CCONJ", "SCONJ", "DET", "PART", "PRON", "PUNCT", "SYM", "SPACE", "X", "NUM"}
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}


@dataclass(slots=True)
class Token:
    i: int
    text: str
    norm: str
    lemma: str
    pos: str
    dep: str
    head: int
    morph: str
    start: int
    end: int
    sentence: int
    ent: str = ""
    head_lemma: str = ""

    @property
    def is_word(self) -> bool:
        return self.pos not in {"PUNCT", "SYM", "SPACE"} and any(c.isalpha() for c in self.text)

    def feature(self, name: str) -> str:
        for item in self.morph.split("|"):
            key, _, value = item.partition("=")
            if key == name:
                return value
        return ""


@dataclass
class AnnotatedText:
    """One document revision, tokenised and (when a parser exists) analysed."""

    revision_id: str
    name: str
    language: str
    model: str | None
    text: str
    tokens: list[Token]
    sentences: list[tuple[int, int]]
    paragraphs: list[tuple[int, int]]
    pages: list[tuple[int, int, str]] = field(default_factory=list)
    _index: TokenIndex | None = field(default=None, repr=False)
    cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def index(self) -> TokenIndex:
        if self._index is None:
            self._index = TokenIndex(self.tokens)
        return self._index

    @property
    def parsed(self) -> bool:
        return self.model is not None

    @property
    def words(self) -> list[Token]:
        return [token for token in self.tokens if token.is_word]

    def page_label(self, offset: int) -> str | None:
        for start, end, label in self.pages:
            if start <= offset < end:
                return label
        return None

    def location(self, offset: int) -> str:
        label = self.page_label(offset)
        if label is not None:
            return f"p. {label}"
        for ordinal, (start, end) in enumerate(self.paragraphs, 1):
            if offset < end or start > offset:
                return f"§ {ordinal}"
        return f"§ {max(1, len(self.paragraphs))}"

    def sentence_span(self, index: int) -> tuple[int, int]:
        low, high = self.sentences[index]
        return self.tokens[low].start, self.tokens[high - 1].end

    def render(self, first: int, last: int) -> str:
        """Readable text of a token range: words rejoined, spacing of the source."""
        pieces: list[str] = []
        previous: Token | None = None
        for token in self.tokens[first:last]:
            if previous is not None and (
                token.start > previous.end
                or self.language in GLUED_LANGUAGES and previous.is_word and token.is_word
            ):
                pieces.append(" ")
            pieces.append(token.text)
            previous = token
        return "".join(pieces)

    def sentence_text(self, index: int) -> str:
        return self.render(*self.sentences[index])


# --------------------------------------------------------------------------- #
# Reading text
# --------------------------------------------------------------------------- #


def join_hyphenation(text: str) -> str:
    """Undo end-of-line hyphenation in a display string (not in the source)."""
    return re.sub(r"(?<=[^\W\d_])[-\u00ad]\s*\n\s*(?=[^\W\d_])", "", text)


def _running_lines(text: str, pages: Sequence[tuple[int, int, str]]) -> set[str]:
    """Headers and footers: short lines repeated at page edges, digits ignored."""
    if len(pages) < 4:
        return set()
    edges: Counter[str] = Counter()
    for start, end, _ in pages:
        lines = [line.strip() for line in text[start:end].splitlines() if line.strip()]
        for line in {*lines[:2], *lines[-2:]}:
            if len(line) <= 120:
                edges[re.sub(r"\d+", "#", line)] += 1
    return {line for line, count in edges.items() if count >= max(3, len(pages) * 0.4)}


@dataclass
class ReadingText:
    text: str
    offsets: list[int]
    paragraphs: list[tuple[int, int]]  # ranges in the reading text


_BULLET = re.compile(r"\s*(?:[•●▪◦·‣■□➢✓*–—-]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])\s+")


def reading_text(text: str, pages: Sequence[tuple[int, int, str]] = ()) -> ReadingText:
    """Join wrapped lines and hyphenated words, keeping an offset map to the source."""
    running = _running_lines(text, pages)
    edges = set()
    for start, end, _ in pages:
        edges.update((start, end))
    lines: list[tuple[int, str]] = []
    position = 0
    for raw in text.splitlines(keepends=True):
        lines.append((position, raw))
        position += len(raw)
    lengths = [len(raw.strip()) for _, raw in lines if raw.strip()]
    typical = statistics.quantiles(lengths, n=4)[2] if len(lengths) >= 4 else 0
    wrapped = bool(lengths) and typical < 160 and len(lengths) > 8

    out: list[str] = []
    offsets: list[int] = []
    paragraphs: list[tuple[int, int]] = []
    paragraph_start = 0
    previous: str | None = None

    def close() -> None:
        nonlocal paragraph_start, previous
        while out and out[-1] == " " and len(out) > paragraph_start:
            out.pop()
            offsets.pop()
        if len(out) > paragraph_start:
            paragraphs.append((paragraph_start, len(out)))
            out.append("\n")
            offsets.append(offsets[-1])
        paragraph_start = len(out)
        previous = None

    blank = False
    for start, raw in lines:
        stripped = raw.strip()
        if not stripped:
            blank = True
            continue
        if re.sub(r"\d+", "#", stripped) in running or (pages and re.fullmatch(r"[\d\s|/–-]{1,9}", stripped)):
            continue
        lead = raw.index(stripped[0])
        if previous is not None:
            starts_new = bool(_BULLET.match(stripped))
            if blank and not (wrapped and previous[-1] not in ".:;!?»”\"" and stripped[0].islower()):
                starts_new = True
            if not wrapped or previous[-1] in ".!?:;»”\"" and len(previous) < typical * 0.8 or len(previous) < typical * 0.55 and (stripped[0].isupper() or stripped[0] in "¿¡«“\""):
                starts_new = True
            if starts_new:
                close()
            elif out and out[-1] in "-\u00ad" and len(out) >= 2 and out[-2].isalpha() and stripped[0].islower():
                out.pop()
                offsets.pop()
            elif out:
                out.append(" ")
                offsets.append(offsets[-1])
        blank = False
        space = False
        for index, char in enumerate(stripped):
            if char.isspace():
                space = True
                continue
            if space:
                out.append(" ")
                offsets.append(start + lead + index - 1)
                space = False
            if char == "\u00ad":
                continue
            out.append(char)
            offsets.append(start + lead + index)
        previous = stripped
    close()
    return ReadingText("".join(out), offsets, paragraphs)


# --------------------------------------------------------------------------- #
# Language
# --------------------------------------------------------------------------- #

_PROFILES = {
    "es": "de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante",
    "en": "the of and to in is that for it as was with be by on not he his but at are this have from or had an they which one you were her all she there would their we him been has when who will no more if out so",
    "ca": "de la que el en i a els es del les un per amb no una seu són al com més però seva ha aquest aquesta entre quan molt sense sobre també fins hi on qui des tot ens durant dels als pel pels perquè aquests",
    "pt": "de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele das tem à seu sua ou ser quando muito há nos já está eu também só pelo pela até isso ela entre era depois",
    "fr": "de la le et les des en un du une que est pour qui dans a par plus pas au sur ne se ce il sont mais comme ou nous avec son ses aux cette été elle leur ont fait être ces deux tout sans même",
    "it": "di e il la che in un a per è una sono con non del si da come le dei nel alla più anche al delle ma gli della ha questo lo i loro nella se dal suo sua essere tra dalla molto cui degli sul",
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden aus er hat dass sie nach wird bei einer um am sind noch wie einem über einen so zum war haben nur oder aber",
    "nl": "de van het een en in is dat op te zijn met voor niet die aan er om ook als dan maar bij nog uit door over naar heeft hij ze wordt tot je werd kan deze meer worden geen dit was wij onze",
    "sv": "och i att det som en på är av för med den till inte har de ett om vi var men jag så från kan när ska eller sig vara hade mot under också efter där alla över skulle nu vid mer",
}
_PROFILE_SETS = {language: frozenset(words.split()) for language, words in _PROFILES.items()}


def detect_language(text: str) -> tuple[str | None, float]:
    """Identify the language from its function words; None when nothing is clear."""
    words = [w.casefold() for w in _WORD.findall(text[:60_000])][:8_000]
    if len(words) < 4:
        return None, 0.0
    counts = Counter(words)
    scores = {
        language: sum(counts[word] for word in vocabulary) / len(words)
        for language, vocabulary in _PROFILE_SETS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    best, second = ranked[0], ranked[1]
    # Lists and results are full of names: few function words, but all from one language.
    clear = best[1] >= 0.05 and best[1] >= 2 * second[1] and len(words) >= 100
    if best[1] < 0.12 and not clear:
        return None, best[1]
    return best[0], round(best[1] - second[1], 4)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

_PIPELINES: OrderedDict[str, Any] = OrderedDict()
_PIPELINE_LOCK = threading.Lock()
_MEMORY: OrderedDict[tuple[str, str], AnnotatedText] = OrderedDict()
_MEMORY_LOCK = threading.Lock()
_MAX_PIPELINES = 2
_MAX_MEMORY_DOCUMENTS = 24


def available_model(language: str) -> str | None:
    from importlib.util import find_spec

    if find_spec("spacy") is None:
        return None
    for model in PARSER_MODELS.get(language, ()):
        if find_spec(model) is not None:
            return model
    return None


def installed_languages() -> list[dict[str, Any]]:
    return [
        {"code": code, "model": available_model(code), "lexicon": code in lexicon_languages()}
        for code in PARSER_MODELS
    ]


def lexicon_languages() -> set[str]:
    folder = resources.files("discourselens.linguistics").joinpath("lexicons")
    return {item.name[:-5] for item in folder.iterdir() if item.name.endswith(".json")}


def _pipeline(model: str) -> Any:
    with _PIPELINE_LOCK:
        if model in _PIPELINES:
            _PIPELINES.move_to_end(model)
            return _PIPELINES[model]
        from ..nlp import load_spacy

        pipeline = load_spacy(model.split("_")[0], model).pipeline
        _PIPELINES[model] = pipeline
        while len(_PIPELINES) > _MAX_PIPELINES:
            _PIPELINES.popitem(last=False)
        return pipeline


def _blocks(reading: ReadingText) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    start = end = 0
    for low, high in reading.paragraphs:
        if end > start and high - start > _PARSE_BLOCK_CHARS:
            blocks.append((start, end))
            start = low
        end = high
    if end > start:
        blocks.append((start, end))
    return blocks


def _parse(reading: ReadingText, model: str, language: str) -> tuple[list[Token], list[tuple[int, int]]]:
    pipeline = _pipeline(model)
    tokens: list[Token] = []
    sentences: list[tuple[int, int]] = []
    offsets = reading.offsets
    boundaries = {low for low, _ in reading.paragraphs}
    for low, high in _blocks(reading):
        document = pipeline(reading.text[low:high])
        index_of: dict[int, int] = {}
        kept = [token for token in document if not token.is_space]
        base = len(tokens)
        for index, token in enumerate(kept):
            index_of[token.i] = base + index
        sentence_first: int | None = None
        for index, token in enumerate(kept):
            start = low + token.idx
            last = start + len(token.text) - 1
            is_new = token.is_sent_start or start in boundaries or not sentences and sentence_first is None
            if is_new or sentence_first is None:
                if sentence_first is not None:
                    sentences.append((sentence_first, base + index))
                sentence_first = base + index
            tokens.append(
                Token(
                    base + index, token.text, token.text.casefold(),
                    repair_lemma(language, token.text, token.lemma_ or token.text, token.pos_, str(token.morph)),
                    token.pos_, token.dep_,
                    index_of.get(token.head.i, base + index), str(token.morph),
                    offsets[start], offsets[last] + 1, len(sentences), token.ent_type_ or "",
                )
            )
        if sentence_first is not None:
            sentences.append((sentence_first, len(tokens)))
    for number, (low, high) in enumerate(sentences):
        for token in tokens[low:high]:
            token.sentence = number
            # A paragraph break can split what the parser saw as one sentence.
            if not low <= token.head < high:
                token.head = token.i
    for token in tokens:
        token.head_lemma = "" if token.head == token.i else tokens[token.head].lemma
    return tokens, sentences


def _surface(reading: ReadingText) -> tuple[list[Token], list[tuple[int, int]]]:
    """Tokenise without a parser: forms and sentences only, never invented grammar."""
    tokens: list[Token] = []
    sentences: list[tuple[int, int]] = []
    pattern = re.compile(_WORD.pattern + r"|[^\w\s]", re.UNICODE)
    for low, high in reading.paragraphs:
        paragraph = reading.text[low:high]
        cuts = [0, *[m.end() for m in _SENTENCE_END.finditer(paragraph)], len(paragraph)]
        for left, right in pairwise(cuts):
            first = len(tokens)
            for match in pattern.finditer(paragraph, left, right):
                start, end = low + match.start(), low + match.end()
                text = match[0]
                index = len(tokens)
                tokens.append(
                    Token(index, text, text.casefold(), text.casefold(),
                          "X" if any(c.isalnum() for c in text) else "PUNCT", "", index, "",
                          reading.offsets[start], reading.offsets[end - 1] + 1, len(sentences))
                )
            if len(tokens) > first:
                sentences.append((first, len(tokens)))
    return tokens, sentences


def annotate_text(
    text: str,
    *,
    language: str | None = None,
    revision_id: str = "",
    name: str = "",
    pages: Sequence[tuple[int, int, str]] = (),
) -> AnnotatedText:
    """Annotate one text. A missing parser yields surface tokens, stated as such."""
    if language is None:
        language = detect_language(text)[0]
    language = (language or "und").casefold().split("-")[0].split("_")[0]
    reading = reading_text(text, pages)
    reading.text, reading.offsets, reading.paragraphs = split_glued_words(
        language, reading.text, reading.offsets, reading.paragraphs
    )
    model = available_model(language)
    tokens, sentences = _parse(reading, model, language) if model else _surface(reading)
    paragraphs = [
        (reading.offsets[low], reading.offsets[high - 1] + 1) for low, high in reading.paragraphs
    ]
    return AnnotatedText(revision_id, name, language, model, text, tokens, sentences, paragraphs, list(pages))


def _encode(annotated: AnnotatedText) -> bytes:
    rows = [
        [t.text, t.lemma, t.pos, t.dep, t.head, t.morph, t.start, t.end, t.sentence, t.ent]
        for t in annotated.tokens
    ]
    payload = {"tokens": rows, "sentences": annotated.sentences, "paragraphs": annotated.paragraphs}
    return gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(), 5)


def _decode(blob: bytes) -> tuple[list[Token], list[tuple[int, int]], list[tuple[int, int]]]:
    payload = json.loads(gzip.decompress(blob))
    tokens = [
        Token(i, r[0], r[0].casefold(), r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9])
        for i, r in enumerate(payload["tokens"])
    ]
    for token in tokens:
        token.head_lemma = "" if token.head == token.i else tokens[token.head].lemma
    return (
        tokens,
        [(low, high) for low, high in payload["sentences"]],
        [(low, high) for low, high in payload["paragraphs"]],
    )


def revision_pages(project: Project, revision_id: str) -> list[tuple[int, int, str]]:
    rows = project.db.execute(
        "SELECT canonical_start,canonical_end,page_label,page_index FROM pages "
        "WHERE revision_id=? ORDER BY page_index",
        (revision_id,),
    ).fetchall()
    return [
        (row["canonical_start"], row["canonical_end"], str(row["page_label"] or row["page_index"] + 1))
        for row in rows
    ]


def revision_language(project: Project, revision_id: str) -> str | None:
    """The researcher's declared language wins over detection."""
    row = project.db.execute(
        "SELECT document_id FROM document_revisions WHERE id=?", (revision_id,)
    ).fetchone()
    if row is None:
        raise LocalizedError("lab.revision_missing")
    declared = project.document_metadata(row["document_id"]).get("language")
    if isinstance(declared, str) and declared.strip():
        return declared.strip().casefold().split("-")[0].split("_")[0]
    return None


def annotate_revision(project: Project, revision_id: str) -> AnnotatedText:
    """Annotate a stored revision, reusing the saved annotation when it is current."""
    declared = revision_language(project, revision_id)
    text = project.revision_text(revision_id)
    language = declared or detect_language(text)[0] or "und"
    model = available_model(language)
    key = (str(project.root), f"{revision_id}:{language}:{model}")
    with _MEMORY_LOCK:
        cached = _MEMORY.get(key)
        if cached is not None:
            _MEMORY.move_to_end(key)
            return cached
    summary = project.document_revision_summary(revision_id)
    name = str(summary["display_name"])
    pages = revision_pages(project, revision_id)
    signature = f"{ANNOTATION_VERSION}:{language}:{model or 'surface'}:{summary['canonical_hash']}"
    row = project.db.execute(
        "SELECT payload FROM linguistic_annotations WHERE revision_id=? AND signature=?",
        (revision_id, signature),
    ).fetchone()
    if row is not None:
        tokens, sentences, paragraphs = _decode(row["payload"])
        annotated = AnnotatedText(
            revision_id, name, language, model, text, tokens, sentences, paragraphs, pages
        )
    else:
        annotated = annotate_text(
            text, language=language, revision_id=revision_id, name=name, pages=pages
        )
        if not project.read_only and model:
            with project.db:
                project.db.execute("DELETE FROM linguistic_annotations WHERE revision_id=?", (revision_id,))
                project.db.execute(
                    "INSERT INTO linguistic_annotations(revision_id,signature,payload,created_at) "
                    "VALUES(?,?,?,datetime('now'))",
                    (revision_id, signature, _encode(annotated)),
                )
    with _MEMORY_LOCK:
        _MEMORY[key] = annotated
        while len(_MEMORY) > _MAX_MEMORY_DOCUMENTS:
            _MEMORY.popitem(last=False)
    return annotated


def located_text(project: Project, revision_id: str) -> AnnotatedText:
    """Paragraphs and pages with the same numbering as the annotation, without waiting for the parser."""
    key = (str(project.root), f"{revision_id}:reading")
    with _MEMORY_LOCK:
        cached = _MEMORY.get(key)
    if cached is None:
        name = str(project.document_revision_summary(revision_id)["display_name"])
        cached = annotate_text(project.revision_text(revision_id), language="und", revision_id=revision_id, name=name,
                               pages=revision_pages(project, revision_id))
        with _MEMORY_LOCK:
            _MEMORY[key] = cached
            while len(_MEMORY) > _MAX_MEMORY_DOCUMENTS:
                _MEMORY.popitem(last=False)
    return cached


def is_content(token: Token) -> bool:
    return token.is_word and token.pos not in _FUNCTION_POS
