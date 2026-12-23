"""Grammar of discourse: who acts, how, with what certainty, and what is taken for granted.

The functions here locate *forms* (a passive without agent, a change-of-state verb,
a first person plural) with parser output and declared lexicons. A form is evidence
to be read in context, not a finding: metaphor, topos, euphemism and evaluation
marks are candidates by definition, and every result says which rule produced it.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

from .annotate import AnnotatedText, Token
from .query import TokenQuery, compile_query
from .repair import zipf

SUBJECT = {"nsubj", "csubj", "nsubj:pass", "nsubjpass", "csubjpass", "sb", "sbp", "expl:subj"}
PASSIVE_SUBJECT = {"nsubj:pass", "nsubjpass", "csubjpass", "sbp"}
OBJECT = {"obj", "dobj", "oa", "iobj", "dative", "da"}
AGENT = {"obl:agent", "agent", "sbp"}
OBLIQUE = {"obl", "obj", "nmod", "obl:agent", "agent", "pobj", "obl:arg"}
SE_PASSIVE = {"expl:pass", "expl:impers", "expl:impers "}
_CONJUNCT = {"conj", "cj"}
_REPORTING_COMPLEMENTS = ("ccomp", "parataxis")
# Labels live in locales/<language>/codes.json, groups "layers" and "marks".
LAYERS = ("agency", "actors", "person", "modality", "presupposition", "polarity", "evidentiality", "intensification",
          "mitigation", "evaluation", "connectives", "disclaimer", "metaphor", "topos")
CANDIDATE_LAYERS = {"evaluation", "metaphor", "topos", "disclaimer", "mitigation"}


@dataclass(frozen=True, slots=True)
class Mark:
    layer: str
    type: str
    start: int  # canonical offsets
    end: int
    first: int  # token range
    last: int
    sentence: int
    strength: str = ""
    note: str = ""


@dataclass(frozen=True, slots=True)
class Clause:
    predicate: int
    sentence: int
    lemma: str
    voice: str  # active, middle, passive, passive_no_agent, se_passive, impersonal, existential, copular
    process: str
    person: str
    number: str
    tense: str
    mood: str
    negated: bool
    modal: str
    subject: int | None
    objects: tuple[int, ...]
    agent: int | None
    finite: bool


@lru_cache(maxsize=16)
def lexicon(language: str) -> dict[str, Any] | None:
    path = resources.files("discourselens.linguistics").joinpath("lexicons", f"{language}.json")
    if not path.is_file():
        return None
    return json.loads(path.read_text("utf-8"))


@lru_cache(maxsize=16)
def _compiled(language: str) -> tuple[tuple[str, str, str, TokenQuery], ...]:
    data = lexicon(language)
    if data is None:
        return ()
    return tuple(
        (layer, entry["t"], entry.get("s", ""), compile_query(entry["q"]))
        for layer, entries in data["layers"].items()
        for entry in entries
    )


@lru_cache(maxsize=16)
def word_sets(language: str) -> dict[str, frozenset[str]]:
    data = lexicon(language) or {}
    result: dict[str, frozenset[str]] = {
        "reporting": frozenset(data.get("reporting_verbs", ())),
        "we": frozenset(data.get("generic_we", ())),
        "they": frozenset(data.get("they", ())),
        "nominal_exclude": frozenset(data.get("nominalization_exclude", ())),
        **{name: frozenset(data.get(name, ())) for name in (
            "pronominal_verbs", "existential_verbs", "lexical_se", "passive_auxiliaries", "modal_verbs", "negators",
            "expletives", "relative_pronouns",
            # Only some languages declare these; an empty set changes nothing.
            "impersonal_verbs", "impersonal_subjects", "se_clitics", "se_clitic_labels", "auxiliary_verbs",
            "negation_particles", "predicative_labels", "never_passive", "harm_verbs", "harm_nouns", "dehumanising")},
        "agent_marker": frozenset(data.get("passive_agent", ())),
    }
    for kind, lemmas in data.get("processes", {}).items():
        result[f"process:{kind}"] = frozenset(lemmas)
    for kind, lemmas in data.get("human_nouns", {}).items():
        result[f"human:{kind}"] = frozenset(lemmas)
    # Lemmas are compared folded, and folding turns the German "ß" into "ss".
    return {name: words | {w.casefold() for w in words} for name, words in result.items()}


# --------------------------------------------------------------------------- #
# Clauses
# --------------------------------------------------------------------------- #


def children_of(tokens: Sequence[Token]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = defaultdict(list)
    for token in tokens:
        if token.head != token.i:
            children[token.head].append(token.i)
    return children


def _process_type(lemma: str, sets: dict[str, frozenset[str]], copular: bool) -> str:
    if copular:
        return "relational"
    for kind in ("existential", "verbal", "mental", "relational", "behavioural"):
        if lemma in sets.get(f"process:{kind}", ()):
            return kind
    return "material"


def _is_middle(verb: Token, tokens: Sequence[Token], subject: Token | None, sets: dict[str, frozenset[str]]) -> bool:
    """Lexical or reflexive "se" ("se rinde", "se convierte"): nobody is being hidden."""
    if verb.lemma.casefold() in sets["pronominal_verbs"]:
        return True
    if verb.i + 1 < len(tokens) and tokens[verb.i + 1].norm in sets["lexical_se"]:
        return True
    return subject is not None and (subject.pos == "PRON" and subject.norm not in sets["relative_pronouns"] or bool(actor_kind(subject, sets)))


def _bracket_chain(token: Token, tokens: Sequence[Token], label: str, sets: dict[str, frozenset[str]]) -> list[Token]:
    """Auxiliaries and modals that govern a verb, nearest first, where the parser makes them its head."""
    chain: list[Token] = []
    node = token
    while node.dep == label and node.head != node.i and tokens[node.head].lemma.casefold() in sets["auxiliary_verbs"]:
        node = tokens[node.head]
        if node in chain:
            break
        chain.append(node)
    return chain


def _is_existential(lemma: str, kids: Sequence[Token], constructions: Mapping[str, Sequence[str]]) -> bool:
    """Verbs that present something only with a given pronoun: "il y a", "c'è", "hi ha", "es gibt"."""
    forms = constructions.get(lemma)
    return bool(forms) and any(
        k.norm.replace("’", "'") in forms and (k.dep.startswith("expl") or k.dep in {"ep", "obj", "sb"}) for k in kids
    )


def clauses(annotated: AnnotatedText) -> list[Clause]:
    """Predicates with their participants, voice, person and modality."""
    if "clauses" not in annotated.cache:
        annotated.cache["clauses"] = _clauses(annotated)
    return annotated.cache["clauses"]


def _clauses(annotated: AnnotatedText) -> list[Clause]:
    if not annotated.parsed:
        return []
    tokens, language = annotated.tokens, annotated.language
    children = children_of(tokens)
    sets = word_sets(language)
    data = lexicon(language) or {}
    obligation = data.get("impersonal_obligation")
    # German (TIGER labels): the auxiliary is the head and the lexical verb hangs from it.
    bracket = data.get("verbal_bracket", "")
    subject_labels = frozenset(data.get("subject_labels", ())) or SUBJECT
    constructions = data.get("existential_constructions", {})
    enclitics = tuple(data.get("enclitic_se", ()))
    result: list[Clause] = []
    for token in tokens:
        kids = [tokens[i] for i in children[token.i]]
        copula = next((k for k in kids if k.dep == "cop"), None)
        is_verb = token.pos == "VERB" or (token.pos == "AUX" and token.dep not in {"aux", "cop", "auxpass", "aux:pass"})
        participle = "VerbForm=Part" in token.morph
        chain = _bracket_chain(token, tokens, bracket, sets) if bracket else []
        if bracket:
            if token.lemma.casefold() in sets["auxiliary_verbs"] and any(
                k.dep == bracket and k.pos in {"VERB", "AUX"} for k in kids
            ):
                continue  # The lexical verb below carries the clause.
            for above in chain:
                kids += [tokens[i] for i in children[above.i] if i != token.i and tokens[i] not in chain]
        ser = next(
            (k for k in kids if k.pos == "AUX" and k.lemma in sets["passive_auxiliaries"]),
            None,
        )
        if participle and chain and chain[0].lemma in sets["passive_auxiliaries"]:
            ser = chain[0]
        if not (is_verb or copula is not None or (participle and ser is not None)):
            continue
        # A bare participle that modifies a noun is not a clause of its own.
        if participle and token.dep in {"amod", "acl"} and ser is None and copula is None:
            continue
        aux = [k for k in kids if k.pos == "AUX" and k is not copula] + chain
        finite = next(
            (t for t in [*aux, *([copula] if copula else []), token] if "VerbForm=Fin" in t.morph or t.feature("Mood")),
            None,
        )
        subject = next((k for k in kids if k.dep in subject_labels and not k.dep.startswith("expl")), None)
        if subject is None and token.dep in _CONJUNCT:
            # Coordinated predicates share the first subject.
            head = tokens[token.head]
            if token.feature("Person") in {"", head.feature("Person")}:
                subject = next((tokens[i] for i in children[head.i] if tokens[i].dep in subject_labels), None)
        se = next((k for k in kids if k.dep.strip() in SE_PASSIVE), None)
        if se is None and sets["se_clitics"] and (finite or token).feature("Person") not in {"1", "2"}:
            se = next((
                k for k in kids
                if k.pos == "PRON" and k.norm.replace("’", "'") in sets["se_clitics"] and k.dep in sets["se_clitic_labels"]
            ), None)
        if se is None and enclitics and token.norm.endswith(enclitics):
            se = token  # "aprovou-se": the pronoun is written on the verb
        middle = se is not None and _is_middle(token, tokens, subject, sets)
        if middle:
            se = None
        passive_label = any(k.dep in {"auxpass", "aux:pass"} for k in kids) or (
            subject is not None and subject.dep in PASSIVE_SUBJECT
        ) or (bool(chain) and ser is chain[0])
        passive = se is None and (passive_label or (participle and ser is not None and copula is not ser))
        if not passive and participle and copula is not None and copula is ser and token.pos == "VERB":
            passive = True
        if passive and token.lemma.casefold() in sets["never_passive"]:
            passive = False  # "sont partis": a compound tense the parser read as passive
        agent = None
        if passive or se is not None:
            for kid in kids:
                markers = {tokens[i].norm for i in children[kid.i] if tokens[i].pos == "ADP"}
                if kid.dep in AGENT or (
                    kid.dep in OBLIQUE and markers & sets["agent_marker"]
                    and (kid.pos in {"PROPN", "PRON"} or actor_kind(kid, sets))
                ):
                    agent = kid
                    if kid.pos == "ADP":
                        agent = next((tokens[i] for i in children[kid.i] if tokens[i].pos in {"NOUN", "PROPN", "PRON"}), kid)
                    break
        objects = tuple(k.i for k in kids if k.dep in OBJECT and k is not se and (agent is None or k.i != agent.i))
        lemma = token.lemma.casefold()
        if obligation and lemma == obligation[0] and token.i + 1 < len(tokens) and tokens[token.i + 1].norm == obligation[1]:
            voice = "impersonal"  # "hay que": an obligation with no one obliged
        elif lemma in sets["impersonal_verbs"]:
            voice = "impersonal"  # "il faut", "bisogna", "cal"
        elif (
            lemma in sets["existential_verbs"] and token.dep != "aux"
            or any(k.dep == "expl" and k.norm in sets["expletives"] for k in kids)
            or _is_existential(lemma, kids, constructions)
        ):
            voice = "existential"
        elif passive:
            voice = "passive" if agent is not None else "passive_no_agent"
        elif se is not None:
            voice = "impersonal" if se.dep.strip() == "expl:impers" or subject is None and not objects else "se_passive"
        elif subject is not None and subject.norm in sets["impersonal_subjects"]:
            voice = "impersonal"  # "on", "man", "hom"
        elif middle:
            voice = "middle"
        elif copula is not None or any(k.dep in sets["predicative_labels"] for k in kids):
            voice = "copular"
        else:
            voice = "active"
        source = finite or token
        person = source.feature("Person") or (subject.feature("Person") if subject else "")
        number = source.feature("Number") or (subject.feature("Number") if subject else "")
        if subject is not None and subject.norm in sets["we"]:
            person, number = "1", "Plur"
        modal = next(
            (k.lemma for k in [*kids, *chain] if (k.pos == "AUX" or k in chain) and k.lemma in sets["modal_verbs"]),
            "",
        )
        negated = any(
            k.feature("Polarity") == "Neg" or k.dep in {"neg", "ng"} or k.norm in sets["negation_particles"] for k in kids
        )
        result.append(
            Clause(
                token.i, token.sentence, lemma, voice, _process_type(lemma, sets, copula is not None and not passive),
                person, number, source.feature("Tense"), source.feature("Mood"), negated, modal,
                subject.i if subject else None, objects, agent.i if agent else None, finite is not None,
            )
        )
    return result


# --------------------------------------------------------------------------- #
# Marks
# --------------------------------------------------------------------------- #


def _mark(annotated: AnnotatedText, layer: str, kind: str, first: int, last: int, strength: str = "", note: str = "") -> Mark:
    tokens = annotated.tokens
    return Mark(layer, kind, tokens[first].start, tokens[last - 1].end, first, last, tokens[first].sentence, strength, note)


def discourse_marks(annotated: AnnotatedText, layers: Iterable[str] | None = None) -> list[Mark]:
    """All located forms, in text order, each with the layer and type that produced it."""
    if layers is None:
        if "marks" not in annotated.cache:
            annotated.cache["marks"] = _discourse_marks(annotated, None)
        return annotated.cache["marks"]
    return _discourse_marks(annotated, layers)


def _discourse_marks(annotated: AnnotatedText, layers: Iterable[str] | None) -> list[Mark]:
    wanted = set(layers) if layers is not None else set(LAYERS)
    tokens = annotated.tokens
    # The longest rule of a layer wins; a shorter one inside it adds nothing.
    located: dict[str, list[tuple[int, int, int, str, str]]] = defaultdict(list)
    for order, (layer, kind, strength, query) in enumerate(_compiled(annotated.language)):
        if layer in wanted:
            for first, last in query.find(tokens, annotated.sentences, annotated.index):
                located[layer].append((first - last, order, first, kind, strength))
    marks: list[Mark] = []
    for layer, matches in located.items():
        taken: set[int] = set()
        for negative_length, _, first, kind, strength in sorted(matches):
            last = first - negative_length
            if taken.isdisjoint(range(first, last)):
                taken.update(range(first, last))
                marks.append(_mark(annotated, layer, kind, first, last, strength))
    sets = word_sets(annotated.language)
    if annotated.parsed:
        found = clauses(annotated)
        if "agency" in wanted:
            for clause in found:
                if clause.voice in {"passive", "passive_no_agent", "se_passive", "impersonal", "existential"}:
                    marks.append(_mark(annotated, "agency", clause.voice, clause.predicate, clause.predicate + 1))
            marks.extend(_nominalizations(annotated, sets))
        if "person" in wanted:
            for clause in found:
                if clause.finite and clause.person == "1":
                    kind = "we" if clause.number == "Plur" else "i"
                    marks.append(_mark(annotated, "person", kind, clause.predicate, clause.predicate + 1))
                elif clause.finite and clause.person == "2":
                    marks.append(_mark(annotated, "person", "you", clause.predicate, clause.predicate + 1))
        if "actors" in wanted:
            for token in tokens:
                kind = actor_kind(token, sets)
                if kind:
                    marks.append(_mark(annotated, "actors", kind, token.i, token.i + 1))
    if "person" in wanted:
        for token in tokens:
            if token.norm in sets["we"]:
                marks.append(_mark(annotated, "person", "we", token.i, token.i + 1))
            elif token.norm in sets["they"] and token.pos == "PRON":
                marks.append(_mark(annotated, "person", "they", token.i, token.i + 1))
    if "polarity" in wanted:
        for token in tokens:
            if token.feature("Polarity") == "Neg" or token.dep == "neg" or token.norm in sets["negators"]:
                marks.append(_mark(annotated, "polarity", "negation", token.i, token.i + 1))
    if "evidentiality" in wanted and annotated.parsed:
        complements = frozenset((lexicon(annotated.language) or {}).get("reporting_complements", _REPORTING_COMPLEMENTS))
        for token in tokens:
            if token.pos == "VERB" and token.lemma.casefold() in sets["reporting"] and any(
                t.head == token.i and t.dep in complements for t in tokens[token.i : token.i + 40]
            ):
                marks.append(_mark(annotated, "evidentiality", "reporting_verb", token.i, token.i + 1))
    marks.sort(key=lambda mark: (mark.start, mark.end, mark.layer))
    return marks


def _nominalizations(annotated: AnnotatedText, sets: dict[str, frozenset[str]]) -> list[Mark]:
    """Deverbal process nouns by suffix; a stated agent (de/por + actor) is noted."""
    data = lexicon(annotated.language)
    if data is None:
        return []
    suffixes = tuple(s for s in data["nominalization_suffixes"] if s not in {"idad", "idades", "ity", "ities", "ism", "isms"})
    extra = frozenset(data.get("nominalization_extra", ()))
    result = []
    for token in annotated.tokens:
        lemma = token.lemma.casefold()
        if token.pos != "NOUN" or lemma in sets["nominal_exclude"]:
            continue
        if lemma not in extra and not (
            len(token.norm) >= 7 and token.norm.endswith(suffixes) and _has_verb(lemma, annotated.language)
        ):
            continue
        result.append(_mark(annotated, "agency", "nominalization", token.i, token.i + 1))
    return result


@lru_cache(maxsize=20_000)
def _has_verb(noun: str, language: str) -> bool:
    """Spanish: the noun must come from a verb in use ("estancamiento", not "condición")."""
    if language != "es":
        return True
    if noun.endswith("ción"):
        stem = noun[:-4]
        verbs = [f"{stem}r"] + ([f"{stem[:-1]}er"] if stem.endswith("i") else [])
    elif noun.endswith("miento"):
        stem = noun[:-6]
        verbs = [f"{stem}r"] + ([f"{stem[:-1]}er", f"{stem[:-2]}er"] if stem.endswith("i") else [])
    else:
        return False
    return any(verb.endswith(("ar", "er", "ir")) and zipf(verb, "es") >= 1.5 for verb in verbs)


@lru_cache(maxsize=1)
def light_words() -> frozenset[str]:
    """Verbs and fillers that pass a content-word filter but say little on their own."""
    folder = resources.files("discourselens.linguistics").joinpath("lexicons")
    return frozenset(word for item in folder.iterdir() if item.name.endswith(".json")
                     for word in (lexicon(item.name[:-5]) or {}).get("light_words", ()))


def actor_kind(token: Token, sets: dict[str, frozenset[str]]) -> str:
    if token.ent in {"PER", "PERSON"}:
        return "named_person"
    if token.pos == "PROPN" and token.ent == "ORG":
        return "named_organisation"
    if token.pos in {"NOUN", "PROPN"}:
        lemma = token.lemma.casefold()
        for kind in ("institution", "collective", "category"):
            if lemma in sets.get(f"human:{kind}", ()):
                return kind
    return ""


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #

_ROLE_ORDER = ("agent", "affected", "carrier", "senser", "sayer", "passive_agent", "other")


def actor_roles(
    annotated: Sequence[AnnotatedText], actors: Mapping[str, Sequence[str]] | None = None
) -> list[dict[str, Any]]:
    """Grammatical roles of social actors, counted over every clause.

    ``actors`` maps a label to the lemmas or simple queries that name it. Without it,
    nouns for people, groups and institutions are counted one by one.
    """
    roles: dict[str, Counter[str]] = defaultdict(Counter)
    mentions: Counter[str] = Counter()
    verbs: dict[str, Counter[str]] = defaultdict(Counter)
    modifiers: dict[str, Counter[str]] = defaultdict(Counter)
    documents: dict[str, set[str]] = defaultdict(set)
    compiled = (
        {label: [name_query(q) for q in queries] for label, queries in actors.items()}
        if actors else None
    )
    for text in annotated:
        sets = word_sets(text.language)
        label_of: dict[int, str] = {}
        if compiled is not None:
            for label, queries in compiled.items():
                for query in queries:
                    for first, last in query.find(text.tokens, text.sentences, text.index):
                        head = _phrase_head(text.tokens, first, last)
                        label_of.setdefault(head, label)
        else:
            for token in text.tokens:
                if actor_kind(token, sets):
                    label_of[token.i] = token.lemma.casefold() if token.pos != "PROPN" else token.text
        for index, label in label_of.items():
            mentions[label] += 1
            documents[label].add(text.revision_id or text.name)
        for token in text.tokens:
            if token.dep in {"amod", "nk"} and token.head in label_of and token.pos == "ADJ":
                modifiers[label_of[token.head]][token.lemma.casefold()] += 1
        for clause in clauses(text):
            process = clause.process
            if clause.subject is not None:
                role = (
                    "affected" if clause.voice in {"passive", "passive_no_agent", "se_passive"}
                    else {"relational": "carrier", "mental": "senser", "verbal": "sayer"}.get(process, "agent")
                )
                for index in _with_conjuncts(text.tokens, clause.subject):
                    if index in label_of:
                        roles[label_of[index]][role] += 1
                        verbs[label_of[index]][f"{'no ' if clause.negated else ''}{clause.lemma}"] += 1
            for item in clause.objects:
                for index in _with_conjuncts(text.tokens, item):
                    if index in label_of:
                        roles[label_of[index]]["affected"] += 1
                        verbs[label_of[index]][f"→ {clause.lemma}"] += 1
            if clause.agent is not None and clause.agent in label_of:
                roles[label_of[clause.agent]]["passive_agent"] += 1
    rows = []
    for label, total in mentions.most_common():
        counts = roles[label]
        assigned = sum(counts.values())
        active = counts["agent"] + counts["sayer"] + counts["senser"] + counts["passive_agent"]
        rows.append(
            {
                "actor": label, "mentions": total, "documents": len(documents[label]),
                "roles": {role: counts[role] for role in _ROLE_ORDER if counts[role]} | {"other": max(0, total - assigned)},
                "active": active, "affected": counts["affected"],
                "activation": round(active / (active + counts["affected"]), 3) if active + counts["affected"] else None,
                "verbs": verbs[label].most_common(10), "modifiers": modifiers[label].most_common(8),
            }
        )
    return rows


def name_query(name: str) -> TokenQuery:
    """A plain word stands for all its forms; anything else is already a search."""
    return compile_query(name if name.startswith(("@", "[")) or any(c in name for c in " */") else f"@{name}|{name}")


def _phrase_head(tokens: Sequence[Token], first: int, last: int) -> int:
    for token in tokens[first:last]:
        if token.pos in {"NOUN", "PROPN", "PRON"} and not first <= token.head < last or token.head == token.i:
            return token.i
    return first


def _with_conjuncts(tokens: Sequence[Token], index: int) -> list[int]:
    result = [index]
    for token in tokens[index + 1 : index + 40]:
        if token.sentence != tokens[index].sentence:
            break
        if token.dep in _CONJUNCT and token.head in result:
            result.append(token.i)
    return result


def grammar_profile(annotated: Sequence[AnnotatedText]) -> dict[str, Any]:
    """Counts of voice, process, person, tense and marks, with their denominators."""
    voices: Counter[str] = Counter()
    processes: Counter[str] = Counter()
    persons: Counter[str] = Counter()
    tenses: Counter[str] = Counter()
    layer_types: dict[str, Counter[str]] = defaultdict(Counter)
    strengths: Counter[str] = Counter()
    total_clauses = finite = negated = words = sentences = 0
    for text in annotated:
        words += len(text.words)
        sentences += len(text.sentences)
        for clause in clauses(text):
            total_clauses += 1
            voices[clause.voice] += 1
            processes[clause.process] += 1
            negated += clause.negated
            if clause.finite:
                finite += 1
                if clause.person:
                    persons[f"{clause.person}{'pl' if clause.number == 'Plur' else 'sg'}"] += 1
                tenses["/".join(p for p in (clause.mood, clause.tense) if p) or "?"] += 1
        for mark in discourse_marks(text):
            layer_types[mark.layer][mark.type] += 1
            if mark.layer == "modality" and mark.strength:
                strengths[mark.strength] += 1
    return {
        "words": words, "sentences": sentences, "clauses": total_clauses, "finite_clauses": finite,
        "negated_clauses": negated, "voice": dict(voices.most_common()), "process": dict(processes.most_common()),
        "person": dict(persons.most_common()), "tense": dict(tenses.most_common()),
        "layers": {layer: dict(layer_types[layer].most_common()) for layer in LAYERS if layer_types[layer]},
        "modality_strength": dict(strengths),
        "parsed": all(text.parsed for text in annotated), "languages": sorted({t.language for t in annotated}),
        "models": sorted({t.model for t in annotated if t.model}),
    }
