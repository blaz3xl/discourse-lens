"""The lexicons of the other languages: structure, codes and what they find in real sentences."""

import json
from pathlib import Path

import pytest

from discourselens.linguistics.annotate import annotate_text, available_model
from discourselens.linguistics.grammar import actor_roles, clauses, discourse_marks, grammar_profile
from discourselens.linguistics.query import compile_query

SOURCE = Path(__file__).resolve().parents[1] / "src" / "discourselens"
LEXICONS = SOURCE / "linguistics" / "lexicons"
NEW = ("ca", "pt", "fr", "it", "de")
# Keys that only some grammars need; grammar.py reads an absent one as empty.
EXTRA_KEYS = {
    "impersonal_verbs",  # "il faut", "bisogna", "cal"
    "impersonal_subjects",  # "on", "man", "hom"
    "existential_constructions",  # "il y a", "c'è", "hi ha", "es gibt"
    "se_clitics",  # reflexive pronoun that the parser does not label as passive or impersonal
    "se_clitic_labels",
    "enclitic_se",  # "vive-se"
    "negation_particles",  # negators the model leaves without Polarity=Neg
    "verbal_bracket",  # German: the auxiliary heads the clause
    "auxiliary_verbs",
    "subject_labels",
    "predicative_labels",
    "reporting_complements",
    "never_passive",  # verbs whose compound tense with "be" is no passive ("sont partis")
}


def _load(language):
    return json.loads((LEXICONS / f"{language}.json").read_text("utf-8"))


SPANISH = _load("es")
CODES = json.loads((SOURCE / "locales" / "es" / "codes.json").read_text("utf-8"))


@pytest.mark.parametrize("language", NEW)
def test_structure_patterns_and_codes(language):
    data = _load(language)
    assert data["language"] == language
    assert set(SPANISH) <= set(data)
    assert set(data) - set(SPANISH) <= EXTRA_KEYS
    assert set(data["layers"]) == set(SPANISH["layers"])
    assert set(data["processes"]) == set(SPANISH["processes"])
    assert set(data["human_nouns"]) == set(SPANISH["human_nouns"])
    total = 0
    for layer, entries in data["layers"].items():
        assert layer in CODES["layers"]
        assert len({(e["q"], e["t"]) for e in entries}) == len(entries), layer
        total += len(entries)
        for entry in entries:
            compile_query(entry["q"])
            assert entry["t"] in CODES["marks"], entry
            assert set(entry) <= {"q", "t", "s"}, entry
    assert total >= 450


# (sentence, voices that must be there, marks that must be there)
CASES = {
    "fr": [
        ("La loi a été adoptée par le Parlement.",
         {"passive"}, {"agency:passive"}),
        ("Les immigrés ont été expulsés.",
         {"passive_no_agent"}, {"agency:passive_no_agent"}),
        ("On a approuvé la réforme.",
         {"impersonal"}, {"agency:impersonal"}),
        ("Il faut agir maintenant.",
         {"impersonal"}, {"modality:obligation"}),
        ("Il y a beaucoup de problèmes dans le quartier.",
         {"existential"}, {"agency:existential"}),
        ("Je ne suis pas raciste, mais il faut de l'ordre.",
         set(), {"disclaimer:apparent_denial", "polarity:negation"}),
        ("La vague d'immigrés a submergé nos villes.",
         {"active"}, {"metaphor:nature", "person:we"}),
        ("Le gouvernement va peut-être arrêter de mentir.",
         set(), {"modality:possibility", "presupposition:change_of_state", "actors:institution"}),
        ("Selon les experts, la crise est évidemment très grave.",
         set(), {"evidentiality:reported", "modality:certainty", "intensification:booster", "evaluation:negative"}),
    ],
    "it": [
        ("La legge è stata approvata dal Parlamento.",
         {"passive"}, {"agency:passive"}),
        ("Gli immigrati sono stati espulsi.",
         {"passive_no_agent"}, {"agency:passive_no_agent"}),
        ("Si vive male in questo paese.",
         {"impersonal"}, {"agency:impersonal"}),
        ("Si affittano case in centro.",
         {"se_passive"}, {"agency:se_passive"}),
        ("Bisogna agire subito.",
         {"impersonal"}, {"modality:obligation"}),
        ("Ci sono molti problemi nel quartiere.",
         {"existential"}, {"agency:existential"}),
        ("Non sono razzista, ma dobbiamo difendere i nostri confini.",
         set(), {"disclaimer:apparent_denial", "metaphor:war", "polarity:negation", "person:we"}),
        ("Secondo gli esperti, forse la crisi è molto grave.",
         set(), {"evidentiality:reported", "modality:possibility", "intensification:booster", "evaluation:negative"}),
        ("Il governo ha smesso di ascoltare i cittadini.",
         {"active"}, {"presupposition:change_of_state", "actors:institution", "actors:category"}),
    ],
    "pt": [
        ("A lei foi aprovada pelo Parlamento.",
         {"passive"}, {"agency:passive"}),
        ("Os imigrantes foram deportados.",
         {"passive_no_agent"}, {"agency:passive_no_agent"}),
        ("Vive-se mal neste país.",
         {"impersonal"}, {"agency:impersonal"}),
        ("Há muitos problemas no bairro.",
         {"existential"}, {"agency:existential"}),
        ("É preciso agir agora.",
         set(), {"modality:obligation"}),
        ("Não sou racista, mas temos de proteger as nossas fronteiras.",
         set(), {"disclaimer:apparent_denial", "modality:obligation", "polarity:negation", "person:we"}),
        ("Segundo os especialistas, talvez a crise seja muito grave.",
         set(), {"evidentiality:reported", "modality:possibility", "intensification:booster", "evaluation:negative"}),
        ("O governo deixou de ouvir os cidadãos.",
         {"active"}, {"presupposition:change_of_state", "actors:institution", "actors:category"}),
        ("Uma onda de refugiados invade a cidade.",
         {"active"}, {"metaphor:nature", "metaphor:war"}),
    ],
    "ca": [
        ("La llei va ser aprovada pel Parlament.",
         {"passive"}, {"agency:passive"}),
        ("Els immigrants han estat expulsats.",
         {"passive_no_agent"}, {"agency:passive_no_agent"}),
        ("S'ha aprovat la reforma.",
         {"se_passive"}, {"agency:se_passive"}),
        ("Cal actuar ara.",
         {"impersonal"}, {"modality:obligation"}),
        ("Hi ha molts problemes al barri.",
         {"existential"}, {"agency:existential"}),
        ("Hom diu que la crisi no existeix.",
         {"impersonal"}, {"agency:impersonal", "polarity:negation"}),
        ("No sóc racista, però cal ordre.",
         set(), {"disclaimer:apparent_denial", "modality:obligation"}),
        ("Segons els experts, potser la crisi és molt greu.",
         set(), {"evidentiality:reported", "modality:possibility", "intensification:booster", "evaluation:negative"}),
        ("El govern ha deixat d'escoltar els ciutadans.",
         {"active"}, {"presupposition:change_of_state", "actors:institution", "actors:category"}),
    ],
    "de": [
        ("Das Gesetz wurde vom Parlament beschlossen.",
         {"passive"}, {"agency:passive"}),
        ("Die Einwanderer wurden abgeschoben.",
         {"passive_no_agent"}, {"agency:passive_no_agent"}),
        ("Man hat die Reform genehmigt.",
         {"impersonal"}, {"agency:impersonal"}),
        ("Es gibt viele Probleme im Viertel.",
         {"existential"}, {"agency:existential"}),
        ("Wir müssen unsere Familien schützen.",
         {"active"}, {"modality:obligation", "person:we"}),
        ("Ich bin kein Rassist, aber wir brauchen Ordnung.",
         set(), {"disclaimer:apparent_denial", "polarity:negation"}),
        ("Laut Experten ist die Krise vielleicht sehr gefährlich.",
         {"copular"}, {"evidentiality:reported", "modality:possibility", "intensification:booster", "evaluation:negative"}),
        ("Die Regierung hat aufgehört, den Bürgern zuzuhören.",
         {"active"}, {"presupposition:change_of_state", "actors:institution", "actors:category"}),
        ("Eine Welle von Flüchtlingen überschwemmt unsere Städte.",
         {"active"}, {"metaphor:nature", "person:we"}),
    ],
}

# Perfect and future tenses built with "be" or "become" are not passives.
NOT_PASSIVE = {
    "ca": "Els veïns han arribat tard.",
    "pt": "Os vizinhos tinham chegado tarde.",
    "fr": "Les voisins sont partis hier.",
    "it": "I vicini sono arrivati tardi.",
    "de": "Die Nachbarn werden morgen kommen.",
}


def _require(language):
    if available_model(language) is None:
        pytest.skip(f"no parser model installed for {language}")


@pytest.mark.parametrize(
    ("language", "sentence", "voices", "marks"),
    [(language, *case) for language, cases in CASES.items() for case in cases],
)
def test_sentences(language, sentence, voices, marks):
    _require(language)
    text = annotate_text(sentence, language=language)
    assert voices <= {clause.voice for clause in clauses(text)}
    assert marks <= {f"{mark.layer}:{mark.type}" for mark in discourse_marks(text)}


@pytest.mark.parametrize("language", NEW)
def test_profile_and_false_passives(language):
    _require(language)
    text = annotate_text(NOT_PASSIVE[language], language=language)
    assert not {"passive", "passive_no_agent"} & {clause.voice for clause in clauses(text)}
    everything = annotate_text(" ".join(case[0] for case in CASES[language]), language=language)
    assert grammar_profile([everything])["clauses"] > 0
    assert actor_roles([everything])
