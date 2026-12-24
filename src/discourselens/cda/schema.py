"""Closed codes and the shape of what an analyst (model or person) hands in."""

from __future__ import annotations

from collections.abc import Collection
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

# Labels live in locales/<language>/codes.json under the same names.
VOICES = ("author", "endorsed", "quoted", "denied", "hypothetical", "unclear")
ACTS = ("assertion", "accusation", "promise", "demand", "warning", "praise", "question", "justification", "definition", "narration", "proposal", "recommendation")
CATEGORIES = ("identity", "activities", "goals", "norms_values", "group_relations", "resources", "none")
SIDES = ("us", "them", "third", "unclear")
ROLES = ("agent", "affected", "beneficiary", "experiencer", "speaker", "topic", "hidden")
# The first four moves set the sides apart; the others bring them closer.
SQUARE = ("us_good", "them_bad", "us_bad_mitigated", "them_good_mitigated", "us_bad", "them_good", "us_good_mitigated", "them_bad_mitigated", "none")
IMPLICIT = ("presupposition", "implication", "implicature")
DEVICES = ("actor_description", "categorization", "lexicalization", "agent_omission", "nominalization", "generalization", "vagueness", "detail", "disclaimer", "euphemism", "hyperbole", "metaphor", "metonymy", "irony", "repetition", "rhetorical_question", "number_game", "evidentiality", "authority", "consensus", "comparison", "contrast", "counterfactual", "example", "victimization", "dramatization", "national_glorification", "deixis", "modality", "norm", "empathy", "burden", "legitimation", "delegitimation", "interdiscursivity", "word_order")
TOPOI = ("danger", "usefulness", "uselessness", "burden", "finance", "numbers", "reality", "law", "history", "justice", "responsibility", "humanitarianism", "culture", "abuse", "authority", "definition", "people", "urgency")
LEVELS = ("macrostructure", "superstructure", "lexicon", "syntax", "semantics", "rhetoric", "argumentation", "pragmatics", "actors")
STRENGTHS = ("central", "secondary", "underdetermined")
RELATIONS = ("reinforces", "tension", "subordinates", "legitimates")
BASIS = ("text", "researcher", "source", "background")
POWER = ("less", "equal", "more", "unclear")
ANSWERS = ("yes", "no", "unclear")
ORIENTATIONS = ("supports", "resists", "solidarity", "accountability", "equals", "unclear")
KNOWLEDGE = ("known", "group", "disputed", "false", "new", "unclear")
RULES = ("delete", "generalize", "construct")
PARTS = ("headline", "lead", "conclusion")


def _clean(value: object) -> object:
    return " ".join(value.split()) if isinstance(value, str) else value


Text = Annotated[str, BeforeValidator(_clean)]


def _key(value: object) -> str:
    return str(value or "").strip().casefold().replace(" ", "_").replace("-", "_")


def _code(options: Collection[str], default: str):
    """Accept the code whatever its case; an unknown one becomes the neutral value."""

    def normalise(value: object) -> str:
        key = _key(value)
        return key if key in options else default

    return BeforeValidator(normalise)


class Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Actor(Model):
    name: Text = Field(min_length=1, max_length=120)
    side: Annotated[str, _code(SIDES, "unclear")] = "unclear"
    role: Annotated[str, _code(ROLES, "topic")] = "topic"
    evaluation: Annotated[int, BeforeValidator(lambda v: max(-2, min(2, round(float(v or 0)))))] = 0


class Implicit(Model):
    content: Text = Field(min_length=3)
    trigger: Text = ""
    kind: Annotated[str, _code(IMPLICIT, "implication")] = "implication"


class Device(Model):
    code: Annotated[str, _code(DEVICES, "")]
    form: Text = ""
    function: Text = ""


class Topos(Model):
    name: Annotated[str, _code(TOPOI, "")]
    data: Text = ""
    warrant: Text = ""
    conclusion: Text = ""


class Proposition(Model):
    quote: Text = Field(min_length=3)
    proposition: Text = Field(min_length=5)
    voice: Annotated[str, _code(VOICES, "unclear")] = "unclear"  # never the author's for want of an answer
    act: Annotated[str, _code(ACTS, "assertion")] = "assertion"
    actors: list[Actor] = Field(default_factory=list)
    category: Annotated[str, _code(CATEGORIES, "none")] = "none"
    square: Annotated[str, _code(SQUARE, "none")] = "none"
    issue: Text = ""
    stance: Text = ""
    implicit: list[Implicit] = Field(default_factory=list)
    devices: list[Device] = Field(default_factory=list)
    topos: Topos | None = None
    alternative: Text = ""
    salience: Annotated[int, BeforeValidator(lambda v: max(1, min(3, round(float(v or 1)))))] = 1
    replaced: list[str] = Field(default_factory=list)  # codes that were missing or unknown: a neutral value stands in their place

    @model_validator(mode="before")
    @classmethod
    def _note_replaced(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        actors = [a for a in value["actors"] if isinstance(a, dict)] if isinstance(value.get("actors"), list) else []
        return value | {"replaced": [
            *(k for k, codes in (("voice", VOICES), ("act", ACTS), ("category", CATEGORIES), ("square", SQUARE)) if _key(value.get(k)) not in codes),
            *(k for a in actors for k, codes in (("side", SIDES), ("role", ROLES)) if _key(a.get(k)) not in codes),
            *("evaluation" for a in actors if a.get("evaluation") is None)]}


class SegmentCoding(Model):
    macro: Text = ""
    function: Text = ""
    propositions: list[Proposition] = Field(default_factory=list)


class ContextField(Model):
    value: Text = ""
    basis: Annotated[str, _code(BASIS, "background")] = "background"
    evidence: Text = ""


class ContextParticipant(Model):
    who: Text
    roles: Text = ""
    relation: Text = ""
    basis: Annotated[str, _code(BASIS, "background")] = "background"


class PowerRelation(Model):
    who: Text
    power: Annotated[str, _code(POWER, "unclear")] = "unclear"  # beside the speaker, here and now
    answers: Annotated[str, _code(ANSWERS, "unclear")] = "unclear"  # in the same place
    basis: Annotated[str, _code(BASIS, "background")] = "background"
    evidence: Text = ""


class Power(Model):
    """A relation outside the text: without it, a harsh text against the weak and one against the strong look alike."""

    speaker: ContextField = Field(default_factory=ContextField)
    groups: list[PowerRelation] = Field(default_factory=list)
    stake: ContextField = Field(default_factory=ContextField)
    norm: ContextField = Field(default_factory=ContextField)
    orientation: Annotated[str, _code(ORIENTATIONS, "unclear")] = "unclear"
    why: Text = ""


class ContextModel(Model):
    genre: ContextField
    date: ContextField
    place: ContextField
    occasion: ContextField
    action: ContextField
    speaker: ContextParticipant
    recipients: list[ContextParticipant] = Field(default_factory=list)
    goals: list[ContextField] = Field(default_factory=list)
    shared_knowledge: list[ContextField] = Field(default_factory=list)
    sociopolitical: list[ContextField] = Field(default_factory=list)
    power: Power = Field(default_factory=Power)
    trajectory: ContextField | None = None
    intertexts: list[ContextField] = Field(default_factory=list)
    unknown: list[Text] = Field(default_factory=list)


class ActorGroup(Model):
    label: Text = Field(min_length=1)
    members: list[Text] = Field(default_factory=list)
    side: Annotated[str, _code(SIDES, "unclear")] = "unclear"
    why: Text = ""
    queries: list[Text] = Field(default_factory=list)


class IssueGroup(Model):
    label: Text = Field(min_length=1)
    members: list[Text] = Field(default_factory=list)


class Consolidation(Model):
    actors: list[ActorGroup]
    issues: list[IssueGroup] = Field(default_factory=list)


class Assumed(Model):
    """Something a finding needs the text to take for granted, and how settled it is outside the text."""

    content: Text
    status: Annotated[str, _code(KNOWLEDGE, "unclear")] = "unclear"
    who: Text = ""  # who disputes it or shows it to be false
    basis: Annotated[str, _code(BASIS, "background")] = "background"
    evidence: Text = ""


class Finding(Model):
    title: Text = Field(min_length=3)
    level: Annotated[str, _code(LEVELS, "semantics")] = "semantics"
    claim: Text = Field(min_length=20)
    evidence: list[Text]
    form: Text = ""
    relation: Text = ""  # with which other form of the text it works
    model: Text = ""  # what it invites readers to picture, take as known or think
    society: Text = ""  # which group gains or loses, and where
    knowledge: list[Assumed] = Field(default_factory=list)
    alternative: Text = ""
    comparison: Text = ""
    rival: Text = ""
    counterevidence: list[Text] = Field(default_factory=list)


class Derivation(Model):
    """One step from the propositions to the global idea, so that another reader can follow it or leave it."""

    evidence: list[Text]
    rule: Annotated[str, _code(RULES, "generalize")] = "generalize"
    result: Text = ""


class Placed(Model):
    part: Annotated[str, _code(PARTS, "conclusion")]
    content: Text
    evidence: list[Text] = Field(default_factory=list)


class Findings(Model):
    macroproposition: Text = Field(min_length=10)
    derivation: list[Derivation] = Field(default_factory=list)
    positions: list[Placed] = Field(default_factory=list)
    topics: list[Text] = Field(default_factory=list)
    findings: list[Finding]


class SchemaSlot(Model):
    category: Annotated[str, _code(CATEGORIES, "none")]
    content: Text
    evidence: list[Text] = Field(default_factory=list)


class SquareCell(Model):
    cell: Annotated[str, _code(SQUARE, "none")]
    content: Text
    means: Text = ""
    evidence: list[Text] = Field(default_factory=list)


class Attitude(Model):
    issue: Text
    content: Text
    orientation: Annotated[str, _code(ORIENTATIONS, "unclear")] = "unclear"
    evidence: list[Text] = Field(default_factory=list)


class Ideology(Model):
    name: Text
    definition: Text = ""
    group: Text = ""  # who shares it
    attitudes: list[Text] = Field(default_factory=list)  # issues of the attitudes of this text that support it
    outside: Annotated[ContextField | None, BeforeValidator(lambda v: None if isinstance(v, dict) and not v.get("value") else v)] = None  # what else is known of that group
    beliefs: list[Text] = Field(default_factory=list)
    evidence: list[Text] = Field(default_factory=list)
    strength: Annotated[str, _code(STRENGTHS, "underdetermined")] = "underdetermined"
    rival: Text = ""
    counterevidence: list[Text] = Field(default_factory=list)


class Link(Model):
    source: Text
    target: Text
    relation: Annotated[str, _code(RELATIONS, "reinforces")] = "reinforces"
    how: Text = ""
    evidence: list[Text] = Field(default_factory=list)


class NotIdeology(Model):
    name: Text
    status: Text = ""
    evidence: list[Text] = Field(default_factory=list)


class Argument(Model):
    claim: Text
    circumstances: Text = ""
    goal: Text = ""
    value: Text = ""
    means: Text = ""
    warrant: Text = ""
    topos: Annotated[str, _code(TOPOI, "")] = ""
    weak_point: Text = ""
    orientation: Annotated[str, _code(ORIENTATIONS, "unclear")] = "unclear"
    evidence: list[Text] = Field(default_factory=list)


class IdeologyModel(Model):
    schema_slots: list[SchemaSlot] = Field(alias="schema")
    square: list[SquareCell]
    attitudes: list[Attitude]
    ideologies: list[Ideology]
    configuration: list[Link] = Field(default_factory=list)
    not_ideologies: list[NotIdeology] = Field(default_factory=list)
    arguments: list[Argument] = Field(default_factory=list)
    no_ideology: Text = ""  # why none can be established


class Silence(Model):
    expected: Text
    basis: Text = ""
    queries: list[Text] = Field(default_factory=list)
    consequence: Text = ""


class Unexpected(Model):
    observation: Text
    why: Text = ""
    evidence: list[Text] = Field(default_factory=list)


class Silences(Model):
    silences: list[Silence] = Field(default_factory=list)
    unexpected: list[Unexpected] = Field(default_factory=list)


class Verdict(Model):
    id: Text
    verdict: Annotated[str, _code(("keep", "revise", "drop"), "keep")]
    objection: Text = ""
    revised: Text = ""
    counterevidence: list[Text] = Field(default_factory=list)


class Challenge(Model):
    verdicts: list[Verdict]


class Manipulation(Model):
    """A judgement about a situation, not a device: who, over whom, in whose interest and in which event."""

    speaker: Text = ""
    recipients: Text = ""
    interests: Text = ""
    event: Text = ""
    defence: Text = ""  # what readers would need to know to resist
    evidence: list[Text] = Field(default_factory=list)


class Section(Model):
    text: str = Field(min_length=200)
    manipulation: Manipulation | None = None


class HypothesisTest(Model):
    verdict: Literal["supported", "partly", "contradicted", "undecidable"] = "undecidable"
    text: str  # keeps its paragraphs, unlike the short fields
    evidence: list[Text] = Field(default_factory=list)
