"""Shapes requested from the analyst, written as compact JSON skeletons. A filled-in code would be copied: they list the options."""

from .schema import ACTS, CATEGORIES, IMPLICIT, ROLES, SIDES, SQUARE, VOICES

CONTEXT_ITEM = '{"value": "…", "basis": "text|researcher|source|background", "evidence": "…"}'

TEMPLATES: dict[str, str] = {
    "context": f"""{{
 "genre": {CONTEXT_ITEM}, "date": {CONTEXT_ITEM}, "place": {CONTEXT_ITEM}, "occasion": {CONTEXT_ITEM}, "action": {CONTEXT_ITEM},
 "speaker": {{"who": "…", "roles": "…", "relation": "…", "basis": "…"}},
 "recipients": [{{"who": "…", "roles": "…", "relation": "…", "basis": "…"}}],
 "goals": [{CONTEXT_ITEM}], "shared_knowledge": [{CONTEXT_ITEM}], "sociopolitical": [{CONTEXT_ITEM}],
 "trajectory": {CONTEXT_ITEM}, "intertexts": [{CONTEXT_ITEM}], "unknown": ["…"],
 "power": {{"speaker": {CONTEXT_ITEM},
  "groups": [{{"who": "…", "power": "less|equal|more|unclear", "answers": "yes|no|unclear", "basis": "researcher|source|background", "evidence": "…"}}],
  "stake": {CONTEXT_ITEM}, "norm": {CONTEXT_ITEM},
  "orientation": "supports|resists|solidarity|accountability|equals|unclear", "why": "…"}}
}}""",
    "coding": f"""{{
 "macro": "…", "function": "…",
 "propositions": [{{
  "quote": "…", "proposition": "…", "voice": "{'|'.join(VOICES)}", "act": "{'|'.join(ACTS)}",
  "actors": [{{"name": "…", "side": "{'|'.join(SIDES)}", "role": "{'|'.join(ROLES)}", "evaluation": "-2|-1|0|1|2"}}],
  "category": "{'|'.join(CATEGORIES)}", "square": "{'|'.join(SQUARE)}", "issue": "…", "stance": "…",
  "implicit": [{{"content": "…", "trigger": "…", "kind": "{'|'.join(IMPLICIT)}"}}],
  "devices": [{{"code": "…", "form": "…", "function": "…"}}],
  "topos": null | {{"name": "…", "data": "…", "warrant": "…", "conclusion": "…"}},
  "alternative": "…", "salience": "1|2|3"
 }}]
}}""",
    "consolidation": """{
 "actors": [{"label": "…", "members": ["…"], "side": "us|them|third|unclear", "why": "…", "queries": ["@…"]}],
 "issues": [{"label": "…", "members": ["…"]}]
}""",
    "findings": """{
 "macroproposition": "…", "derivation": [{"evidence": ["P1.1", "P2.3"], "rule": "delete|generalize|construct", "result": "…"}],
 "positions": [{"part": "headline|lead|conclusion", "content": "…", "evidence": ["P1.1"]}], "topics": ["…"],
 "findings": [{"title": "…", "level": "macrostructure|superstructure|actors|syntax|lexicon|semantics|argumentation|rhetoric|pragmatics", "claim": "…",
  "evidence": ["P1.2", "P9.4"], "form": "…", "relation": "… [P3.1] …", "model": "…", "society": "…",
  "knowledge": [{"content": "…", "status": "known|group|disputed|false|new|unclear", "who": "…", "basis": "researcher|source|background", "evidence": "…"}],
  "alternative": "…", "comparison": "…", "rival": "…", "counterevidence": []}]
}""",
    "ideology": """{
 "schema": [{"category": "identity", "content": "…", "evidence": ["P1.2"]}],
 "square": [{"cell": "us_good|them_bad|us_bad_mitigated|them_good_mitigated|us_bad|them_good|us_good_mitigated|them_bad_mitigated", "content": "…", "means": "…", "evidence": ["P1.2"]}],
 "attitudes": [{"issue": "…", "content": "…", "orientation": "supports|resists|solidarity|accountability|equals|unclear", "evidence": ["P1.2"]}],
 "ideologies": [{"name": "…", "definition": "…", "group": "…", "attitudes": ["issue"], "outside": {"value": "…", "basis": "researcher|source|background", "evidence": "…"},
  "beliefs": ["…"], "evidence": ["P1.2"], "strength": "central|secondary|underdetermined", "rival": "…", "counterevidence": []}],
 "configuration": [{"source": "…", "target": "…", "relation": "reinforces|tension|subordinates|legitimates", "how": "…", "evidence": ["P1.2"]}],
 "not_ideologies": [{"name": "…", "status": "…", "evidence": ["P1.2"]}],
 "arguments": [{"claim": "…", "circumstances": "…", "goal": "…", "value": "…", "means": "…", "warrant": "…", "topos": "danger", "weak_point": "…", "orientation": "unclear", "evidence": ["P1.2"]}],
 "no_ideology": ""
}""",
    "silences": """{
 "silences": [{"expected": "…", "basis": "…", "queries": ["@…", "…"], "consequence": "…"}],
 "unexpected": [{"observation": "…", "why": "…", "evidence": ["P1.2"]}]
}""",
    "challenge": """{
 "verdicts": [{"id": "F1", "verdict": "keep|revise|drop", "objection": "…", "revised": "…", "counterevidence": []}]
}""",
    "essay": """{
 "text": "…",
 "manipulation": null | {"speaker": "…", "recipients": "…", "interests": "…", "event": "…", "defence": "…", "evidence": ["P1.2"]}
}""",
    "hypothesis": '{"verdict": "supported|partly|contradicted|undecidable", "text": "…", "evidence": ["P1.2"]}',
}
