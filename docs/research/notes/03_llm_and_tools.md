# LLMs and tools for CDA/CDS: evidence, tool landscape, open resources, requirements, pipeline

Compiled 2026-12-22. Research only.

## 0. Method and limits
- No Web of Science or Scopus subscription. Searched OpenAlex (until its free daily quota ran out), Crossref, arXiv and web search. PubMed, ERIC, DOAJ, SciELO and Google Scholar were not queried directly. Not a systematic review.
- Journal indexing in Scopus/WoS was not checked; no indexing claim is made.
- DOIs in section 7 were resolved through doi.org content negotiation (Crossref/DataCite metadata: authors, year, title). Depth of reading is tagged per entry: [F] full text or large parts, [A] abstract or search excerpt, [M] metadata only (cited for existence or for a standard, well-known framework).
- Tool features rest on vendor pages and search-engine summaries of them, not on hands-on testing. "Valued / gap" judgements are my synthesis; I found no comparative user survey.
- Licences: check the file shipped with the exact version before bundling. This is not legal advice.

## 1. What the 2023-2026 evidence says

### 1.1 The "bad student" complaint has a name
- Antaki et al. list six ways of treating data that are not analysis: summary, side-taking, over- or isolated quotation, circular identification of discourses, false survey (generalising from extracts), and feature spotting [Ant03]. "Summarises and attaches labels" is the first and the last. Use the six as an automatic and human rubric for every output.
- Corpus discourse researchers warn that fluent LLM summaries invite ungrounded interpretation, smooth over variation, privilege dominant frames and ignore dispersion. Their three conditions: traceable data and operations, interpretation constrained by inspectable concordance evidence, and claims shown as distributed patterns. The LLM is an interaction layer; the platform computes [Kra26].

### 1.2 CDS and discourse scholars on generative AI
- Curry, Baker and Brookes replicated three studies with ChatGPT: keyword categorisation was reasonable but generic (words stripped of context); concordance analysis was poor, with false inferences and altered input; function-to-form work failed on direct vs indirect questions; repeatability was a problem [Cur23].
- Gillings, Kohn and Mautner (conceptual): CDS concerns are power and inequality, untraceable authorship and linguistic homogenisation towards the mainstream; on research use they report [Cur23]'s cautions (false inferences, misquoted data, non-replicability) alongside the more positive results of [Yu24] [Gil24].
- O'Regan and Ferri (theoretical, critical realist): AI cannot exercise judgemental rationality, so it cannot itself take the normative step that critique requires [ORF24].
- Against any GenAI use in reflexive qualitative work: a position signed by 419 researchers, including Braun and Clarke [Jow25]. Expect part of the audience to hold this view; make every AI step optional.
- Gao and Feng (Appraisal, Llama2-13b, 40,000 expressions): about 80% success on explicit and implicit attitudes, reported as comparable to proficient coders [Gao25].
- Cristiano and Giovannetti (van Dijk framework, 30 opinion articles, three expert raters): consensus accuracy 0.67-0.97; strong on macro/superstructure, weakest on euphemism and dehumanisation, because lexical intensity or polarity was taken as the category. Model runs agreed with each other more than humans did, including on the errors [Cri26; Gio26].
- Van Dijk: I found no research article by them on LLM analysis. A search summary of a 2024 interview reports critical tests of ChatGPT showing little grasp of discourse theory: UNVERIFIED [W-vd].
- Related: a corpus-assisted CDA of stories written by three LLMs argues that they depoliticise feminism [Pang26]; model output is not a neutral analyst.

### 1.3 Task by task

| Task | Best measured result | Failure observed | Keys |
|---|---|---|---|
| Keyword grouping | reasonable | generic categories | [Cur23] |
| Concordance interpretation | poor (ChatGPT 2023); better with structured protocol | false inferences, altered lines, hallucination persists | [Cur23; Li26] |
| Counting, collocation from model memory | 75% overlap (frequency), 42.8% (collocations) with COCA, top 20 | cannot replace computation | [Uch24] |
| Speech acts, apology components | GPT-4 near a human coder | | [Yu24] |
| Speech acts, thanking | 90.3% (GPT-4o), 93.0% (DeepSeek), excerpt only | varies by marker type | [Su25] |
| Refusal strategies | authors judge it a strong aid | needs human check | [Mei26] |
| Humour (Italian political posts) | detection kappa 0.75 | function kappa 0.37; lexical cues | [Bia26] |
| Presupposition | agreement varies by trigger and genre | gaps linked to gender and political ideology | [Atw25] |
| Metaphor (MIPVU-type) | median F1 0.79 fine-tuned; 0.76 best chain-of-thought; 0.73 zero-shot reasoning model; codebook retrieval about 0.74 | errors mostly systematic grey areas | [Fuo26] |
| Metaphor, MIPVU as prompt steps | below supervised methods | does not filter literal uses | [Rei25] |
| Appraisal/Attitude (ChatGPT 2024) | itemisation precision 94.5% | recall 26.7%; only 34.9% of labels matched; 15 items not in the text | [Ima24] |
| Appraisal/Attitude (2026) | fine-tuned F1 0.77 | subjective task; trainee agreement also low | [Ima26] |
| Framing | GPT-4 generalises best | prompt-sensitive; emotional language read as framing | [Pas26] |
| Argument mining | good on most benchmark sets | not a test of DHA topoi | [Che24] |
| Stance, topic, frames (tweets, news) | above crowdworkers, zero-shot | task-dependent | [Gil23] |
| 25 social-science benchmarks | fair agreement | below best fine-tuned classifiers | [Zie24] |
| Subjective/pragmatic NLP tasks | | about 25% quality loss vs state of the art (ChatGPT), worst on hard tasks | [Koc23] |
| Pragmatic comprehension | large models near humans | weak where social expectations are violated | [Hu23] |
| Span annotation | error rate like skilled crowdworkers | only moderate agreement | [Kas26] |
| Topoi (DHA), SFL transitivity, theme/rheme, in Spanish or Catalan | no validation study found | treat as experimental | - |

### 1.4 Qualitative coding
- Codebook-in-prompt: fair to substantial agreement with experts [Xia23]; often comparable to humans, and useful to refine definitions and to spot codes the model is guessing [Che23]; near supervised ML [Than25].
- Model generation matters: GPT-4 reached kappa >= 0.79 on 3 of 9 and >= 0.60 on 8 of 9 socio-historical codes, GPT-3.5 averaged 0.34; asking for the rationale improved fidelity (preprint figures [Dun24]; published guide and workflow [Dun25]).
- Code-specific, data-driven prompts matched or beat uniform zero/few-shot prompting at lower cost (open-weights models) [Rod26].
- Low agreement is not always model error: human-LLM Jaccard 0.30 vs human-human 0.52, yet a blind expert preferred human and LLM codings equally (51.5/48.5); some human consensus encoded shared bias (preprint) [Liu26].
- Counter-evidence: LLM coding errors correlated with interviewee characteristics; a small supervised model on good human codes was less biased [Ash25].
- Inductive thematic analysis is only partly reproducible [DeP23]. In a focus-group comparison, GPT-4o themes were adequate but quotes were unreliable: supportive quotes 36-67% (one group) and 18-55% (another) of the time, with altered wording; worse for indirect, euphemistic speech [Meh25].
- A reliability-generalisation meta-analysis of AI-human agreement is registered but I found no results: UNVERIFIED as evidence [Web].

### 1.5 Known failure modes

| Failure | Evidence | Countermeasure |
|---|---|---|
| Summary instead of analysis; narrative closure | [Ant03; Kra26] | no free-text analysis before coded evidence exists |
| Generic categories | [Cur23] | codebook tied to theory and genre, co-text supplied |
| Label triggered by surface lexis or emotion | [Cri26; Bia26; Pas26] | require contextual function and a rejected alternative reading |
| Invented or altered quotes and items | [Cur23; Ima24; Meh25] | exact-match verification in code |
| Missed instances (low recall) | [Ima24] | separate recall pass, short units, lexicon candidates |
| Over-generalisation | 26-73% of summaries in several models; 4.85x odds vs human summaries [Pet25] | scope field and dispersion on every claim |
| Unsupported citations | only 51.5% of generated sentences fully supported in search engines [LiuV23]; see [GaoT23] | claim-to-annotation-ID links, checked |
| Prompt and run instability | [Rei23; Bar26] | repeat and paraphrase, report stability |
| Conclusions that flip with configuration | about 31% of hypotheses wrong with state-of-the-art models, half with small ones [Bau25] | pre-registered configuration, human-labelled validation sample |
| Systematic, non-random error | [Ash25; Atw25] | error analysis by subgroup |
| Sycophancy towards the user's view | [Sha24] | do not put the expected finding in the coding prompt |
| Political lean | several studies find left-of-centre answers on opinion tests [Mot23; Roz24]; results change with format and paraphrase [Rot24] | blind source and outlet where possible; symmetric tests |
| Position and order effects | [LiuN24; WangP24] | short windows; randomise category order |
| Format constraints degrade reasoning | [Tam24] | reason first, serialise second |
| Self-correction without external feedback | does not work reliably [Hua24; Kam24] | verify against the text, humans or tools |

Not established by what I read: "centrist bias" (the evidence points left of centre on surveys and says little about annotation), "positivity bias" and "over-hedging" in discourse annotation, and a general prevalence-bias law. Treat them as things to measure, not as known.

### 1.6 Designs with evidence, and reporting
- Codebook, per-code prompts, rationale: [Xia23; Che23; Rod26; Dun24; Dun25]. Few-shot and chain-of-thought add modest gains; fine-tuning adds most [Fuo26].
- Pooling repeated runs improves reliability [Rei23]. Self-consistency is proven on reasoning benchmarks, not on discourse coding [Wan23].
- Independently answered verification questions reduce hallucination in factual generation [Dhu24]; transfer to coding is untested.
- Validate per task against human labels; performance varies widely across tasks [Pan23; PW25; Tor24].
- To decide whether a model may replace an annotator: alt-test on a modest annotated subset [Cal25]. For statistics on LLM labels: design-based supervised learning corrects bias with a random human-labelled sample [Ega23].
- Reporting: checklist in [Feu26]; recommendations in [Abd25; Tor24; CB25]; accountability framework for corpus discourse work [Bed24]; proprietary hosted models threaten reproducibility and confidentiality [Oll24]. Qualitative researchers ask for norms and tooling [Sch25].

## 2. Tool landscape

| Tool | Valued for | Gap for CDA | Licence / access | Keys |
|---|---|---|---|---|
| Sketch Engine / NoSketch Engine | word sketches, CQL, keywords, trends, large corpora | discourse categories; full product is paid | NoSketch is the open counterpart | [Kil14; W-noske; W-clarin] |
| AntConc | free, simple desktop KWIC, plots; 4.3+ adds ChatAI, later AI search and local models | annotation layers, qualitative coding | freeware (terms not fetched) | [W-ant] |
| #LancsBox X | GraphColl collocation networks, XML, very large corpora, statistics wizard | interpretation and coding | CC BY-NC-ND: not reusable in an AGPL app | [W-lancs] |
| Wmatrix / USAS | key semantic domains, key POS | upload limits; larger corpora need a paid licence | web service; free academic accounts, GBP 50/year for larger | [Ray08; W-wmatrix] |
| CQPweb | powerful web CQL, metadata restriction, collocation | heavy to set up, no coding layer | GPL | [Har12; W-cqpweb] |
| KWords (Czech National Corpus) | keyness with effect size (DIN), dispersion plot, keyword links | single-purpose | web; open reimplementation exists | [W-kwords] |
| TXM | specificities, factorial analysis, XML-TEI, research-grade textometry | steep learning curve | GPL-3 | [W-txm] |
| ELAN | time-aligned multi-tier audio/video annotation | corpus statistics, discourse analysis | GPL-3 sources | [W-elan] |
| CLARIN (KonText, Korp, Switchboard, resource families) | curated resources, hosted concordancers | fragmented; KonText lacks keywords | mostly open | [W-clarin] |
| UAM CorpusTool | SFL/Appraisal system networks, hierarchical schemes, stand-off XML, cross-layer search and statistics | desktop, single user, dated | free of charge; open-source licence not found | [UAM08; W-uam] |
| CATMA | free hermeneutic annotation, own tagsets, discontinuous spans, TEI export, query | little corpus statistics | GPL-3 | [W-catma] |
| INCEpTION | multi-user annotation, curation and agreement workflows, recommenders, experimental LLM support | not an analysis environment | Apache-2.0 | [W-inception] |
| MAXQDA / ATLAS.ti / NVivo | coding, memos, retrieval; AI code suggestion, summaries, chat | linguistics-blind (no concordance statistics, no grammar); AI summaries invite [Ant03] shortcomings; caps and cloud processing | proprietary; MAXQDA offers local models | [W-maxqda; W-qda] |
| DATS (Hamburg) | open web suite: ML preprocessing, annotation, concept-over-time, whiteboards, local models | built for social science/DH, not linguistic frameworks | Apache-2.0 | [DWISE; DATS24; W-dats] |
| Voyant | instant zero-setup overview | shallow analysis | code GPL-3, content CC BY | [W-voyant] |
| spaCy / Stanza / UDPipe / FreeLing | tagging, lemmas, dependencies (libraries, not analyst tools) | parser error propagates; model licences differ | see section 3 | [Sta20; W-freeling] |
| Coh-Metrix / Coh-Metrix-Esp | cohesion and readability indices | web/indices only, not interpretive | Esp port repo AGPL-3.0 (third-party repo); original unverified | [Gra04; W-cmesp] |
| MultiAzterTest | 125+ indices, English, Spanish, Basque | same | GPL-3 | [MAT; W-aztert] |
| TAACO / TAALES | cohesion / lexical sophistication indices | English-centred; licence unverified | unverified | [TAC16; TAL18] |
| FactMiner | - | no linguistics tool of this name found: UNVERIFIED | - | - |

### 2.1 What would make one integrated tool the first choice (synthesis)
- **CDA/CDS:** framework-specific coding (DHA strategies and topoi [WR09], social actor representation [vL08], Appraisal [MW05], metaphor [MIPVU]) on exact spans, linked to corpus distributions and to context metadata.
- **Corpus linguists:** reproducible keyness with effect size and dispersion [Gri08; EB19; Gab17; Bre18], CQL, collocation networks, export of parameters.
- **Pragmaticians:** function-to-form retrieval with recall estimates [Yu24], presupposition trigger candidates [Lev83], speech act and stance layers.
- **Functional grammarians:** editable system networks as in UAM, clause segmentation, transitivity and theme/rheme proposals on top of a dependency parse, always correctable [HM14; UAM08].
- **Stylisticians / forensic linguists:** n-grams, function-word profiles, cohesion indices, frozen reproducible runs, chain of custody, local processing. No automatic authorship verdicts.
- **Sociolinguists:** speaker metadata, group comparison, audio alignment by ELAN import.
- **Applied linguists / lexicographers:** word sketches, lexical bundles, readability and cohesion, reference-corpus comparison.
- **Translators:** parallel alignment and cross-language comparison of the same category.

## 3. Open resources and whether an AGPL-3.0 project can ship them
Rule used: NC or ND terms = **NO** (they restrict downstream use). CC BY, MIT, BSD, Apache, CC0 = yes with attribution. CC BY-SA 4.0 = yes, keep as separately licensed data (one-way GPLv3 compatibility for adaptations [W-cc]). GPL-3 data/code = yes under AGPL section 13. "NO (user-fetch)" = could be an optional download the user makes under their own acceptance, never bundled.

| Resource | Languages | Licence | Ship? | Keys |
|---|---|---|---|---|
| Multilingual-USAS lexicons (incl. English, Spanish, French, Italian, Portuguese folders) | multi | CC BY-NC-SA 4.0 | **NO** (user-fetch) | [W-usas; W-usasweb] |
| PyMUSAS tagger code | multi | Apache-2.0 | YES (code only) | [W-pymusas] |
| wordfreq code + data (frozen since 2024) | 40+ incl. all target ones | code Apache-2.0, data CC BY-SA 4.0 | YES | [W-wordfreq] |
| SUBTLEX-ESP | es | CC BY-NC-SA 4.0 (licence file on OSF) | **NO** | [W-subtlex] |
| CORPES XXI frequency lists | es | downloadable; no reuse licence found | **NO** (link only) | [W-corpes] |
| Google Books Ngram data | en, es, fr, it, de | CC BY 3.0 | YES (no Catalan or Portuguese seen) | [W-ngram] |
| Leipzig Corpora Collection downloads | many | downloadable corpora CC BY; web data/services CC BY-NC | YES for downloads only | [W-leipzig] |
| ParlaMint-ES / ES-CT and others | many | CC BY 4.0 (some record versions CC BY-SA 4.0) | YES | [W-parlamint] |
| UD AnCora treebank | es | CC BY 4.0 | YES | [W-ancora] |
| stopwords-iso; Snowball lists | multi | MIT; BSD | YES | [W-stop; W-snow] |
| DiMLex (de); DiMLex-Eng | de, en | CC BY-NC-SA 4.0 | **NO** | [W-dimlex; W-endimlex] |
| LICO | it | CC BY 4.0 (README) | YES | [W-lico] |
| LDM-PT | pt | CC BY-NC-SA 4.0 (secondary source) | **NO** | [W-ldm] |
| LexConn | fr | no licence found | **NO** until confirmed | [W-lexconn] |
| Spanish / Catalan connective lexicon | es, ca | none open found (DPDE has no data licence found) | write our own | [W-escon] |
| PDTB connective material | en | LDC-licensed corpus | **NO** (derived-list rights unverified) | [W-pdtb] |
| NRC Emotion Lexicon | multi | research/non-commercial, no redistribution | **NO** | [W-nrc] |
| ML-SentiCon | es, ca, en, eu, gl | MIT in a third-party repo; official terms not found | **CONDITIONAL**: ask authors | [W-mls] |
| iSOL | es | CC BY per META-SHARE record | CONDITIONAL: confirm with SINAI | [W-isol] |
| ElhPolar | es | LGPL-LR | YES (keep notice) | [W-elh] |
| SentiWordNet 3.0 | en | CC BY-SA 4.0 | YES | [W-swn] |
| SO-CAL dictionaries (Sentiment_Analysis_Dictionaries repo) | en, es | GPL-3.0 there; SO-CAL main repo CC BY-NC-SA 4.0 | YES only from the GPL repo | [W-socal; W-socalmain] |
| VADER | en | MIT | YES | [W-vader] |
| MCR / Spanish and Catalan wordnets | es, ca (+ en) | CC BY 3.0; English part WordNet licence | YES | [W-mcr] |
| ADESSE (verb process classes, very useful for transitivity) | es | no reuse licence found | **NO** until permission | [W-adesse] |
| Hyland hedge/booster lists | en | published in books/articles, no data licence | **NO** as a copied list; compile own | [Hyl05; W-hyland] |
| CoNLL-2010 hedge-cue corpus | en | CC BY-SA (version not confirmed) | YES, after checking version | [W-conll] |
| NOPE presupposition corpus | en | no LICENSE file at repo root; paper listing shows CC BY-SA 4.0 | CONDITIONAL | [W-nope] |
| Recasens et al. bias/factive/hedge lexicon | en | no licence found | **NO** | [W-recasens] |
| Presupposition trigger / modal verb lexicon | all | none licensed found | write own from textbook categories [Lev83] | - |
| Appraisal lexicon | all | none open verified | own, built from project annotations | - |
| VU Amsterdam Metaphor Corpus | en | OTA copy: non-commercial, BNC terms | **NO** | [W-vuamc] |
| MetaNet wiki | en (+) | no licence found | **NO** | [W-metanet] |
| spaCy models: en, de | | MIT | YES | [W-spacy] |
| spaCy models: es, ca | | GPL-3.0 | YES | [W-spacy] |
| spaCy models: pt; fr | | CC BY-SA 4.0; LGPL-LR | YES | [W-spacy] |
| spaCy models: it | | CC BY-NC-SA 3.0 | **NO** | [W-spacy] |
| Stanza | many | code Apache-2.0; model terms follow treebanks, officially unclear | check per treebank | [W-stanza] |
| UDPipe 2 | many | code MPL-2.0; models CC BY-NC-SA | code YES, models **NO** | [W-udpipe] |
| FreeLing | es, ca, en, pt, fr, it, de... | code AGPL; data under per-module licences (LGPL-LR and others) | YES, module by module | [W-freeling] |

## 4. Twenty-five requirements, in priority order

| # | Requirement | Source |
|---|---|---|
| 1 | No finding without a verbatim span with document ID and offsets, verified by code | [Meh25; Ima24; Cur23] |
| 2 | Rubric that rejects summary, side-taking, isolated quotation, circularity, false survey, feature spotting | [Ant03] |
| 3 | Every finding states form, function in this co-text, discursive effect, and a rejected alternative reading | [Ant03; Cri26; Pas26] (design inference) |
| 4 | Project setup captures research question, framework, genre, producer, audience, date, social context | [WR09; Gil24; Bed24] |
| 5 | Editable, versioned codebooks with definitions, inclusion/exclusion, positive and negative examples; DHA, van Leeuwen, Appraisal, MIPVU, SFL presets | [Tor24; Xia23; WR09; vL08; MW05; MIPVU; HM14] |
| 6 | All counts, keyness, collocation computed deterministically, never by the LLM | [Uch24; Kra26] |
| 7 | Effect size plus significance, dispersion by text/source, visible thresholds and reference corpus | [Gri08; EB19; Gab17; Bre18] |
| 8 | One click from any number or claim to concordance line and full text | [Kra26] |
| 9 | Corpus-quantitative and close-reading paths kept separate, then triangulated | [BL15; Bak08] |
| 10 | Claims carry scope (n texts, sources, periods) and counter-examples | [Pet25; Kra26] |
| 11 | Human accept/edit/reject on every annotation; AI and human layers stored separately | [PW25; Cri26] |
| 12 | Built-in validation: blind human sample, per-category kappa/alpha, precision, recall, alt-test | [Pan23; Cal25] |
| 13 | Disagreement kept and adjudicable; no forced single reading | [Gio26; Liu26] |
| 14 | Stability check across runs and prompt paraphrases, shown separately from accuracy | [Rei23; Bar26; Cri26] |
| 15 | Bias-corrected estimates when LLM labels feed statistics | [Ega23; Bau25] |
| 16 | Error breakdown by source, group, variety and ideology | [Ash25; Atw25] |
| 17 | Full provenance export: model and version, prompts, codebook, parameters, preprocessing, queries | [Feu26; Bed24; Kra26] |
| 18 | Local/open-weights model option and no-AI mode; explicit consent before text leaves the server | [Oll24; Tor24; Jow25] |
| 19 | Category maturity label (validated / experimental) per language and task | [Fuo26; Bia26; Ima24] |
| 20 | Function-to-form retrieval with a recall pass and estimated misses | [Yu24; Ima24] |
| 21 | Cross-layer query (lexis x grammar x discourse code x metadata) | [UAM08; W-catma] |
| 22 | Interoperability: TXT/DOCX/PDF/XML-TEI/CoNLL-U in; TEI, CSV, stand-off JSON out; ELAN import | [W-txm; W-catma; W-elan] |
| 23 | Multi-user projects with roles, curation and agreement | [W-inception] |
| 24 | Licence manifest per bundled resource; NC resources only as user-supplied plug-ins | [W-cc; W-usas; W-nrc] |
| 25 | LLM assists with queries, regex and method explanation, showing what it ran | [Zap23; W-ant; Kra26] |

## 5. Recommended LLM pipeline

**Principle:** code counts and verifies; the model proposes; the analyst decides.

### 5.1 Stages
| Stage | What happens | Why |
|---|---|---|
| S0 Frame | user sets question, framework, codebook, context metadata; expected findings are kept out of coding prompts | [WR09; Ant03; Sha24] |
| S1 Deterministic layer | segmentation, lemmas, dependencies, lexicon hits, keyness, collocations, dispersion | [Uch24; Kra26] |
| S2 Candidates | union of lexicon/parser hits and a high-recall LLM pass over short chunks | low recall, better on split texts [Ima24; LiuN24] |
| S3 Coding | one category family per call; code-specific prompt; target unit plus co-text; reason first; "none" and "unclear" allowed | [Rod26; Dun24; Tam24; Fuo26] |
| S4 Mechanical check | exact-match quote and offsets; code exists; unit inside target; reject or retry once, never repair silently | [Meh25; Ima24] |
| S5 Challenge | independent call, without S3's reasoning, answers targeted tests: literal meaning? emotion only? whose voice (quoted, negated)? better category? | verification questions [Dhu24]; literal filter and emotion errors [Rei25; Pas26; Cri26]; not generic self-correction [Hua24; Kam24] |
| S6 Stability | k runs (start with 3-5) and 2 paraphrased prompts on a sample or all items; unstable items go to the analyst first | [Rei23; Bar26; Bau25]; k is a design choice |
| S7 Human review | adjudication; blind validation sample before any automatic scaling | [Cal25; PW25; Ega23] |
| S8 Aggregation | code computes distributions and dispersion from accepted annotations | [Kra26] |
| S9 Interpretation | model drafts claims only from annotation IDs and computed tables; each sentence cites IDs; code checks IDs; analyst writes or edits the critique | [LiuV23; GaoT23; Pet25; ORF24] |

### 5.2 Unit of analysis
- Coding unit set by the category: clause (transitivity, theme/rheme), group/phrase (Appraisal, social actors), lexical unit (MIPVU [MIPVU]), move or turn (speech acts), argument segment (topoi [WR09]).
- Context window: the sentence's paragraph plus document header. Short targets with bounded context respond to position effects and recall loss [LiuN24; Ima24]. The exact window size is untested: tune on validation data.
- Never "analyse this document" as one call [Ant03; Kra26].

### 5.3 Output schema
```json
{
  "annotation_id": "string",
  "doc_id": "string",
  "unit": {"type": "clause|group|word|move|argument", "start": 0, "end": 0, "quote": "verbatim"},
  "cotext": {"start": 0, "end": 0},
  "codebook": {"id": "string", "version": "string"},
  "analysis": {
    "linguistic_evidence": "which forms and grammatical choices",
    "function_in_cotext": "what they do here",
    "discursive_effect": "who is foregrounded, backgrounded, legitimated; link to stated context",
    "alternative_reading": "and why rejected or not",
    "marked_alternative": "how it could have been worded, and what changes"
  },
  "code": "string | none | unclear",
  "voice": "author|quoted|reported|negated|ironic|unclear",
  "checks": {"quote_exact": true, "challenge": "pass|fail|disputed", "runs": 5, "run_agreement": 0.8},
  "status": "proposed|accepted|edited|rejected",
  "reviewer": "string|null",
  "provenance": {"model": "string", "prompt_hash": "string", "params": {}, "timestamp": "ISO-8601"}
}
```
Claim object: `{claim, annotation_ids[], counterexample_ids[], n_instances, n_texts, sources[], dispersion, scope_statement}` [Pet25; Kra26].

- Do not show a model-reported confidence score as reliability; use run agreement and validation metrics, and show that stable can still be wrong [Cri26; Bar26].
- Generate the analysis fields as free reasoning and convert to JSON in a second step or with a lenient format [Tam24].
- "marked_alternative" (commutation) and "voice" are my design proposals to force analysis beyond labelling [vL08]; they need testing.

### 5.4 Test before believing it
1. Gold set per language and category, coded by at least two discourse analysts, including difficult negatives.
2. Report precision, recall and chance-corrected agreement per category, with human-human agreement as the comparison [Pan23; Liu26].
3. Blind expert preference test between tool and human analyses, scored against the six shortcomings [Liu26; Ant03].
4. Ablate S2, S5 and S6: none of the combined pipeline is validated as a whole; several component results come from other tasks.

## 6. Open points
- No study found validating LLM topoi (DHA), SFL transitivity or theme/rheme annotation; little on Spanish and nothing I read on Catalan discourse coding.
- Licences still to confirm with rights holders: ML-SentiCon, iSOL, LexConn, LDM-PT, ADESSE, NOPE, Stanza models per treebank.
- Full texts not read for [Gil24] (parts only), [Su25], [Yu24], [Feu26], [Cur23] (abstract, plus its summary inside [Gil24]).

## 7. References

### 7.1 Publications (DOI resolved; [F]/[A]/[M] = depth of reading)
- [Abd25] Abdurahman, Salkhordeh Ziabari, Moore et al. (2025). A Primer for Evaluating Large Language Models in Social-Science Research. Advances in Methods and Practices in Psychological Science https://doi.org/10.1177/25152459251325174 [A]
- [Ant03] Antaki, Billig, Potter et al. (2003). El Análisis del discurso implica analizar: Crítica de seis atajos analíticos. Athenea Digital. Revista de pensamiento e investigación social https://doi.org/10.5565/rev/athenea.64 [A] DOI is the Spanish translation; English original: Discourse Analysis Online 1 (2003).
- [Ash25] Ashwin, Chhabra, Rao (2025). Using Large Language Models for Qualitative Analysis can Introduce Serious Bias. Sociological Methods & Research https://doi.org/10.1177/00491241251338246 [A]
- [Atw25] Atwell, Simons, Alikhani (2025). Measuring Bias and Agreement in Large Language Model Presupposition Judgments. Findings of the Association for Computational Linguistics: ACL 2025 https://doi.org/10.18653/v1/2025.findings-acl.107 [F]
- [BL15] Baker, Levon (2015). Picking the right cherries? A comparison of corpus-based and qualitative analyses of news articles about masculinity. Discourse & Communication https://doi.org/10.1177/1750481314568542 [A]
- [Bak08] Baker, Gabrielatos, KhosraviNik et al. (2008). A useful methodological synergy? Combining critical discourse analysis and corpus linguistics to examine discourses of refugees and asylum seekers in the UK press. Discourse & Society https://doi.org/10.1177/0957926508088962 [M]
- [Bar26] Barrie, Palaiologou, Törnberg (2026). Prompt stability scoring for text annotation with large language models. Political Science Research and Methods https://doi.org/10.1017/psrm.2026.10159 [A]
- [Bau25] Baumann, Röttger, Urman et al. (2025). Large Language Model Hacking: Quantifying the Hidden Risks of Using LLMs for Text Annotation. arXiv https://doi.org/10.48550/arXiv.2509.08825 [A]
- [Bed24] Bednarek, Schweinberger, Lee (2024). Corpus-based discourse analysis: from meta-reflection to accountability. Corpus Linguistics and Linguistic Theory https://doi.org/10.1515/cllt-2023-0104 [A]
- [Bia26] Bianco, Brocca, Garassino (2026). Assessing the Potential of LLM-assisted Annotation for Corpus Pragmatics: The Case of Humor. Corpus Pragmatics https://doi.org/10.1007/s41701-026-00235-7 [A]
- [Bre18] Brezina (2018). Statistics in Corpus Linguistics. Cambridge University Press https://doi.org/10.1017/9781316410899 [M]
- [CB25] Carlson, Burbano (2025). The use of LLMs to annotate data in management research: Foundational guidelines and warnings. Strategic Management Journal https://doi.org/10.1002/smj.70023 [A]
- [Cal25] Calderon, Reichart, Dror (2025). The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically Justify Replacing Human Annotators with LLMs. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) https://doi.org/10.18653/v1/2025.acl-long.782 [A]
- [Che23] Chew, Bollenbacher, Wenger et al. (2023). LLM-Assisted Content Analysis: Using Large Language Models to Support Deductive Coding. arXiv https://doi.org/10.48550/arXiv.2306.14924 [A]
- [Che24] Chen, Cheng, Luu et al. (2024). Exploring the Potential of Large Language Models in Computational Argumentation. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) https://doi.org/10.18653/v1/2024.acl-long.126 [A]
- [Cri26] Cristiano, Giovannetti (2026). Can large language models support critical discourse analysis? A pilot experiment. Umanistica Digitale https://doi.org/10.60923/issn.2532-8816/23143 [F]
- [Cur23] Curry, Baker, Brookes (2024). Generative AI for corpus approaches to discourse studies: A critical evaluation of ChatGPT. Applied Corpus Linguistics https://doi.org/10.1016/j.acorp.2023.100082 [A]
- [DATS24] Fischer, Schneider, Geislinger et al. (2024). Concept Over Time Analysis: Unveiling Temporal Patterns for Qualitative Data Analysis. Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 3: System Demonstrations) https://doi.org/10.18653/v1/2024.naacl-demo.15 [M]
- [DWISE] Schneider, Fischer, Petersen-Frey et al. (2023). The D-WISE Tool Suite: Multi-Modal Machine-Learning-Powered Tools Supporting and Enhancing Digital Discourse Analysis. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations) https://doi.org/10.18653/v1/2023.acl-demo.31 [M]
- [DeP23] De Paoli (2023). Performing an Inductive Thematic Analysis of Semi-Structured Interviews With a Large Language Model: An Exploration and Provocation on the Limits of the Approach. Social Science Computer Review https://doi.org/10.1177/08944393231220483 [A]
- [Dhu24] Dhuliawala, Komeili, Xu et al. (2024). Chain-of-Verification Reduces Hallucination in Large Language Models. Findings of the Association for Computational Linguistics ACL 2024 https://doi.org/10.18653/v1/2024.findings-acl.212 [A]
- [Dun24] Dunivin (2024). Scalable Qualitative Coding with LLMs: Chain-of-Thought Reasoning Matches Human Performance in Some Hermeneutic Tasks. arXiv https://doi.org/10.48550/arXiv.2401.15170 [A]
- [Dun25] Dunivin (2025). Scaling hermeneutics: a guide to qualitative coding with LLMs for reflexive content analysis. EPJ Data Science https://doi.org/10.1140/epjds/s13688-025-00548-8 [A]
- [EB19] Egbert, Biber (2019). Incorporating text dispersion into keyword analyses. Corpora https://doi.org/10.3366/cor.2019.0162 [M]
- [Ega23] Egami, Hinck, Stewart et al. (2023). Using Imperfect Surrogates for Downstream Inference: Design-based Supervised Learning for Social Science Applications of Large Language Models. Advances in Neural Information Processing Systems 36 https://doi.org/10.52202/075280-3000 [A]
- [Feu26] Feuerriegel, Barrie, Crockett et al. (2026). A reporting checklist for large language models in behavioural science. Nature Human Behaviour https://doi.org/10.1038/s41562-026-02492-7 [M]
- [Fuo26] Fuoli, Huang, Littlemore et al. (2026). Metaphor identification using large language models: A comparison of RAG, prompt engineering, and fine-tuning. Applied Corpus Linguistics https://doi.org/10.1016/j.acorp.2026.100204 [F] Figures read from the preprint, arXiv:2509.24866v2.
- [Gab17] Gablasova, Brezina, McEnery (2017). Collocations in Corpus‐Based Language Learning Research: Identifying, Comparing, and Interpreting the Evidence. Language Learning https://doi.org/10.1111/lang.12225 [M]
- [Gao25] Gao, Feng (2025). Deploying large language models for discourse studies: An exploration of automated analysis of media attitudes. PLOS ONE https://doi.org/10.1371/journal.pone.0313932 [A]
- [GaoT23] Gao, Yen, Yu et al. (2023). Enabling Large Language Models to Generate Text with Citations. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing https://doi.org/10.18653/v1/2023.emnlp-main.398 [A]
- [Gil23] Gilardi, Alizadeh, Kubli (2023). ChatGPT outperforms crowd workers for text-annotation tasks. Proceedings of the National Academy of Sciences https://doi.org/10.1073/pnas.2305016120 [A]
- [Gil24] Gillings, Kohn, Mautner (2024). The rise of large language models: challenges for Critical Discourse Studies. Critical Discourse Studies https://doi.org/10.1080/17405904.2024.2373733 [F]
- [Gio26] Giovannetti, Cristiano (2026). Exploring the Use of Large Language Models in Critical Discourse Analysis: A Consensus-Based Pilot Study. Proceedings of the Language Resources and Evaluation Conference https://doi.org/10.63317/46h2k27ufevn [F]
- [Gra04] Graesser, McNamara, Louwerse et al. (2004). Coh-Metrix: Analysis of text on cohesion and language. Behavior Research Methods, Instruments, & Computers https://doi.org/10.3758/bf03195564 [M]
- [Gri08] Gries (2008). Dispersions and adjusted frequencies in corpora. International Journal of Corpus Linguistics https://doi.org/10.1075/ijcl.13.4.02gri [M]
- [HM14] Halliday, Matthiessen, Halliday et al. (2014). An Introduction to Functional Grammar. Routledge https://doi.org/10.4324/9780203783771 [M]
- [Har12] Hardie (2012). CQPweb — combining power, flexibility and usability in a corpus analysis tool. International Journal of Corpus Linguistics https://doi.org/10.1075/ijcl.17.3.04har [M]
- [Hu23] Hu, Floyd, Jouravlev et al. (2023). A fine-grained comparison of pragmatic language understanding in humans and language models. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) https://doi.org/10.18653/v1/2023.acl-long.230 [A]
- [Hua24] Huang, Chen, Mishra et al. (2023). Large Language Models Cannot Self-Correct Reasoning Yet. arXiv https://doi.org/10.48550/arXiv.2310.01798 [A]
- [Hyl05] Hyland (2018). Metadiscourse : Exploring Interaction in Writing. Bloomsbury Academic https://doi.org/10.5040/9781350063617 [M] (reprint of Hyland 2005).
- [Ima24] Imamovic, Deilen, Glynn et al. (2024). Using ChatGPT for Annotation of Attitude within the Appraisal Theory: Lessons Learned. Proceedings of the 18th Linguistic Annotation Workshop (LAW-XVIII) https://doi.org/10.18653/v1/2024.law-1.11 [F]
- [Ima26] Imamovic, Knierim, Pitroda et al. (2026). Challenges in annotations by humans and LLMs: A case study of evaluative language. arXiv https://doi.org/10.48550/arXiv.2607.28119 [A]
- [Jow25] Jowsey, Braun, Clarke et al. (2025). We Reject the Use of Generative Artificial Intelligence for Reflexive Qualitative Research. Qualitative Inquiry https://doi.org/10.1177/10778004251401851 [A]
- [Kam24] Kamoi, Zhang, Zhang et al. (2024). When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of LLMs. Transactions of the Association for Computational Linguistics https://doi.org/10.1162/tacl_a_00713 [A]
- [Kas26] Kasner, Zouhar, Schmidtová et al. (2026). LLMs as Span Annotators: A Comparative Study of LLMs and Humans. Proceedings of the First Workshop on Multilingual Multicultural Evaluation https://doi.org/10.18653/v1/2026.mme-main.1 [F] Parts read.
- [Kil14] Kilgarriff, Baisa, Bušta et al. (2014). The Sketch Engine. Lexicography https://doi.org/10.1007/s40607-014-0009-9 [M]
- [Koc23] Kocoń, Cichecki, Kaszyca et al. (2023). ChatGPT: Jack of all trades, master of none. Information Fusion https://doi.org/10.1016/j.inffus.2023.101861 [A]
- [Kra26] Krasselt, Lemmenmeier-Batinić, Dreesen (2026). Do We Still Need Corpora and Corpus Analysis Platforms? Discourse Analysis in Times of LLMs. Proceedings of the Language Resources and Evaluation Conference https://doi.org/10.63317/3qjxyff7rp9n [F]
- [Lev83] Levinson (1983). Pragmatics. Cambridge University Press https://doi.org/10.1017/cbo9780511813313 [M]
- [Li26] Li, Wang, Groom (2026). TACOMORE: Exploring a replicable prompting protocol for LLM-assisted corpus analysis. Applied Corpus Linguistics https://doi.org/10.1016/j.acorp.2026.100250 [A]
- [Liu26] Liu, Esbenshade, Xiao et al. (2026). Agreement Is Not Quality: Blind Expert Verification of Human and LLM Qualitative Coding When Human Consensus Is Not Ground Truth. arXiv https://doi.org/10.48550/arXiv.2607.28890 [A]
- [LiuN24] Liu, Lin, Hewitt et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. Transactions of the Association for Computational Linguistics https://doi.org/10.1162/tacl_a_00638 [A]
- [LiuV23] Liu, Zhang, Liang (2023). Evaluating Verifiability in Generative Search Engines. Findings of the Association for Computational Linguistics: EMNLP 2023 https://doi.org/10.18653/v1/2023.findings-emnlp.467 [A]
- [MAT] Bengoetxea, Gonzalez-Dios (2021). MultiAzterTest: a Multilingual Analyzer on Multiple Levels of Language for Readability Assessment. arXiv https://doi.org/10.48550/arXiv.2109.04870 [A]
- [MIPVU] Steen, Dorst, Herrmann et al. (2010). A Method for Linguistic Metaphor Identification. Converging Evidence in Language and Communication Research https://doi.org/10.1075/celcr.14 [M]
- [MW05] Martin, White (2005). The Language of Evaluation. Palgrave Macmillan UK https://doi.org/10.1057/9780230511910 [M]
- [Meh25] Mehta, Paul, Awiti et al. (2025). Evaluation of large language models within GenAI in qualitative research. Scientific Reports https://doi.org/10.1038/s41598-025-18969-w [F]
- [Mei26] Meizlish, Ziffo (2026). Evaluating an LLM’s Performance in Annotating Discourse Strategies. Corpus Pragmatics https://doi.org/10.1007/s41701-025-00224-2 [A]
- [Mot23] Motoki, Pinho Neto, Rodrigues (2023). More human than human: measuring ChatGPT political bias. Public Choice https://doi.org/10.1007/s11127-023-01097-2 [A]
- [ORF24] O’Regan, Ferri (2024). Artificial intelligence and depth ontology: implications for intercultural ethics. Applied Linguistics Review https://doi.org/10.1515/applirev-2024-0189 [A]
- [Oll24] Ollion, Shen, Macanovic et al. (2024). The dangers of using proprietary LLMs for research. Nature Machine Intelligence https://doi.org/10.1038/s42256-023-00783-6 [A]
- [PW25] Pangakis, Wolken (2025). Keeping Humans in the Loop: Human-Centered Automated Annotation with Generative AI. Proceedings of the International AAAI Conference on Web and Social Media https://doi.org/10.1609/icwsm.v19i1.35883 [A]
- [Pan23] Pangakis, Wolken, Fasching (2023). Automated Annotation with Generative AI Requires Validation. arXiv https://doi.org/10.48550/arXiv.2306.00176 [A]
- [Pang26] Pang (2026). When AI tells feminist stories: A corpus-assisted critical discourse analysis of feminism representations in large language models. Discourse & Society https://doi.org/10.1177/09579265261513156 [A]
- [Pas26] Pastorino, Sivakumar, Moosavi (2026). Decoding News Narratives: A Critical Analysis of Large Language Models in Framing Detection. Proceedings of the Language Resources and Evaluation Conference https://doi.org/10.63317/2quz7g7fh7u4 [A]
- [Pet25] Peters, Chin-Yee (2025). Generalization bias in large language model summarization of scientific research. Royal Society Open Science https://doi.org/10.1098/rsos.241776 [A]
- [Ray08] Rayson (2008). From key words to key semantic domains. International Journal of Corpus Linguistics https://doi.org/10.1075/ijcl.13.4.06ray [M]
- [Rei23] Reiss (2023). Testing the Reliability of ChatGPT for Text Annotation and Classification: A Cautionary Remark. Center for Open Science https://doi.org/10.31219/osf.io/rvy5p [A]
- [Rei25] Reimann, Scheffler (2025). Using Large Language Models to Perform MIPVU-Inspired Automatic Metaphor Detection. Proceedings of the 2nd Workshop on Analogical Abstraction in Cognition, Perception, and Language (Analogy-Angle II) https://doi.org/10.18653/v1/2025.analogyangle-1.2 [A]
- [Rod26] Rodríguez‐Triana, Prieto, Saban et al. (2026). One Prompt Does Not Fit All: Comparing Uniform and Adaptive Code‐Specific Prompting for Deductive Qualitative Coding With Large Language Models. Journal of Computer Assisted Learning https://doi.org/10.1002/jcal.70334 [A]
- [Rot24] Röttger, Hofmann, Pyatkin et al. (2024). Political Compass or Spinning Arrow? Towards More Meaningful Evaluations for Values and Opinions in Large Language Models. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) https://doi.org/10.18653/v1/2024.acl-long.816 [A]
- [Roz24] Rozado (2024). The political preferences of LLMs. PLOS ONE https://doi.org/10.1371/journal.pone.0306621 [A]
- [Sch25] Schroeder, Aubin Le Quéré, Randazzo et al. (2025). Large Language Models in Qualitative Research: Uses, Tensions, and Intentions. Proceedings of the 2025 CHI Conference on Human Factors in Computing Systems https://doi.org/10.1145/3706598.3713120 [A]
- [Sha24] Sharma, Tong, Korbak et al. (2023). Towards Understanding Sycophancy in Language Models. arXiv https://doi.org/10.48550/arXiv.2310.13548 [A]
- [Sta20] Qi, Zhang, Zhang et al. (2020). Stanza: A Python Natural Language Processing Toolkit for Many Human Languages. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics: System Demonstrations https://doi.org/10.18653/v1/2020.acl-demos.14 [M]
- [Su25] Su, Ye (2025). Large Language Models for Automating Fine-grained Speech Act Annotation: A Critical Evaluation of GPT-4o and DeepSeek. Corpus Pragmatics https://doi.org/10.1007/s41701-025-00200-w [A] Figures from a search excerpt.
- [TAC16] Crossley, Kyle, McNamara (2015). The tool for the automatic analysis of text cohesion (TAACO): Automatic assessment of local, global, and text cohesion. Behavior Research Methods https://doi.org/10.3758/s13428-015-0651-7 [M]
- [TAL18] Kyle, Crossley, Berger (2017). The tool for the automatic analysis of lexical sophistication (TAALES): version 2.0. Behavior Research Methods https://doi.org/10.3758/s13428-017-0924-4 [M]
- [Tam24] Tam, Wu, Tsai et al. (2024). Let Me Speak Freely? A Study On The Impact Of Format Restrictions On Large Language Model Performance.. Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track https://doi.org/10.18653/v1/2024.emnlp-industry.91 [A]
- [Than25] Than, Fan, Law et al. (2025). Updating “The Future of Coding”: Qualitative Coding with Generative Large Language Models. Sociological Methods & Research https://doi.org/10.1177/00491241251339188 [A]
- [Tor24] Törnberg (2024). Best Practices for Text Annotation with Large Language Models. arXiv https://doi.org/10.48550/arXiv.2402.05129 [F] Parts read.
- [UAM08] O'Donnell (2008). Demonstration of the UAM CorpusTool for text and image annotation. Proceedings of the 46th Annual Meeting of the Association for Computational Linguistics on Human Language Technologies Demo Session - HLT '08 https://doi.org/10.3115/1564144.1564148 [M]
- [Uch24] Uchida (2024). Using early LLMs for corpus linguistics: Examining ChatGPT's potential and limitations. Applied Corpus Linguistics https://doi.org/10.1016/j.acorp.2024.100089 [A]
- [WR09] Reisigl, Wodak (2005). Discourse and Discrimination. Routledge https://doi.org/10.4324/9780203993712 [M] (first published 2001).
- [Wan23] Wang, Wei, Schuurmans et al. (2022). Self-Consistency Improves Chain of Thought Reasoning in Language Models. arXiv https://doi.org/10.48550/arXiv.2203.11171 [A]
- [WangP24] Wang, Li, Chen et al. (2024). Large Language Models are not Fair Evaluators. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) https://doi.org/10.18653/v1/2024.acl-long.511 [A]
- [Web] Margaret Webb, Alexandra Werth, Soyeon Kim et al. (2026). How Reliable Is AI at Applying A Priori Codebooks? A Systematic Review and Reliability-Generalization Meta-Analysis of AI–Human Agreement in Deductive Qualitative Coding. OSF Registries https://doi.org/10.17605/osf.io/j6589 [A] OSF registration, not results.
- [Xia23] Xiao, Yuan, Liao et al. (2023). Supporting Qualitative Analysis with Large Language Models: Combining Codebook with GPT-3 for Deductive Coding. 28th International Conference on Intelligent User Interfaces https://doi.org/10.1145/3581754.3584136 [A]
- [Yu24] Yu, Li, Su et al. (2024). Assessing the potential of LLM-assisted annotation for corpus-based pragmatics and discourse analysis. International Journal of Corpus Linguistics https://doi.org/10.1075/ijcl.23087.yu [A]
- [Zap23] Zappavigna (2023). Hack your corpus analysis: How AI can assist corpus linguists deal with messy social media data. Applied Corpus Linguistics https://doi.org/10.1016/j.acorp.2023.100067 [A]
- [Zie24] Ziems, Held, Shaikh et al. (2024). Can Large Language Models Transform Computational Social Science?. Computational Linguistics https://doi.org/10.1162/coli_a_00502 [A]
- [vL08] van Leeuwen (2008). Discourse and Practice. Oxford University Press https://doi.org/10.1093/acprof:oso/9780195323306.001.0001 [M]

### 7.2 Web sources (tools, licences; accessed 2026-12-22)
- [W-adesse] http://adesse.uvigo.es/
- [W-ancora] https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/master/LICENSE.txt
- [W-ant] https://www.laurenceanthony.net/software/antconc/ (features from search summaries of its help pages and author posts)
- [W-aztert] https://www.ixa.eus/node/13509?language=en
- [W-catma] https://catma.de/documentation/licence-and-github/
- [W-cc] https://creativecommons.org/share-your-work/licensing-considerations/compatible-licenses/
- [W-clarin] https://aclanthology.org/L18-1210.pdf ; CLARIN resource families overview https://www.researchgate.net/publication/364560991_The_CLARIN_Resource_and_Tool_Families
- [W-cmesp] https://github.com/andreqi/coh-metrix-esp
- [W-conll] https://rgai.inf.u-szeged.hu/node/104 ; https://aclanthology.org/W10-3001.pdf
- [W-corpes] https://www.rae.es/banco-de-datos/corpes-xxi
- [W-cqpweb] https://www.lancaster.ac.uk/staff/hardiea/cqpweb-paper.pdf ; https://github.com/Linguista/CQPweb-Packages
- [W-dats] https://github.com/uhh-lt/dats
- [W-dimlex] https://github.com/discourse-lab/dimlex
- [W-elan] https://archive.mpi.nl/tla/elan
- [W-elh] https://github.com/felipebravom/StaticTwitterSent/blob/master/extra/ElhPolar_esV1.lex
- [W-endimlex] https://github.com/discourse-lab/en_dimlex
- [W-escon] https://aclanthology.org/L18-1693.pdf (Connective-Lex; no Spanish or Catalan lexicon seen)
- [W-freeling] https://github.com/TALP-UPC/FreeLing/blob/master/COPYING
- [W-hyland] https://ssu.elearning.unipd.it/pluginfile.php/435178/mod_resource/content/1/Hyland_2005_Metadiscourse.pdf (search hit; not opened)
- [W-inception] https://eclipse-inception.github.io/ ; https://groups.google.com/g/inception-users/c/DkMkssL6L6s
- [W-isol] http://metashare.upf.edu/repository/browse/isol/f93c81ba65c911e48763000c291ecfc893e66d98695145c0b0066cfa00e6ccda/
- [W-kwords] https://wiki.korpus.cz/doku.php/en:manualy:kwords ; https://github.com/dlukes/kwords
- [W-lancs] https://lancsbox.lancs.ac.uk/
- [W-ldm] https://www.clul.ulisboa.pt/en/recurso/portuguese-lexicon-discourse-markers ; licence as reported in Chiarcos & Ionov (seen in search summary)
- [W-leipzig] https://wortschatz.uni-leipzig.de/en/usage (read through search summary)
- [W-lexconn] http://textlink.ii.metu.edu.tr/french-lexicon-discourse-connectives
- [W-lico] https://github.com/discourse-lab/Connective-Lex.info/tree/master/Original%20lexicons/LICO
- [W-maxqda] https://www.maxqda.com/products/ai-assist
- [W-mcr] https://adimen.si.ehu.es/web/MCR (read through search summary)
- [W-metanet] https://metaphor.icsi.berkeley.edu/pub/en/index.php/MetaNet_Metaphor_Wiki
- [W-mls] https://github.com/ITALIC-US/ML-Senticon
- [W-ngram] https://storage.googleapis.com/books/ngrams/books/datasetsv3.html
- [W-nope] https://github.com/nyu-mll/nope ; https://arxiv.org/abs/2109.06987
- [W-noske] https://www.sketchengine.eu/nosketch-engine/
- [W-nrc] https://saifmohammad.com/WebPages/AccessResource.htm (read through search summary)
- [W-parlamint] https://www.clarin.si/repository/xmlui/handle/11356/1486 ; https://www.clarin.si/repository/xmlui/handle/11356/1388
- [W-pdtb] https://catalog.ldc.upenn.edu/docs/LDC2008T05/papers/lrec04.pdf
- [W-pymusas] https://github.com/UCREL/pymusas/blob/main/LICENSE
- [W-qda] https://lumivero.com/resources/blog/comparing-qda-software-maxqda-vs-nvivo/ (third-party comparisons)
- [W-recasens] https://aclanthology.org/P13-1162.pdf
- [W-snow] https://github.com/snowballstem/snowball/blob/master/COPYING
- [W-socal] https://github.com/sfu-discourse-lab/Sentiment_Analysis_Dictionaries/blob/master/LICENSE
- [W-socalmain] https://github.com/sfu-discourse-lab/SO-CAL/blob/master/LICENSE
- [W-spacy] https://github.com/explosion/spacy-models/tree/master/meta
- [W-stanza] https://stanfordnlp.github.io/stanza/performance.html
- [W-stop] https://github.com/stopwords-iso/stopwords-iso/blob/master/LICENSE
- [W-subtlex] https://osf.io/xp6sz/ (license.txt: https://osf.io/download/xk2p8/)
- [W-swn] https://github.com/aesuli/SentiWordNet
- [W-txm] https://sourceforge.net/projects/txm/
- [W-uam] https://www.corpustool.com/
- [W-udpipe] https://ufal.mff.cuni.cz/udpipe/2 ; https://ufal.mff.cuni.cz/udpipe/2/models
- [W-usas] https://github.com/UCREL/Multilingual-USAS
- [W-usasweb] https://ucrel.lancs.ac.uk/usas/
- [W-vader] https://github.com/cjhutto/vaderSentiment/blob/master/LICENSE.txt
- [W-vd] Interview with Teun A. van Dijk, ASp (search summary only). https://journals.openedition.org/asp/9211?lang=en — UNVERIFIED
- [W-voyant] https://github.com/voyanttools/Voyant
- [W-vuamc] https://ota.bodleian.ox.ac.uk/repository/xmlui/handle/20.500.12024/2541 (read through search summary)
- [W-wmatrix] https://ucrel.lancs.ac.uk/wmatrix/
- [W-wordfreq] https://github.com/rspeer/wordfreq (README, SUNSET.md)
