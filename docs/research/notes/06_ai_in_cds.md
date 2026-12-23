# Generative AI in critical discourse studies: as method and as object of study

Date of searches: 23 December 2026. Research only.

This note adds to `03_llm_and_tools.md` (models and tools), `05_screening.md` (the screen) and `09_similar_projects.md` (other programs). What they already say is not repeated. Language models are named because the studies cited tested them.

**Reading marks.** [F] full text, or large parts of it, read; [A] abstract only; [M] metadata only; [03] already described in note 03 and not read again. Keys such as [CG26] lead to section 10.

## In short

1. **Only one pilot was found that measures van Dijk's levels one by one against several trained analysts** [CG26] [F]. Both models did well on the tone of the account (.90), and GPT-4o also on the purpose of the headline (.97). Its worst level was euphemism (.67). The three analysts themselves hardly agreed on negative terms, euphemisms and dehumanisation (κ from −.02 to .29), so at that level there is no firm reference to be right or wrong against.
2. **Finding presuppositions is the least reproducible thing measured.** Two models marked triggers in the same twelve Spanish rulings. Their detections overlapped by 4.35 %, and where both marked the same passage they hardly agreed on the type (κ .05) [Gar26] [F]. Judging a content that is already pointed out goes better, but not well: macro-F1 .52 at best [Atw25] [F].
3. **Reviewing a model's labels does not validate them.** In an experiment with 410 annotators, the same model went from F1 .47 to .79 when the reference was made by people who had seen its suggestions [SRK25] [F]. In the closest published analogue of this program, reviewers accepted 93 to 99 % of the tags [AMA26] [F].
4. **Who speaks changes the model's judgement.** The same statement was evaluated differently under another party's name, also when the model was told to ignore the party [VVD25] [F].
5. **The report that the program exports does not say that a language model did the reading, nor which one.** Both reporting guidelines found ask for it among their first items [GUI26] [COR26] [F]. Besides, the codes with the worst results, or with none at all (devices such as euphemism, implicit meaning, topoi), are the only ones that the review form does not let the researcher correct.

## 0. Searches and limits

| Source | Query | Hits |
|---|---|---|
| Semantic Scholar | "critical discourse analysis" + ("large language models" OR "large language model" OR ChatGPT OR "generative AI") | 126 |
| DOAJ | "critical discourse analysis" AND ("large language model" OR "large language models" OR ChatGPT OR "generative AI") | 28 |
| DOAJ | "análisis crítico del discurso" AND ("inteligencia artificial" OR ChatGPT OR "modelos de lenguaje") | 13 |
| ERIC, PubMed, Europe PMC, La Referencia, HAL | the same, adapted to each | 2, 2, 7, 8, 0 |
| La Referencia | "análisis crítico del discurso" AND (ChatGPT OR "modelos de lenguaje" OR "inteligencia artificial generativa") | 3 |
| La Referencia | "análise crítica do discurso" AND (ChatGPT OR "modelos de linguagem" OR "inteligência artificial generativa") | 3 |
| La Referencia | "análisis del discurso" AND ("grandes modelos de lenguaje" OR ChatGPT) | 8 |
| La Referencia | "análise do discurso" AND (ChatGPT OR "grandes modelos de linguagem") | 6 |
| arXiv | abs:"critical discourse analysis" AND (abs:"language models" OR abs:LLM OR abs:ChatGPT) | 7 |
| arXiv | abs:"critical discourse studies" | 0 |
| arXiv | abs:"discourse analysis" AND abs:ideology AND abs:"language models" | 5 |
| arXiv | abs:"discourse analysis" AND abs:"human annotators" AND abs:"language models" | 2 |
| arXiv | abs:presupposition AND abs:"language models" AND abs:political | 2 |
| arXiv | abs:implicit AND abs:"political discourse" AND abs:"language models" | 3 |
| arXiv | abs:topoi AND abs:"language models" | 0 |
| arXiv | abs:"social actors" AND abs:"language models" AND abs:discourse | 2 |
| arXiv | abs:dehumanization AND abs:"language models" AND abs:annotation | 2 |
| arXiv | abs:propaganda AND abs:span AND abs:"language models" | 12 |
| arXiv | abs:legitimation AND abs:"language models" | 284, unusable: the engine reads it as "legitimate" |
| Crossref | everything in Discourse & Society since 1 January 2026 | 102 |
| Crossref | everything in the Journal of Multicultural Discourses online since 1 January 2025 | 96 |
| Crossref | five free-text queries (metaphor, presupposition, social actors, legitimation strategies, CDA as a method with models); first 40 to 60 titles of each read | totals mean nothing in this engine |
| OpenCitations | works that cite six key articles | 104 different DOIs |
| Web search | about thirteen questions, mostly to find open copies | not counted |
| arXiv, ACL Anthology, Crossref | five known works looked up by identifier to close precise gaps: [Atw25], [Dun24], [GS25], [HK26], [SRK25] | 5 |

- No Web of Science or Scopus. OpenAlex had no quota left, OpenAIRE failed, and Google Scholar was not queried by program. This is not a systematic review: one reader, no second screening.
- SAGE and Taylor & Francis refuse automated requests, so their abstracts come from Crossref unless an open copy was found.
- Springer, the repository of the University of Granada and OpenEdition put a check against robots in front of their files. It was not bypassed, and those texts were not read.

## 1. The field, 2024 to 2026

### 1.1 The special issue of Discourse & Society

The introduction announces seven contributions [KK26] [A]. Four articles were online by 23 December and one more is in press. The other two were not found. Membership was inferred from theme, date and neighbouring DOIs, because the publisher's page could not be opened.

| Article | What it does | Mark |
|---|---|---|
| KhosraviNik and Kermani, introduction [KK26] | Machines now take part in producing and in analysing meaning. As a method, the problems named are instability, opacity and reflexivity | [A] |
| Badola and Dehghan [BD26] | Every output is ungrounded text whose sense the reader supplies. Critique should move from the outputs to the infrastructure | [A] |
| Feher, Gackowski and Zaman [Feh26] | Three mechanisms of power of generative systems. Proposes points in the research where the analyst stops to reflect | [A] |
| Pang [Pan26] | Stories about feminism written by three models: all three take the politics out of it, each in its own way | [A] |
| Santra, Shukla and Chattopadhyay [San26] | More than 300 generated images of India: dominant ideologies presented as normal | [A] |
| Gillings and Jaworska, in press [GJ26] | ChatGPT against corpus-assisted analysis on 98,277 words of company reports: fast, but short of transparency, accuracy, sensitivity to context and criticism | [A] |

### 1.2 What studies of AI texts tell a tool that uses AI

Outside that issue, the same journal has studies of chatbots on climate justice [Bra26] [A], of growth as a value in ChatGPT [Szc25] [A], of generated images of migrants [Har26] [A] and of the press on ChatGPT [Vai26] [A]. In an earlier one, GPT-4 was asked for news items from headlines on Roma migrants. It kept the 20 headlines of The Guardian as they were. Of the 45 of the Daily Mail it changed 51 % and refused 20 % [BK24] [F].

These studies look at what models write, not at how they analyse. The step from one to the other is an inference, with one direct support: asked to categorise 474 comments about Roma, GPT-4 kept to neutral descriptions and never called any of them racist, where the researcher saw hate speech [Bre25] [F, preprint]. **A model that softens when it writes may also soften when it analyses.**

## 2. What the field asks of a tool, and what stays open

### 2.1 Objections that no program resolves

| Objection | Who | What a program can do |
|---|---|---|
| Machine text does not occur naturally, is not tied to a situation, and its authors cannot be traced; power cannot be attributed | [GKM25] [F] | It concerns texts written by machines. Ask in the context form whether the text may be one, and qualify the claims |
| Models favour English, the mainstream and the Global North, and push dissenting voices aside | [GKM25] [F]; [Bra26] [A] | Look on purpose for what goes against the expected reading. The bias remains |
| The model cannot exercise the judgement that critique needs | O'Regan and Ferri; Jowsey et al. [03] | Leave the judgement to the person. The laboratory works without a model |
| Instability, opacity, weak reflexivity | [KK26] [A] | Repeat, declare and keep records |
| The tool may end up choosing the question, and the method not used is forgotten | [GKM25] [F] | Ask for the question first; offer the way without a model at the same level |
| Trusting it blindly hands the ethics of the analysis to an algorithm | [GKM25] [F] | Say who decided what |

### 2.2 What they ask for

- **People in charge.** Researchers should work with machines "as their master rather than their servant" [GKM25] [F]. Oversight and a transparent method are also the conclusion of [GJ26] [A] and [PP26] [A].
- **Concepts of discourse studies, not ready-made tags.** The call for the special issue says that annotation studies mostly stay with predefined labels, and that metaphor and argumentation are neglected [CFP25].
- **Disagreement kept, not averaged.** It says something about the text [GC26] [F]; [Rob26] [A].
- **Work divided code by code.** With one codebook of 72 codes, 6 could be automated, 16 needed a person beside the model, in 12 the expert preferred the model, and 15 needed a person. What those 15 share is intent that is implied and not stated [Liu26] [F].
- **Definitions, theory and context in the instructions** [Bre25] [F]; [Li24] [F]; [Pac25] [F].
- **A blind sample before talking about accuracy** [AMA26] [F]; [SRK25] [F].

## 3. What has been measured against people

### 3.1 The pilot with van Dijk's levels

Cristiano and Giovannetti [CG26] [F]: 30 opinion articles in English (28,948 words, three outlets), three analysts who did not know the source, two models, five runs each, one closed question at a time. The shorter paper [GC26] [F] reports the first model only.

| Level | Question | Agreement between analysts (Fleiss κ) | GPT-4o: consensus / soft accuracy | Llama-4 Maverick: consensus / soft accuracy | Agreement between runs (κ), each model |
|---|---|---|---|---|---|
| Macro | Share of the text given to the event | .276 | .80 / .66 | .60 / .56 | .768 / .749 |
| Macro | How the event is described | .688 | .90 / .85 | .90 / .75 | .934 / .794 |
| Macro | Main agent | .411 | .83 / .78 | .70 / .66 | .776 / .768 |
| Macro | Main target of the action | .360 | .83 / .60 | .40 / .32 | .781 / .697 |
| Super | Purpose of the headline | .613 | .97 / .84 | .70 / .65 | .932 / .680 |
| Micro | Negative terms (none, 1 to 5, more) | −.020 | .73 / .54 | .73 / .60 | −.014 / .638 |
| Micro | Euphemisms (none, 1 to 10, more) | .145 | .67 / .58 | .50 / .44 | .741 / .207 |
| Micro | Group that is dehumanised | .285 | .73 / .58 | .60 / .51 | .806 / .656 |

"Consensus" compares with the majority answer; "soft" gives credit in proportion to the analysts who chose it. Typical errors: explicit words for killing tagged as euphemisms by both models; hostile names taken for dehumanisation; and, without an explicit instruction, words quoted from others attributed to the article.

A κ near zero has two readings here. GPT-4o's −.014 on negative terms is not instability: its five runs coincided in 98.7 % of cases, almost always with the same answer, and κ collapses when nothing varies. The analysts coincided in 69 to 77 % on the three questions of the lowest level, which among three people is little more than two out of three.

### 3.2 By level, all the studies read

| Level | Study | Result |
|---|---|---|
| Topics, macrostructure | [Gam26] [F], 431 tweets in Spanish | Thematic axes coincide in 34.85 %. Stance: people found 271 critical, 39 in support and 121 undetermined; ChatGPT 122, 5 and 304. No coefficient |
| | [GJ25] [F], ten company reports in English | Two models gave almost the same topic labels, but generic ones. Only close readers found the topic of diversity |
| Headline | [CG26] | .97 for GPT-4o, its best level; .70 for Llama-4 Maverick, no better than on the main agent |
| | [Sob26] [F], 499 headlines in French, blind coders | Between one model and one person: rhetorical question κ .81, blame .51, threat .49, loaded words .47, us against them .44. Between the two people: .89, .60, .61, .54, .51 |
| Actors and agency | [CG26] | Agent .83 and .70; target .83 and .40 |
| Evaluation of groups | [Dob26] [F], 371 mentions in Slovene newspapers | Best model: accuracy .695, macro-F1 .538. F1 is .79 for neutral, .48 for negative and .34 for positive. Negative is overused (precision .35, recall .75) and positive missed (recall .30) |
| | [Ima26] [F], 440 sentences of talks in English | With the senior analyst: affect α .37 to .47, judgement .23 to .33. Trainee analysts agree less among themselves (.23 and .19) |
| | [VVD25] [F], statements on immigration in German | With people: α .56, .55 and .43 by model. For one model, .68 under one party's name and .37 under another's |
| Implicit meaning | [Pac25] [F], 31,822 passages of Italian speeches | Choosing among four explanations: 70 % at best (a simple word-overlap rule gets 64 %, people an estimated 91 %). Explaining freely: 21 to 27 % fully correct, 33 to 39 % fully wrong |
| Presupposition, finding it | [Gar26] [F], twelve rulings in Spanish | Between two models: overlap 4.35 %, κ .0531 on the type. One marks three times as many as the other (15.58 and 5.19 per 1,000 words) |
| Presupposition, judging one already pointed out | [Atw25] [F], three sets of sentences in English, six open models | Three answers (follows, contradicts, neither): macro-F1 .52 at best. In another set, correlation with people up to .79; lower in news (.35 to .64) than in fiction (.38 to .76) |
| Frames | [Gar26] | Between two models κ .39 to .68. With the author, who coded 80 fragments blind: 79 % and 67 % |
| Irony, sarcasm | [Boj25] [F], 100 texts in English | α .25 among 33 people and .25 among models |
| Argumentation | [Vas26] [F], 100 extracts of policy texts in English | Finding arguments F1 .91; relation between them .73; type of relation .58. When the model decides the relation instead of written rules, it reaches 55 % and 34 % of those last two values |
| Persuasion | [Pog26] [F], one debate, multimodal | Of 126 discrepancies with the analysts, 28 % were errors of the model and 40 % were judged better than the analysts' own choice. Not blind |
| | [Kas26] [F], propaganda in English | Best model γ .16; experts .31 before consolidation |
| Metaphor | Fuoli et al. [03] | Median F1 .79 with fine-tuning, .76 with instructions. Nothing new found |
| Dialogue acts with bias tags | [PM25] [F], two debates in English | 70 % of tags match one expert. No coefficient |
| Interpretive codes in general | [Dun24] [F], nine codes on press passages in English about W. E. B. Du Bois | GPT-4, one code per request: mean κ .68, from .30 to 1.00 by code |
| Whole scheme, 146 tags | [AMA26] [F], 43 texts in Arabic | Three reviewers accepted 99.2, 99.2 and 93.4 % of tags; AC1 .94, κ and α near 0. A third of the tags (33.8 %) were "unspecified" |
| Topoi, legitimation, van Leeuwen's actors, the ideological square | none | **No study with a coefficient was found** |

### 3.3 How to read these figures

1. **Repeating itself is not being right.** Runs of one model agree with each other more than people do [CG26], with κ of .87 to .995 [Liu26], also in the errors.
2. **Two models agreeing is not a validation.** On loaded words, models agree with each other (.65) more than with people (.47); the same happens with threat (.62 and .49) [Sob26].
3. **Accepting is not verifying.** People keep what they are shown. When the suggested label appeared already highlighted, full agreement among five annotators went from 8 to 38 % [SRK25]. In another study α went from .21 to .61 in the round with a model's proposals [Sah25] [F], but the tweets were others and one annotator had changed. Reviewers have also accepted default labels as if they were findings [AMA26].
4. **People disagree too.** Where analysts reach κ .15, an accuracy of .67 against their majority says little.
5. **Disagreeing with people is not being wrong.** A blind expert preferred the people's coding 51.5 % of the times and the models' 48.5 %, although models and people agreed much less (Jaccard .30) than people among themselves (.52) [Liu26]. It is one expert and one codebook, on education and not on discourse.

## 4. Which procedures improved the result

| Procedure | Evidence | Verdict |
|---|---|---|
| One code per request | GPT-4 with nine codes: mean κ .68 with one code per request, .60 with the whole codebook in one [Dun24] | Helps. One study, one codebook |
| Asking for the reason, before the code | Mean κ .68 with it and .59 without; .46 with neither the reason nor separate codes [Dun24]. Definitions plus step-by-step reasoning raised fully correct explanations of implicit meaning from 21 to 27 % and lowered wrong ones from 39 to 33 % [Pac25]. No effect in another task [Kas26] | Helps, or does no harm |
| Definitions of the categories | Without the guidelines F1 fell from .20 to .11 in one model and from .25 to .20 in another, when marking errors in generated texts [Kas26]. In a small model, every removal of parts of the codebook lowered F1 (from .53 to between .20 and .46). But small models leaned on the everyday meaning of the label more than on its definition, and changed answers when the order of the categories changed [HK26]. Adding role, task, steps, context and format took one keyword task from 5 to 16 points out of 20 [Li24] | Necessary, and to be tested: a definition may be ignored |
| Position and wording | What comes first in a definition, and what says what to do, was followed better than what comes last or forbids [Dun24] | An observation of its author, not a measurement |
| Examples | Helped in general when judging presuppositions [Atw25]; no significant gain when explaining implicit meaning [Pac25]; better for one model and worse for another [Kas26]; got in the way with long passages [Dun24] | Depends on the code: try them |
| Saying explicitly whose voice counts | Without it, quoted speech went to the author [CG26] | Necessary |
| Allowing "none" | Without it GPT-4 forced categories; with it, 51 % of 474 comments fell outside them [Bre25] | Necessary, and to be counted |
| More context | People understood 75 % of implicit contents from the sentence alone and 88 % with four sentences before it; more did not help [Pac25] | Four sentences |
| Several runs of one model | Shows what is unstable; does not correct what is stable and wrong [CG26] [Liu26] | For ordering the review |
| Several models | People also assigned a code in 12 % of cases when one model of five had, and in 63 % when all five had. But 32 % of people's codes were given by no model [Liu26] | For ordering the review, not as proof |
| Written rules where a rule exists | 30 to 38 points of F1 over the model alone [Vas26]. The same authors wrote rules and codebook, which favours the rules | Helps |
| Literal evidence for each label | A study that did not keep the evidence could not be audited afterwards [AMA26] | Necessary |
| Review by people after seeing the labels | Changes the labels towards the model's [SRK25]. On speed the studies differ: from 152 to 41 seconds per tweet in one [Sah25], no gain in the experiment with a control [SRK25] | Useful for work, not for validation |
| Hiding the source | Telling the model to ignore it did not work [VVD25]. Saying that the author was from China lowered four models' rating of the same texts, by 24 % in one of them on international politics [GS25] | Hide it, do not ask |

## 5. What the guidelines ask to report

GUIDE-LLM [GUI26] has 14 required items for behavioural science. COREQ+LLM [COR26] extends the COREQ list for qualitative research with 31 items in 7 groups, after two rounds with 141 and 115 experts. It is a preprint. Its authors reviewed 149 health studies, and most did not give details of the instructions, versions, parameters, validation or oversight.

| Asked for | GUIDE-LLM | COREQ+LLM | The program's exported report today |
|---|---|---|---|
| What the model was used for, and how far on its own | A.1, A.2 | role of the model, interaction with people | Not stated |
| Exact model, provider, version, dates | B.1 | model, reason, version | Not stated |
| Access: interface or program, conversation or separate calls | B.2 | access, infrastructure, session context | Not stated |
| Settings and number of runs | B.3 | parameters | Not stated |
| Adaptation and memory | B.4, B.5 | context reused | Not stated |
| Exact instructions | C.1, C.2 | instructions, their language, development and testing | Only the names of those that were edited |
| Personal data | D.1 | privacy, consent | Not stated |
| Validation by people: who, sample, before or after seeing the output | E.1 | validation, variability, reflexivity | Counts of accepted, corrected and rejected |
| Treatment of malformed answers | E.2 | processing of the data | Discarded quotations, yes; repeated answers and replaced codes, no |
| Code | F.1 | | Not stated |
| Funding and interests | G.1 | | For the researcher to add |

Other advice found: repeat the annotation, give all outputs, state the rule for ties, the version and the date [VVD25]; keep raw answers and report how many broke the format [Fan26] [F, parts]; keep the evidence, the dates and the retries [AMA26]. The policies of journals are in note 05.

## 6. The program today, stage by stage

**Already well covered.** Literal quotations checked one by one, figures calculated by the program, the hypothesis hidden until the end, a rival reading for each finding and silences searched in the text. Several published studies lack them. `METODO.es.md` also says openly that the second coding measures stability and not accuracy, that the critical examination is done by the same model, and that no study has validated the categories.

| Stage | Today | Gap |
|---|---|---|
| Coding, instructions (`coding.md`) | One request fills fourteen fields for each proposition. Presupposition comes with its test (it survives negation) and the topos with its structure. The voices and the cells of the square carry a short gloss; the 36 devices and the 18 topoi are bare names. Five warnings close the text, all as things not to do | No definition of any device. Several names mean something else in everyday use (`burden`, `detail`, `norm`, `example`), and `burden` is both a device and a topos with the same label |
| Coding, shape of the answer (`templates.py`) | The example arrives filled in: `"voice": "author"`, `"square": "us_good"`, `"code": "lexicalization"`. In devices and topoi the code is written before the reason | The other stages list the options instead. A filled-in example can act as a default |
| Coding, euphemism | Warns against calling any mild word a euphemism | The documented error is the opposite: harsh, explicit words [CG26] |
| Coding, dehumanisation | The screen asks about it and a marker counts it | The full analysis has no such code (`schema.DEVICES`) |
| Coding, voice | Five values. `schema._code` turns a missing or unknown one into `author` without a trace | The error goes in the worst direction, and nobody sees it |
| Coding, implicit meaning | Content, trigger and type. The parser already hands over the triggers it finds, as cues (`engine._hints`) | `engine._verify` checks quotations and devices, not the trigger, which may even be empty. Two previous sentences are shown at the start of a segment, not four. The "Data" tab gives totals and percentages |
| Coding, source | `engine._build_coding` sends the name of the document, a line with who speaks, roles, genre, date, place and occasion, and the research question | The source cannot be hidden. A leading question works as a hypothesis |
| Second coding | One segment in five; compares voice, act, schema and square (`engine._accept_recode`, `tables.coding_consistency`). None when an assistant does the work | Leaves out devices, implicit meaning, topos, side and evaluation. The figure changes with each correction of the researcher: `METODO.es.md` advises writing it down first |
| Findings | 8 to 12 are asked for, and five on three levels are required, whatever the length of the text | No level for the headline and the order of the text (superstructure) |
| Ideology | At least one ideology, or it is noted as a flaw (`quality.no_ideology`) | "None" is not a possible result |
| Critical examination | The same model reviews findings, ideologies, relations and silences | It does not review the codings on which they rest |
| Failed parts | They are counted | The reason is lost (`engine.fail_segment`) |
| Review by the researcher | Accept, correct or reject, with the model's codes in view and already selected in the form. A correction overwrites them (`engine.update_proposition`) | The form leaves out devices, implicit meaning and topos: a false euphemism can only be removed by rejecting the whole proposition. No blind sample. What the model had said is lost |
| Report | Framework, coverage, review, consistency, discarded items | Does not say that a model did the reading, nor which one. It says "a researcher reviewed" also when the decision came through the assistant's tool |

The screen already solves two of these. It keeps who answered, and the answers of a model that a person changes count as revised and leave the agreement between raters.

## 7. What this changes in the program

In order of priority. Group A comes first because it changes no analysis and corrects what can mislead today. Instructions and texts exist in Spanish and English: each change goes in both.

### A. What the program says about itself, and what the researcher can do

**1. Say in the report who read and who reviewed.**
- What: a paragraph in "Method and scope" with the model, provider, settings, dates and number of requests, repeated ones apart; that the program set the tasks, checked the quotations and did the arithmetic; and its own version. When an assistant did the work, the model it declares, marked as declared and not verified. The instructions used, as an annex. Reviews made on the page apart from those made through the assistant. The flaws that remain in findings and ideology: today only those of the written sections reach the exported report.
- Why: it is what both guidelines ask first, and an exported report can now be taken for the work of a person. `METODO.es.md` already gives researchers a paragraph with these data and tells them to take them from the report and from their notes. The report does not have them. The instruction `essay.md` forbids mentioning the program, which is right for the prose and leaves the method section as the only place.
- Source: [GUI26] items A.1 to C.2 and E.1; [COR26]; [Fan26].
- Where: `cda/report.py`, function `build`, after `report.method`; new keys in `messages.json`, and `report.reviewed`. For the flaws, the `problems` saved with the stages `findings` and `ideology`, which `build` does not read. The study keeps only the name of the preset (`StudyConfig.preset`), whose content can change later. Save at the start what `execution.snapshot_model_preset` returns (provider, model, reasoning, parameters; never the credential fields). The version is in `versioning.software_version`. For assistants, a field for the model in `start_critical_analysis` or `submit_analysis_task` (`studio/mcp_tools.py`), because the protocol can give the name of the client but not of the model. For reviews, their origin in `engine.update_proposition`. On the page, the row `reliability.model` (`views.js`, `methodOf`).
- Check: export one study made by each route in the four formats, and fill in GUIDE-LLM A.1 to E.2 with the report alone.

**2. An unknown voice must not become the author's.**
- What: add `unclear` to the voices and make it the default. Count, for each field, how many codes were missing or unknown and were replaced, and show it beside the discarded devices. In the shape of the answer, list the options instead of a filled-in example.
- Why: it is the most serious mistake in this kind of analysis, models make it, and default labels go unnoticed by reviewers. The tables take `author` and `endorsed` as the text's own voice, so the mistake moves the percentages too.
- Source: [CG26], [AMA26], [Bre25]. Note 09 found the same weak point elsewhere.
- Where: `cda/schema.py` (`VOICES`, `_code`, `Proposition.voice`), `cda/templates.py` (`coding`), `engine._accept_segment`, `codes.json`, `coding.md`, `reliability.*` in `studio.json`. `tables.OWN_VOICES` stays as it is.
- Check: a test in which an answer without voice, and another with an invented one, give `unclear` and a count of two; and twenty passages with quoted speech, coded by hand first.

**3. Let the researcher correct the most doubtful codes, and keep what the model had said.**
- What: devices, implicit meaning and topos in the correction form, with the same literal check as in the coding. The model's own coding, saved beside the correction. The stability figure, calculated with the original.
- Why: euphemism and presupposition have the worst results in section 3, topoi have none, and these are the only codes that cannot be corrected. Without the original nobody can say afterwards how much was corrected, or of what kind.
- Source: [CG26], [Gar26]; [AMA26] on what cannot be audited later; [GUI26] items E.1 and E.2.
- Where: `evidence.js`, function `correction`; `engine.update_proposition`, which already accepts those fields but does not check that the form is in the text; `engine.consistency`.
- Check: a test that removes one device: the proposition stays, the original is kept and the stability figure does not move.

**4. A sample coded without seeing the model.**
- What: a task in the studio that shows some segments, chosen at random, without any coding, and compares afterwards.
- Why: only this gives a figure that can be called agreement with a person. Suggestions already marked on the screen are the strongest form of influence, and that is how the present form shows them. The guide recommends the blind sample; the program does not offer it.
- Source: [SRK25], [AMA26], [GUI26] item E.1.
- Where: `tables.coding_consistency` already compares two codings of the same segments, and the screen already hides the answers of others until one finishes (`screening.concealed`). What is missing is the form and its storage. `report.reviewed` should add that the review was done with the coding in view.
- Check: code three segments by hand, and confirm that neither the page nor the data it receives contain the model's coding before finishing.

### B. The coding

These change the results, so each one needs the same test: a fixed set of passages chosen by hand, before and after, three runs each.

**5. Define the codes that fail.**
- What: beside each code, and not at the end of the text, one line that says what it is and one that says what it is not. Add `dehumanization` to the devices. Keep `burden` only as a topos, and rename the devices whose everyday meaning misleads. In devices and topoi, ask for the form and the reason before the code. Suggested wording:

| Code | It is | It is not |
|---|---|---|
| voice | Who would have to answer if someone objected to the sentence? Another person: `quoted`. Another person whom the text supports: `endorsed`. Someone the text contradicts: `denied`. The passage does not say: `unclear` | The author's, just because there are no quotation marks |
| euphemism | The form is milder than the plain word for the same thing. Write that plain word in `alternative` | A word for which you cannot write a plainer one. An explicit word for killing never is |
| dehumanization | People described as animals, diseases, disasters, objects or a mass without individuals (as in the screen) | A hostile name, an insult or an accusation alone |
| agent_omission | Someone acts, and neither the sentence nor its context says who | A subject left out that the context recovers |
| metaphor | The word has a more basic, concrete meaning than here, and is understood by comparison (note 01, section 6) | A literal use, or a worn-out expression that the text does not extend |

- Why: definitions help, what is said first and as an action is followed better, and models lean on the everyday meaning of a label.
- Source: [Dun24], [HK26], [Kas26], [CG26]; on reason before code, also Tam et al. [03].
- Where: `coding.md`, `cda/templates.py` (`coding`), `cda/schema.py` (`DEVICES`), `codes.json`.
- Check: thirty passages, half of them false friends (harsh words that are not euphemisms, insults that are not dehumanisation). Then the test of [HK26]: give a code a neutral name and see whether the answers hold. If they do not, the model is reading the label and not the definition.

**6. Implicit meaning: found by rule, judged by the model, never counted.**
- What: ask the model to go through the presupposition triggers that the parser finds and say, for each one, whether something is taken for granted and what. Mark apart those that only the model finds. Check that every trigger is in the segment, as is done with devices. Ask for the negated sentence, so that a person can repeat the test. Show four previous sentences instead of two. On the "Data" tab, remove the totals or say that they are not stable.
- Why: two models find different triggers, while judging one already pointed out goes better. The measures are not the same, so the comparison is rough.
- Source: [Gar26], [Atw25]; [Vas26] on dividing the work between rules and model; [Pac25] on the four sentences. That the combination works better in CDA is an inference.
- Where: `engine._hints` (it stops at eight forms of each type), `engine._verify`, `engine._build_coding` (block `previous`), `schema.Implicit`, `coding.md`, `views.js` (function `data`).
- Check: a test with an invented trigger; two runs on the same text and the share of triggers in common, before and after.

**7. Measure stability where the coding is fragile.**
- What: keep also devices, implicit meaning, topos, side and evaluation in the second coding, and compare sets by the share in common. Show first to the researcher what changed between the two codings. Allow another model for the second. For studies made by an assistant, offer a second coding in a new conversation.
- Why: today's table leaves out the codes that repeat worst in the literature and may give a false calm.
- Source: [Gar26], [CG26], [Liu26].
- Where: `engine._accept_recode`, `tables.coding_consistency`, `engine.create` (it turns the second coding off for assistants), `report.field.*`, `reliability.field_*`.
- Check: a test with two codings that differ only in devices.

**8. Code without knowing who speaks.**
- What: an option in "New analysis" that leaves the name of the document and of the speaker out of the coding, and gives them again from the findings on. For the screen, the same. In the help of the research question, ask for a neutral wording, because it travels with every segment.
- Why: the name moves the evaluation, and asking the model to ignore it does not work. Against: context is part of the theory, and [Pac25] proposes adding who the politician is to understand what is implicit, without having tested it. So it should be an option and not the rule.
- Source: [VVD25], [GS25]. The analysts in [CG26] did not know the source either.
- Where: `engine._build_coding` and `_context_line`; `cda/screening.py` (`task` sends author, date, genre and source); `compose.*`, `compose.question_help`.
- Check: the same ten texts with the real name, without it and with the opposite party's; count how many evaluations and square cells change.

**9. Try a request of their own for the fragile codes.**
- What: after the first coding, a second request for each segment, only for devices, implicit meaning and topos, on the propositions already accepted.
- Why: separate requests did better than the whole codebook at once, and today one request fills fourteen fields. Against: it is one study, and the requests for coding nearly double.
- Source: [Dun24].
- Where: `engine.pending`, a new task with its own check, `schema.SegmentCoding`, `coding.md` in two parts, `engine.estimate`.
- Check: the thirty passages of proposal 5 both ways, with the cost beside. Adopt it only if the difference is clear.

### C. What the analysis covers

**10. Check the square with a rule.**
- What: compare each square cell with the side and the evaluation of its actors, and list the propositions that contradict each other (for example, "emphasises our good things" without any positive actor on our side). In the instruction, ask also for what is said in favour of Them. Today it only warns about what is mitigated of Us.
- Why: where a rule exists it does better than the model, and positive evaluation is what models miss most, which empties two of the four cells.
- Source: [Vas26], [Dob26].
- Where: `tables.proposition_tables`, after `consolidate`; `coding.md`.
- Check: a test with a contradictory proposition; the number of contradictions in studies already made.

**11. Say what must be reread.**
- What: beside each level, a fixed sentence: what has been measured elsewhere and what to do. For example: headline and general tone, a sample; agents and voice, those quoted in the report; euphemism, dehumanisation, irony and presupposition, all.
- Why: the errors are not spread evenly. Note 09 proposes the same from other data.
- Source: section 3.
- Where: `reliability.*` and `report.*`.
- Check: a linguist reads the report and says which passages they would reread.

**12. Add the superstructure.**
- What: a ninth level for headline, lead, order and what is left for the end; and a question on the purpose of the headline when the text has one.
- Why: it is one of van Dijk's three structures, and the level where the better model of the pilot did best.
- Source: [CG26]. A headline alone does not say who is quoted [Sob26]: read it with the text.
- Where: `schema.LEVELS`, `cda/templates.py` (`findings`), `codes.json`, `findings.md`.
- Check: ten news items with their headline.

**13. Allow "none".**
- What: accept an analysis without ideologies when it gives the reason, and scale the quotas to the length of the text.
- Why: forcing categories fills them with what does not belong there. This is an inference from another task. Today a text of one page is asked for 8 to 12 findings, 4 to 8 silences and 3 to 6 arguments, and with fewer than five findings, or without any ideology, the page lists a flaw.
- Source: [Bre25].
- Where: `quality.check_ideology`, `quality.check_findings`, `findings.md`, `silences.md`, `ideology.md`.
- Check: a neutral text, such as a recipe or a timetable, must be able to end without ideology or flaws.

**14. Name things, and keep the reason of a failure.**
- What: tell the analyst that softening a harsh passage is as wrong as exaggerating it. When a part fails, keep why (refusal, format or connection) and say in the report which parts were not read.
- Why: models avoid naming racism and may refuse. Refusals would fall on the harshest passages, so the gap they leave would not be random.
- Source: [Bre25], [BK24].
- Where: `coding.md`; `engine.fail_segment`, which `runner._receive` calls with the detail at hand and does not pass it; `reliability.failed`, `report.coverage`.
- Check: a public text with explicit insults: no failed parts and the insults named.

## 8. What this changes in the review and in the paper

**In the review (`REVISION.es.md`).**
- 8.1, pilot with van Dijk's framework: there are two models, not one. The range .67 to .97 is GPT-4o's; with both it goes from .40 to .97. Add that the analysts hardly agreed at the lowest level, so the reference is weak there.
- 8.1, Garofalo: add presupposition (overlap 4.35 %, κ .05) and the blind check of the frames by the author (79 and 67 %).
- 8.1, Atwell et al.: add the figures of section 3.2, and that they measure judging a presupposition, not finding it.
- 8.1, Gambetta Abella et al.: add the figures, and that the whole file was given at once, without coefficient or agreement between people.
- 8.1, add: Paci et al., Vallejo Vera and Driggers, Al Mufarreh and Asiri, Breazu et al., Dobranić et al., Sobhy, and Imamovic et al. (2026).
- 8.1, last paragraph: it still holds for topoi. Widen it: nothing found either on legitimation, van Leeuwen's actors or the ideological square.
- 8.2: the false inferences are a finding of Curry et al. (2024) that Gillings et al. report. Their own three warnings are text without a situation, authorship that cannot be traced, and homogenisation. The text says 2024 and the list of references 2025.
- 8.3, new rows: many codes in one request (Dunivin 2024), definitions that the model ignores (Halterman and Keith), the name of the speaker (Vallejo Vera and Driggers; Germani and Spitale), forced categories (Breazu et al.), and review with the labels in view (Schroeder et al. 2025).
- 9: the experiment of Schroeder et al. (2025) is the best support for the blind sample. Liu, A. et al. (2026) is not in the review: add it.
- 11: name the items of GUIDE-LLM and COREQ+LLM. "The researcher must add the model" should become something the program does.
- Table of readings: Garofalo and Gambetta Abella et al. go from abstract to full text; Gillings et al., from parts to full text; Feuerriegel et al., to checklist read and article not read.

**In the guide (`METODO.es.md`).** It says that the flaws that remain are in the report. Those of findings and ideology are only on the page (proposal 1): correct the program or the sentence.

**In the paper on the screen.**
- Two models that agree are not a validation. Cite [Sob26], [Liu26] and [AMA26], and keep the study with people as the main pending step. In it, people must not see the model's answers first [SRK25].
- The texts of the test were screened without their source. In the program, `screening.task` sends author, date, genre and source when they are filled in, and the name of the document. Hide them, or say in the paper that the conditions differ.
- That "missing voices" and "power of the speaker" are the least reliable questions fits the literature: codes about what is not said need people [Liu26].
- Analysts agree little on dehumanisation (κ .29) [CG26]. The strict definition of that question should be quoted in full.
- Fill in GUIDE-LLM as an annex.

## 9. Not found, not read, in doubt

- **Not found.** Any measure of topoi, legitimation, van Leeuwen's categories or the square by models against people. Any study in Catalan. In Spanish, two studies that measure something, neither with agreement between analysts. In CDA, any comparison between one request for everything and one question at a time (there is one outside it [Dun24]). Two of the seven contributions to the special issue.
- **Not read.** DeJeu, Hidalgo-Tenorio and Castro-Peña, and Su and Ye (metadata only); all the articles of the special issue (abstracts only); the article of GUIDE-LLM (its checklist was read); the guide that Dunivin published in 2025 (the figures here are from the preprint of 2024).
- **Printed figures that do not fit.** In [CG26] some values of α for euphemisms are below −1 (−1.566 for the analysts). In [Dob26] one F1 is .488 in a table and .478 in the text. In [Gar26] it is not explained how an overlap of 4.35 % and 172 pairs in the same passage fit together.
- **Limits of transfer.** [Pac25], [Dob26] and [HK26] tested small models, and [Atw25] open ones. In [SRK25] the annotators were hired online, not trained analysts. [GS25] measures how far a model agrees with a text, not how it analyses it. [Dun24] has one author and one codebook. [Liu26] is about teaching, [VVD25] about political statements and [Vas26] about emergency plans. [Liu26], [Ima26], [Sob26], [Vas26], [Li24], [PM25], [Dun24] and [COR26] are preprints or were read as such, and two authors of [Liu26] work for the company of the platform studied.
- **Bravo-Mancero et al. (2024)** [F] used ChatGPT with van Dijk's scheme on four news texts on the raid of the Mexican embassy in Quito. The instructions were written by ChatGPT and differed for each outlet. There is no version, date or comparison with a human reading, so it documents a use and measures nothing.

## 10. References

- [AMA26] Al Mufarreh, R. and Asiri, Y. (2026). Bridging theory and automation: A large language model pipeline for Arabic discourse annotation. *Languages, 11*(12), 264. https://doi.org/10.3390/languages11120264 [F]
- [Atw25] Atwell, K., Simons, M. and Alikhani, M. (2025). Measuring bias and agreement in large language model presupposition judgments. In *Findings of the Association for Computational Linguistics: ACL 2025* (pp. 2096-2107). https://doi.org/10.18653/v1/2025.findings-acl.107 [F]
- [BD26] Badola, A. and Dehghan, E. (2026). Beyond 'hallucination': Generative AI, discourse and the phantasmic infrastructure of meaning-making. *Discourse & Society*, online 14 December 2026. https://doi.org/10.1177/09579265261512771 [A]
- [BK24] Breazu, P. and Katsos, N. (2024). ChatGPT-4 as a journalist: Whose perspectives is it reproducing? *Discourse & Society, 35*(6), 687-707. https://doi.org/10.1177/09579265241251479 [F, large parts]
- [Boj25] Bojić, L., Zagovora, O., Zelenkauskaite, A., Vuković, V., Čabarkapa, M., Veseljević Jerković, S. and Jovančević, A. (2025). Comparing large language models and human annotators in latent content analysis of sentiment, political leaning, emotional intensity and sarcasm. *Scientific Reports, 15*, 11477. https://doi.org/10.1038/s41598-025-96508-3 [F, parts]
- [Bra26] Brancaccio, M. (2026). Silenced by design: Marginal voices and algorithmic bias in AI-generated climate discourse. *Discourse & Society, 37*(6), 1191-1210. https://doi.org/10.1177/09579265261449258 [A]
- [Bre25] Breazu, P., Schirmer, M., Hu, S. and Katsos, N. (2025). Large language models and the challenge of analyzing discriminatory discourse: human-AI synergy in researching hate speech on social media. *Journal of Multicultural Discourses, 19*(3), 157-175. https://doi.org/10.1080/17447143.2025.2476967 [F, large parts, in the preprint arXiv:2408.05126; the published version was not read]
- [CFP25] Critical Discourse Studies and GenAI: call for papers (2025). ECREA. https://ecrea.eu/page-18206/13479174 [web page]
- [CG26] Cristiano, F. and Giovannetti, E. (2026). Can large language models support critical discourse analysis? A pilot experiment. *Umanistica Digitale*, (24), 47-65. https://doi.org/10.60923/issn.2532-8816/23143 [F]
- [COR26] Fehring, L., Frings, J., Rust, P., Kempny, C., Thürmann, P., Tamerler, E. and Meister, S. (2026). Reporting of qualitative research using large language models (COREQ+LLM): A Delphi-based extension of the COREQ reporting guideline. medRxiv, 5 October 2026. https://doi.org/10.64898/2026.10.01.26364479 [F]
- [Dob26] Dobranić, F., Munda, T., Pejić, O., Gorjanc, V., Šmajdek, U., Bordon, D., Lenardič, J., Konovšek, T., Pahor de Maiti Tekavčič, K., Bohak, C. and Fišer, D. (2026). Approaches to analysing historical newspapers using LLMs. arXiv:2603.25051v2. [F]
- [Dun24] Dunivin, Z. O. (2024). Scalable qualitative coding with LLMs: Chain-of-thought reasoning matches human performance in some hermeneutic tasks. arXiv:2401.15170v2. [F, parts]
- [Fan26] Fang, Q., van Kesteren, E.-J. and Garcia Bernardo, J. (2026). A methodological guide on using large language models for reproducible text annotation in the social sciences and humanities with Python and R. arXiv:2604.09638v3. [F, parts]
- [Feh26] Feher, K., Gackowski, T. and Zaman, B. (2026). How generative AI reconfigures discursive power: Prompt governmentality, synthetic intertextuality, and simulative authority. *Discourse & Society*, online 14 December 2026. https://doi.org/10.1177/09579265261512766 [A]
- [Gam26] Gambetta Abella, L., Abdala, A. and Huertas Rehermann, A. (2026). La agentividad del analista crítico del discurso frente a ChatGPT: un estudio comparativo a partir del #casoAstesiano en Uruguay. *Texto Livre, 19*, e63166. https://doi.org/10.1590/1983-3652.2026.63166 [F]
- [Gar26] Garofalo, G. (2026). Hacer visible lo implícito: la construcción discursiva del acusado en sentencias sobre chemsex mediante marcos, presuposición e IA generativa. *Círculo de Lingüística Aplicada a la Comunicación, 107*, 151-168. https://doi.org/10.5209/clac.108775 [F]
- [GC26] Giovannetti, E. and Cristiano, F. (2026). Exploring the use of large language models in critical discourse analysis: A consensus-based pilot study. In *Proceedings of the Language Resources and Evaluation Conference*, workshop LLMs4SSH (pp. 18-22). https://doi.org/10.63317/46h2k27ufevn [F]
- [GJ25] Gillings, M. and Jaworska, S. (2025). How humans and machines identify discourse topics: A methodological triangulation. *Applied Corpus Linguistics, 5*(1), 100121. https://doi.org/10.1016/j.acorp.2025.100121 [F]
- [GJ26] Gillings, M. and Jaworska, S. (in press). AI vs. corpus-assisted approaches: on using ChatGPT in critical discourse studies. *Discourse & Society*. https://centaur.reading.ac.uk/132023/ [A]
- [GKM25] Gillings, M., Kohn, T. and Mautner, G. (2025). The rise of large language models: challenges for Critical Discourse Studies. *Critical Discourse Studies, 22*(6), 625-641 (online 11 July 2024). https://doi.org/10.1080/17405904.2024.2373733 [F]
- [GS25] Germani, F. and Spitale, G. (2025). Source framing triggers systematic bias in large language models. *Science Advances, 11*(45), eadz2924. https://doi.org/10.1126/sciadv.adz2924 [F, parts, in arXiv:2505.13488v1]
- [GUI26] Feuerriegel, S., Barrie, C., Crockett, M. J., et al. (2026). A reporting checklist for large language models in behavioural science. *Nature Human Behaviour, 10*(7), 1182-1186. https://doi.org/10.1038/s41562-026-02492-7 [M]. Its checklist, GUIDE-LLM 1.0, https://llm-checklist.com/ [F]
- [Har26] Hart, C. (2026). Using generative AI to investigate the multimodal representation of refugees and migrants. *Discourse & Society, 37*(3), 470-502. https://doi.org/10.1177/09579265251378665 [A]
- [HK26] Halterman, A. and Keith, K. A. (2026). Codebook LLMs: Evaluating LLMs as measurement tools for political science concepts. *Political Analysis, 34*(2), 188-204. https://doi.org/10.1017/pan.2025.10017 [F, parts, in arXiv:2407.10747v2]
- [Ima26] Imamovic, M., Knierim, A. C. K., Pitroda, K. and Lapshinova-Koltunski, E. (2026). Challenges in annotations by humans and LLMs: A case study of evaluative language. arXiv:2607.28119. [F]
- [Kas26] Kasner, Z., Zouhar, V., Schmidtová, P., et al. (2026). LLMs as span annotators: A comparative study of LLMs and humans. In *Proceedings of the First Workshop on Multilingual Multicultural Evaluation*. https://doi.org/10.18653/v1/2026.mme-main.1 [F, parts, in arXiv:2504.08697v4]
- [KK26] KhosraviNik, M. and Kermani, H. (2026). Introduction: Generative AI as object, condition and method of analysis–new trajectories for critical discourse studies. *Discourse & Society*, online 19 December 2026. https://doi.org/10.1177/09579265261512772 [A]
- [Li24] Li, B., Wang, H. and Groom, N. (2024, revised 2026). TACOMORE: Exploring a replicable prompting protocol for LLM-assisted corpus analysis. arXiv:2412.10139v2. [F]
- [Liu26] Liu, A., Esbenshade, L., Xiao, M., Tian, V., Zhang, Z., He, K. and Sun, M. (2026). Agreement is not quality: Blind expert verification of human and LLM qualitative coding when human consensus is not ground truth. arXiv:2607.28890. [F]
- [Pac25] Paci, W., Panunzi, A. and Pezzelle, S. (2025). They want to pretend not to understand: The limits of current LLMs in interpreting implicit content of political discourse. In *Findings of the Association for Computational Linguistics: ACL 2025* (pp. 15569-15593). https://doi.org/10.18653/v1/2025.findings-acl.804 [F, in arXiv:2506.06775]
- [Pan26] Pang, T. T.-Y. (2026). When AI tells feminist stories: A corpus-assisted critical discourse analysis of feminism representations in large language models. *Discourse & Society*, online 17 December 2026. https://doi.org/10.1177/09579265261513156 [A]
- [PM25] Prahallad, L. and Mamidi, R. (2025). Analyzing biases in political dialogue: Tagging U.S. presidential debates with an extended DAMSL framework. arXiv:2505.19515v2. [F, parts]
- [Pog26] Poggi, I., Scaramella, T., Violini, S., Careri, S., Epure, M. D. and Dragoni, D. (2026). The ten minutes that shocked the world—Teaching generative AI to analyze the Trump–Zelensky multimodal debate. *Information, 17*(2), 136. https://doi.org/10.3390/info17020136 [F]
- [PP26] Periñán-Pascual, C. (2026). The use of generative artificial intelligence for interpreting emotions in corpus-based critical discourse analysis. *Corpus Pragmatics, 10*(1), 17. https://doi.org/10.1007/s41701-025-00203-7 [A]
- [Rob26] Robinson, E., Malla, R. and Camargo, C. Q. (2026). Agreement helps, disagreement matters: Scaling framing function annotation with large language models. *Social Science Computer Review*, online 30 October 2026. https://doi.org/10.1177/08944393261501889 [A]
- [Sah25] Sahitaj, A., Sahitaj, P., Solopova, V., Li, J., Möller, S. and Schmitt, V. (2025). Hybrid annotation for propaganda detection: Integrating LLM pre-annotations with human intelligence. In *Proceedings of the Fourth Workshop on NLP for Positive Impact* (pp. 215-228). https://doi.org/10.18653/v1/2025.nlp4pi-1.18 [F, parts, in arXiv:2507.18343]
- [San26] Santra, S., Shukla, S. and Chattopadhyay, N. (2026). The generative AI's 'burden' in constructing society: A multimodal critical discourse analysis. *Discourse & Society*, online 22 December 2026. https://doi.org/10.1177/09579265261512773 [A]
- [Sob26] Sobhy, A. (2026). Framing by wording, framing by selection: A large-scale two-dimensional audit of French news headlines, 2022-2025. arXiv:2609.28487. [F, parts]
- [SRK25] Schroeder, H., Roy, D. and Kabbara, J. (2025). Just put a human in the loop? Investigating LLM-assisted annotation for subjective tasks. In *Findings of the Association for Computational Linguistics: ACL 2025* (pp. 25771-25795). https://doi.org/10.18653/v1/2025.findings-acl.1323 [F, parts, in arXiv:2507.15821v1]
- [Szc25] Szczepanik, R. J. (2025). The limits to growth(ism) in ChatGPT—corpus assisted discourse studies in AI-generated texts. *Discourse & Society, 36*(6), 946-965. https://doi.org/10.1177/09579265241308585 [A]
- [Vai26] Vaiannis, E. (2026). 'More profound than fire or electricity': The role of analogies in legitimizing ChatGPT's revolutionary nature. *Discourse & Society, 37*(2), 315-336. https://doi.org/10.1177/09579265251344630 [A]
- [Vas26] Vasileiou, S. L. and Derendiaeva, O. (2026). Discourse-aware policy analysis with argumentation: A hybrid LLM-symbolic framework for disaster governance. arXiv:2607.13260. [F, parts]
- [VVD25] Vallejo Vera, S. and Driggers, H. (2025). LLMs as annotators: the effect of party cues on labelling decisions by large language models. *Humanities and Social Sciences Communications, 12*, 1530. https://doi.org/10.1057/s41599-025-05834-4 [F]

Cited without a key:
- Bravo-Mancero, J. A., Murillo-Pinos, A. S., Erazo-Tapia, C. P. and Palacios-Shinín, F. J. (2024). Inteligencia Artificial [IA] como herramienta para análisis crítico del discurso: caso incursión a la embajada de México - en Quito. *Revista Enfoques de la Comunicación*, (12), 93-132. No DOI found. https://revista.consejodecomunicacion.gob.ec/index.php/rec/article/download/193/667 [F]
- DeJeu, E. B. (2025). Can (and should) LLMs perform critical discourse analysis? *Journal of Multicultural Discourses, 19*(3), 188-195. https://doi.org/10.1080/17447143.2025.2492145 [M]
- Hidalgo-Tenorio, E. and Castro-Peña, J. L. (2025). The language of hate and the logic of algorithms: AI and discourse studies in analytical dialogue. *Journal of Multicultural Discourses, 19*(3), 176-187. https://doi.org/10.1080/17447143.2025.2504913 [M]
- Su, H. and Ye, J. (2025). Large language models for automating fine-grained speech act annotation: A critical evaluation of GPT-4o and DeepSeek. *Corpus Pragmatics, 9*(4), 463-482. https://doi.org/10.1007/s41701-025-00200-w [M]
