# How DiscourseLens analyses a text

This guide is for linguists. It says what theory the program follows, what happens in each stage of a study, what the program checks by itself and what only you can check. Spanish version: [METODO.es.md](METODO.es.md). The literature behind these decisions is reviewed, in Spanish, in [research/REVISION.es.md](research/REVISION.es.md).

## In one paragraph

A study is a fixed sequence of tasks. An analyst does the reading: a language model you connect, or an assistant such as Claude or ChatGPT through [MCP](MCP_SETUP.md). The program splits the text, states each task, checks that quotations are in the text, computes every table and stores the results. You decide the question and the context, review the coded passages and answer for the conclusions.

## The theory and why

### Van Dijk: discourse, cognition and society

The frame is the sociocognitive approach of Teun A. van Dijk. Discourse and society are not related directly, but through what people know and believe. The program keeps three things apart:

- **Ideology**: basic beliefs shared by a group.
- **Attitude**: the group's opinion on one issue, such as immigration or taxes.
- **What the text says**: propositions, each tied to a passage.

A study first builds a **context model**: genre, date, place, occasion, the action the text performs, who speaks and in which role, to whom, with what goals and what knowledge is taken for granted. Each item is marked with its origin: the text says it, you supplied it, a source says it, or it is the analyst's unverified background knowledge. What cannot be known is listed as unknown.

### Power is established outside the text

Domination is a relation between groups, not a feature of the words. A harsh text against those in charge and one against those who cannot answer look alike in form and do opposite things. That is why the context model carries a block on power, before any coding:

- what power the speaker has and how many people they reach;
- each group: whether it has less, equal or more power than the speaker, here and now, and whether it can answer in the same place;
- which right, resource or interest is at stake, and which norm protects it;
- the **orientation** of the text: it supports domination, resists it, stands with those who resist it, asks a power for accounts, is a dispute between equals, or cannot be told.

What the text says about who is in charge is what it represents, not evidence: the program does not accept a relation of power that rests on the text alone. Without a known relation, the orientation stays at "cannot tell". If it rests only on the analyst's general knowledge, the report gives it as provisional. **This is the block that you should most want to fill in yourself**, in the context notes, with facts and sources.

The coding receives who has power over whom, but not the orientation, so that it does not condition the reading.

The ideological reconstruction uses van Dijk's six-slot schema (identity, activities, goals, norms and values, group relations, resources) and the **ideological square**: stress Our good points and Their bad ones, play down Our bad points and Their good ones. The opposite moves (self-criticism, modesty, recognising and excusing the other) are added to those four, because texts of resistance and solidarity use them. No cell is compulsory: the program only asks for an explanation of those that the text itself repeats in three propositions or more. Populism, authoritarianism and polarisation are not accepted as names of ideologies: they are listed apart, as strategies, ways of exercising power or resources.

Ideologies are few, general and belong to a group, and one text seldom proves one. So the analyst says which group shares it, which attitudes of this text support it and what is known of that group outside it. If nothing is known, the report says so: it is a reading of this text. The analyst may also conclude that none can be established from this text, and why. That is a result, not a defect.

**Setting Us against Them is not the same as dominating.** An antiracist manifesto and an editorial against immigration can polarise equally. What sets them apart is who has power over whom. That is why each attitude and each argument says whether it supports domination or resists it, and only when the relation of power is known.

### From label to explanation

Saying that a text uses a metaphor is not analysing it. Van Dijk asks three things of every form, and here each finding has to give them:

1. **Which other forms it works with.** It must cite another passage, where the other form is.
2. **What it invites readers to picture, take as known or think.** It is what the text proposes. Whether readers accept it cannot be known by reading the text.
3. **What it does in society**: which group gains or loses, in which conflict, and whether that supports domination, resists it or neither. It must name an actor of the study or say that it cannot be established.

Each finding also notes what it takes as known, and whether it is known to all, held by one group, disputed, false or new. For what is disputed or false it must say who disputes it and with which source.

The program checks that all three are there, that the passage exists and that the group has a name. It cannot check that the explanation is good. The critical examination, the essay and the report receive the three steps.

`tests/examples/` has two invented texts: an editorial that supports domination and a protest leaflet that resists it. The texts and their complete analyses were made with Claude. They serve as an example and as a test of the program, not as validation. Both separate Us from Them in the same way. What tells them apart is who has power over whom.

### Manipulation is a judgement

Manipulation is not a device of language: the same forms serve honest persuasion. Van Dijk defines it by the situation. So the essay may use the word only if it answers four questions with passages: which power or access the speaker uses, why those who receive it cannot resist, whom it benefits and whom it harms, and in which specific event it happens. It must also say what a reader would need to know to resist. The answers are printed in the report. If they are missing, the text comes back.

### Practical argumentation

Political texts argue for doing something. For three to six main arguments, the analyst writes down the claim, circumstances, goal, value, means, warrant and weakest premise. This follows the premise scheme of Fairclough and Fairclough. Their critical questions are not run one by one: the weakest premise stands in for them.

### Social actors

Every proposition records its actors: name as used in the text, side (Us, Them, third, unassigned), role and evaluation from −2 to 2. Devices such as actor description, categorisation, agent omission and nominalisation are coded too. The parser adds the grammatical side: how often each actor acts or is acted upon. This is inspired by van Leeuwen's work on social actors, but it is **not** van Leeuwen's full network. Nor does the program code the four types of legitimation; it only marks legitimation and delegitimation as devices.

### Topoi with their warrant

A topos is a general rule that lets an argument pass from data to conclusion. Here a topos label alone is not accepted. It needs the data, the warrant (the "if…, then…" rule) and the conclusion. If one is missing, the program removes the topos. The list of names is closed (danger, burden, law, history and others).

## The stages of a study

| Stage | What the analyst does | What the program checks |
|---|---|---|
| 1. Context | Builds the context model, with the relation of power, from the list of documents, your notes and the opening of the text | That the relation of power is there, or said to be unknown, and does not rest on the text alone |
| 2. Coding | Codes every segment: literal quotation, proposition, voice, speech act, actors, schema category, square cell, issue, implicit meaning, devices, topos, alternative wording, salience | Quotations, devices, topoi and uncovered stretches |
| 3. Second coding | Codes one segment in five again (not in MCP studies) | Compares both codings |
| 4. Actors and issues | Groups names that refer to the same actor or issue and writes searches for each actor | That the searches are valid |
| 5. Findings | Sums up the text in one idea and says how it is reached: what is left out, generalised and built in. Writes 8 to 12 claims (fewer in a short text) about how the text builds its version of reality and explains each one in three steps | That the summary skips no segment; at least five findings from three levels (fewer in a short text), with two passages each, the three steps, an alternative and a rival reading |
| 6. Ideology | Schema, square, attitudes, ideologies, their relations and the arguments | That the slots and cells the text repeats are explained; that each ideology has a group, attitudes and a rival ideology, or that the reason for having none is given; a "central" ideology needs four passages from at least two thirds of the text |
| 7. Silences and surprises | Proposes what is missing but could be expected, with searches that would find it | Runs those searches on the documents |
| 8. Critical examination | Tries to prove each finding, attitude, square cell, argument, ideology, relation and silence wrong: keep, revise or drop. What is dropped does not reach the essay | That every item gets a verdict |
| 9. Report | Writes five sections: context and thesis; actors and agency; strategies and argumentation; ideological configuration; silences, counter-evidence and conclusion | Cited identifiers, length, number of citations, figures, empty formulas, excess hedging, devices named without explanation, piles of quotations, and the word "manipulate" without its four answers |
| 10. Hypothesis | Only if you gave one: confronts it with the finished analysis | Cited identifiers |

The quality checks are fixed rules. When an answer fails them, it comes back once with the reasons. The second answer is accepted, and the defects that remain are written into the report. These rules catch habits of weak analysis. They do not judge whether an analysis is good.

Points worth knowing:

- **Segments** are about 5,000 characters, cut between paragraphs or sentences. By default at most 80 are read. A longer corpus is sampled at regular intervals, and the report states how much was read.
- **How much is asked for** depends on the length. From 40 coded propositions on, everything is: 8 to 12 findings, up to 8 silences, up to 6 arguments and the whole report. With fewer, a proportional share is asked for, and never less than a quarter. The checks go down in the same measure. Those figures are our judgement, not a measurement.
- **A text may have no ideology.** A recipe or a timetable ends without one, and without defects, if the analyst explains why. The same holds for a text whose attitudes are not enough to prove any.
- **Parts not read.** If a segment fails several times, the study goes on without it. The report says which one it is and why it was not read: the model refused, the answer was of no use or the provider could not be reached. Models may refuse to read insults or threats, so a gap of that kind matters more than the others.
- **Coding without names** (optional, off at first). While coding and grouping actors, the name of the document, the name of whoever speaks and the context fields that repeat it are not given. The research question is left out too if it names them. From the findings on, everything is given again. The text is not touched: if it says who speaks, the analyst reads it. It does not exist in MCP studies, because the assistant has already read the context.
- **The examination** is done by the same model, or the same assistant, that wrote the analysis. It is a second look, not an independent judge. In an MCP study it happens in the same conversation.
- **Silences**: the program counts the matches of each proposed search and shows the counts to the examiner. It does not delete a silence by itself. Read the counts before repeating that something is absent.
- **Comparison**: without comparison documents, keywords are measured against general frequency lists. Claims about what is distinctive or missing are then weaker.

## How a quotation is verified

For each coded proposition the program looks for the quotation inside its segment.

- It compares letters and digits only. Case, spacing, punctuation and line breaks are ignored. Words are not: a changed, added or skipped word fails.
- The match must begin and end at word boundaries and have at least six letters or digits.
- What is stored and shown is the text of the document, not the analyst's copy.
- A quotation that is not found is returned once for correction. If it fails again it is discarded and counted in the report.
- A device whose exact form is not in the segment is discarded. If what is missing is the word that would trigger an implicit meaning, the word is removed and the meaning is kept. The program counts both cases.
- A code that is missing or not in the list is changed for a neutral value, and the report says how many there were. A voice that is not given stays as "not clear", never as the author's, and is left out of the counts of the text's own voice.
- If a third or more of a long segment has no proposition, the analyst is asked once to read that stretch.

In the report, each reference such as [P3.7] leads to the literal passage with its page or paragraph. P3.7 is the seventh proposition stored for segment 3.

**What this does not prove.** The words are in the text. It does not follow that the paraphrase is faithful, that the implicit meaning is really there, that the voice is right (the author's or a quoted one) or that the interpretation holds. Those are yours to check.

## How the hypothesis is withheld

The hypothesis you enter is not included in any task until the analysis and the report are written. Only then is it confronted with them, with one of four verdicts: holds, holds in part, contradicted, cannot be decided with this text.

This protects the program's tasks, not your conversation. If you tell the assistant your hypothesis in the chat, or ask it to create the study with the hypothesis, the assistant has seen it. For a blind reading, create the study in the studio and then let an assistant in a new conversation work on it, or do not state a hypothesis until the end. Your research question, unlike the hypothesis, is shown during coding.

## The second coding

When a connected model runs the study, one segment in five (at least two, in studies with three or more segments) is coded again from scratch. The program pairs the propositions of both codings that overlap in the text and reports:

- **detection**: how many propositions both codings found;
- for voice, speech act, schema category, square cell and topos: percentage agreement, Krippendorff's alpha and Gwet's AC1;
- the same for the side and the evaluation of the actors that both name alike. For evaluation, alpha takes the order into account (1 and 2 disagree less than −2 and 2) and AC1 is not given;
- for actors, devices and implicit meanings, of which each proposition may have several: the share in common, that is, what both codings pointed out of everything that either did. Implicit meanings are compared by the words that trigger them.

Each row says how many cases it compares. With fewer than five it is not calculated.

It measures whether the same method gives the same result twice. It does **not** measure whether the coding is right: one model can repeat the same error with great consistency. It is not inter-coder reliability between people. For that, code a sample yourself, blind, and compare.

The second coding does not exist in MCP studies, because the assistant would see its own first coding. The comparison uses the original coding, so your corrections do not change the figures. What was corrected with earlier versions did not keep the original.

## What the statistics are and are not

All figures are computed by the program, never by the model. The essay is checked against them: a number of two or more characters that appears in no table, quotation, context item or note of yours is flagged.

Two kinds of figures must not be confused:

1. **Counts of the coding** (actors, evaluations, devices, topoi, voices, the Us/Them contrast). The arithmetic is exact. The labels behind it are a model's judgements. Review them before quoting the figures.
2. **Counts of the text** (frequencies, keywords, collocations, concordances, grammar). They do not depend on the model. They do depend on the parser, the lists and the quality of the extracted text.

A figure is a reason to read, not a finding. In particular:

- A significance test assumes independent observations. Words in a text are not. The tests between groups therefore take one value per text, and differences among single texts are described without a test.
- With few texts no difference can come out firm, however large it is: with three texts against three, p never falls below 0.10. The program says so when it happens.
- Texts by one author, from one source or with nearby dates resemble each other, and the figures then look firmer than they are. The program warns when the groups follow each other in time and, in “Features and outcome”, when texts share an author or a source.
- A keyword found in fewer than three texts may belong to one text and not to the whole. The table marks it.
- With a single text, figures are descriptive. They say nothing about a discourse or a population.
- Effect size (Log Ratio) says how big a difference is. G² only says how much evidence there is that it is not chance.
- Readability formulas count word and sentence length. They say nothing about ideology or comprehension.
- Grammar marks for evaluation, metaphor, topos, mitigation and disclaimers are candidates to be read, not findings.
- Odds ratios, cut-off points and survival curves describe association in your texts. The outcome must have been judged independently of the features. In “Features and outcome”, texts under 100 words are left out unless you change it, and p is adjusted to the number of features.
- “First occurrence” counts all the texts, also those that end without the thing. The log-rank test and the hazard ratio compare something else: the rate among the texts still running.
- Texts drawn by lot let you say how common something is. Typical, odd or high-scoring texts do not. “Choose texts to read” draws them by a written rule.

In the program, each measure comes with its name, formula, how to read it, a caution and a source.

## The screen and the markers

Analysing a text well takes time. With many texts it helps to know which to start with. The program offers two aids, modelled on clinical nutrition: a short questionnaire, like those that detect the risk of malnutrition, and measures that are computed, like a blood test.

### Thirteen questions

Eleven add points. Each is answered with 0, 1 or 2, or “not applicable”: labelled groups, Us and Them, negative traits of a group, dehumanisation, visible and hidden agents, acts versus character, evaluation presented as information, missing voices, blame, threat, and what is taken for granted. The maximum is 22. The other two are on trial and add nothing: denying that there is discrimination, and praising or protecting a group while deciding for it. You can answer, or a connected model, or an assistant through MCP.

- **Every point carries its evidence.** It needs a literal quotation, which the program looks up in the text. For “missing voices” a note is enough, because the evidence is an absence.
- **Every answer with points says against whom, on what ground and who does it.** Against whom: the group that comes out worse, in the words of the text, or nobody in particular. The ground is the form of domination, from a closed list: racism and xenophobia, sexism, social class, religion, sexuality and gender identity, disability and health, age, nation and language, political ideas, or none in particular. The second form is only for attacks that join two. Who does it: the author, someone quoted and accepted, or someone quoted in order to reject what they say.
- **What a text quotes in order to reject adds no points.** It is counted apart, as “denounces”.
- **The power of each group is judged once per text.** Less, similar, more or cannot tell, only on the ground on which it is attacked, and with a reason, a place and a date. What the text says about a group is not evidence of its power.
- **You can answer without knowing whose text it is.** A box hides its author, source and name, and the screen records it.
- **Agreement is measured.** If two people screen the same texts, the program computes Krippendorff's alpha for each question. A model's answers that you have corrected do not count, because they no longer belong to either of you.

### The critical discourse thermometer

This is the name of the drawing that shows the result: the total and, always, its margin of error. A high total means that the text is worth reading in depth. A zero means that nothing was found with these questions. It does not say that a text is racist, manipulative or ideological. With fewer than eight applicable questions it is not compared.

- **The profile.** Each form of domination is isolated (one question with 1 point), repeated (two questions, or one with 2 points) or organises the text (at least two questions with 2 points), with the passages behind it. They are grouped by whether the attack goes against groups with less, similar or more power. Forms are not added up, taken away or ranked. For almost every form present, two things to look at in the full analysis are shown.
- **The margin of error.** Two raters do not always give the same text the same total. The program measures how far apart yours are once they share at least 30 texts. Until then it uses the figures of our study, and says so.
- **The comparison.** You can put several finished screens side by side. If fewer points separate them than the smallest difference, the program says “no difference shown”. It also warns when the language, genre, length or rater changes.
- **The cut-off.** There is no general one. Once you have fully analysed at least ten texts that deserved it and ten that did not, the program looks in yours (under “Does it work?”) for the highest cut-off that finds at least 90 of every 100 that deserved it. It then corrects the figure, because a cut-off always looks better in the texts it was chosen with. If you type how many of every 100 texts like yours you think deserve it, it says how many you would read and how many you would miss. That cut-off holds for your kind of texts.
- **Earlier screens.** The first questionnaire had twelve questions and 24 points. Its screens still open and keep their total, but they are not compared with new ones.

### Ten markers

They are proportions anyone can recount: so many cases out of so many occasions. Each has its confidence interval and examples with their place in the text. With fewer than ten occasions it is not assessed. If you choose comparison texts, you will see whether the value is usual among them: 20 are needed, and 120 make it more solid. By default, quotations of five words or more are not counted, because they are someone else's.

### What has been tested

The markers were tested on two public corpora in English labelled by people: 1,193 news articles judged partisan or not (SemEval-2019, task 4) and 351 articles with their propaganda passages marked (SemEval-2020, task 11). The AUC is the probability that a partisan text has a higher value than one that is not; 0.5 is chance. The last column says how many times more often the marker appears inside labelled propaganda than in the text as a whole.

| Marker | AUC in 600 articles from new outlets (95% CI) | Inside labelled propaganda (95% CI) |
|---|---|---|
| Loaded words | 0.71 (0.67-0.75) | 1.7 (1.6-1.9) |
| Groups with an adjective | 0.66 (0.59-0.73) | 1.5 (1.3-1.7) |
| Certainty without a source | 0.64 (0.56-0.72) | 1.4 (1.2-1.7) |
| Sentences with we or they | 0.63 (0.58-0.68) | 1.2 (1.1-1.3) |
| Groups named as a block | 0.57 (0.46-0.68) | 1.1 (0.9-1.2) |
| Dehumanising images | 0.54 (0.45-0.63) | 1.9 (1.2-2.5) |
| Actions turned into nouns | 0.53 (0.49-0.58) | 1.1 (1.0-1.2) |
| Actions without an agent | 0.42 (0.37-0.48) | 1.0 (0.9-1.1) |
| Actors with a name or an office | 0.42 (0.37-0.47) | 0.7 (0.6-0.7) |
| Negative evaluation near groups | 0.34 (0.17-0.52), only 49 texts | 2.0 (1.7-2.2) |

Three lessons:

1. **Leaving out the agent does not give a text away.** That marker and the one for actions turned into nouns mostly follow genre. Use them to compare how one text treats different actors.
2. **Length misleads.** In that corpus partisan texts are longer, and length alone reaches an AUC of 0.72. Compare texts of similar length.
3. **The questions separate better than the markers.** In 60 of those articles, paired by length, the score of the screen reached an AUC of 0.86 (0.76-0.96), and loaded words 0.71.

Two language models screened those 60 articles with the first questionnaire, without knowing their origin or label. The least reliable questions were “missing voices” (alpha 0.45) and “the speaker's power” (0.37). The second no longer adds points: power is now judged apart, for each group. Without it the result does not change (AUC 0.87).

The same models screened 48 texts in Spanish (political speeches, news and encyclopaedia articles). The score separated the speeches from the rest (AUC 0.94; 0.84-1.00; without “the speaker's power”, 0.90). It is an easy contrast, because genre changes too. “Missing voices” was not reliable in Spanish (alpha 0.06): take that point as a note, not as a measure.

| Agreement between the two models | English, 59 texts | Spanish, 48 texts |
|---|---|---|
| Intraclass correlation of the total (95% CI) | 0.88 (0.77-0.94) | 0.89 (0.80-0.94) |
| Alpha of the questions, mean (extremes) | 0.64 (0.37-0.85) | 0.62 (0.06-0.81) |
| Total of 24 points: limits of agreement | −4.5 to 4.8 | −2.6 to 4.6 |
| Total of 24 points: error of measurement (SEM) | 1.68 | 1.29 |
| Total of 24 points: smallest difference (95% CI) | 4.67 (3.3-6.0) | 3.57 (2.4-4.8) |
| Total of 22 points: limits of agreement | −4.2 to 4.9 | −2.3 to 4.2 |
| Total of 22 points: error of measurement (SEM) | 1.64 | 1.17 |
| Total of 22 points: smallest difference (95% CI) | 4.55 (3.1-6.1) | 3.25 (2.2-4.3) |

The smallest difference is the number of points that must separate two texts to say that they differ, with one rater each. The total of 22 points was computed from the same answers, without the question that no longer counts. The program rounds up and asks for 5 points, or 7 if both texts reach 10, because the models were further apart when totals were high. It uses the figures of the English texts for every language: they are the larger ones.

With the total of 22, the cut-off that finds at least 90 of every 100 partisan articles is at 4 points, and it rules out 57 of every 100 of the others. It is an example, not a rule.

**These figures come from two language models, not from people.** Besides, the group, the form of domination, who does it, power and the two questions on trial were not in that questionnaire. Nobody knows yet how well two raters agree on them.

**What is missing.** Being partisan is not the same as deserving a critical analysis. Nobody has yet compared the screen with the judgement of discourse analysts or measured agreement between people. The models may also have seen those public corpora in training. Until that validation is done, use the score to order your reading, not to conclude.

## Reviewing and correcting

Review before you cite. The minimum is every passage cited in the report.

- **Each proposition** can be accepted, edited or rejected, with a note. You can change the labels and the paraphrase, and add or remove actors, devices, implicit meanings and the topos. The quotation does not change, and the words that you attribute to the text go through the same check as the analyst's. The original coding is kept beside yours, and the report says which fields were corrected. Rejected propositions leave the tables and every later task.
- **Contradictions in the square.** The program compares the square cell with the side and the evaluation of the actors. If a proposition "emphasises our good things" and no actor on our side has a positive evaluation, it is pointed out for you to reread. The program does not change it or say which of the two codes is wrong. It is no longer pointed out once you review it.
- **Text already written does not change by itself.** After a correction, discard the stage you want redone (from actors and issues onwards, or one report section). That stage and all that follow are redone. Context and coding cannot be reopened this way: for that, start a new study.
- **The report** prints the context used, with the origin of each item. It lists the discarded interpretations, with the objection, and the defects that remained in each stage.
- **Who read and who reviewed.** The report says which model read the text, from which provider, with which settings, when and in how many requests. When an assistant read it, the report gives the model that it declared: the program cannot check this. Reviews done on the page are kept apart from those that an assistant recorded. For studies made before this record existed, the report says that there is none.
- **Export** as Markdown, HTML, DOCX or PDF.

Through MCP, ask the assistant to record your decision (tool `review_proposition`). The report counts it as recorded by the assistant, because the program does not know who took it. Reopening a stage is done in the studio.

## Editing the instructions

The analyst works from eleven texts: role, context, coding, actors and issues, findings, ideology, silences, critical examination, report writing, hypothesis and screen. You can edit each one, per language, and restore the original. Edits are kept in your workspace and apply to tasks not yet done. The report reproduces in an annex the modified instructions that the analysis followed.

The shape of the answers, the closed lists of codes and the automatic checks cannot be edited from the program. An edited instruction can ask for more than the checks allow for, so test a change on a short text first. The originals are in `src/discourselens/locales/<language>/instructions/`.

## Known limits

**Languages.** The interface, instructions and reports exist in Spanish and English. Text analysis depends on the language:

| Language | Parser in the standard web image | Discourse-form lists |
|---|---|---|
| Spanish, English | yes | yes |
| Catalan, Portuguese, French, German | yes | yes, not reviewed by native speakers |
| Italian | optional, installed separately (non-commercial licence) | yes, not reviewed by native speakers |
| Dutch, Swedish | not included; you can install one | no |

Without discourse-form lists, modality, presupposition, evidentiality and similar marks are not located, and grammar figures are incomplete. Without a parser, there are only word forms and sentences: no lemmas, word sketches or actor roles. No accuracy figures for these parsers on your genre are provided here. Parsers make mistakes, above all with old texts, speech and unusual layouts.

**Categories are coded by a model that no study has validated.** We know of no validation of automatic coding of topoi, of this scheme as a whole, or of Spanish critical discourse analysis of this kind. Published work finds models stronger on general structure than on fine cases such as euphemism. Treat every label as a proposal.

**PDF.** The program reads the text layer. Columns, footnotes, tables, boxes and headers can end up out of order or mixed into sentences. Scanned pages need OCR, which must be installed and requested. Read the document inside the program before analysing it.

**Not analysed.** Images, typography, layout, sound, production and reception. No claim about effects on readers follows from a text analysis.

**Privacy.** With a connected model or an assistant, the text leaves your machine and goes to that provider. Do not use them for material you may not share.

## Describing the method in a paper

State what was done, by whom and with what. Take the details from the section "Method and scope" of the report and from your notes. A model to adapt:

> We analysed [corpus: documents, dates, size] with DiscourseLens [version or commit], following a sociocognitive approach (van Dijk) with reconstruction of practical arguments and topoi. [How the texts were chosen: the sentence given by “Choose texts to read”.] The text was split into [n] segments, of which [n] were coded ([percentage]). Coding and synthesis were carried out by [model or assistant, exact version, dates] using the program's instructions [unchanged / modified as follows]. The program verified that each quotation appears in the source. [We] reviewed [n] propositions: [n] accepted, [n] edited and [n] rejected. [A second automatic coding of n segments matched x % of propositions; this indicates stability, not validity.] [A person coded a blind sample of n segments; agreement was α = x.] The hypothesis was [withheld until the analysis was complete / not withheld]. Frequencies and keywords were computed with [measure, reference, thresholds].

Also:

- Publish or deposit the instructions, the question, the context notes and the coded propositions, if the rights allow it.
- Report what you did not analyse and the rival readings you considered.
- Do not present model consistency as reliability, or automatic verification of quotations as verification of the analysis.
- Follow your journal's policy on declaring the use of language models.
