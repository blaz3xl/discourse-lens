# 08 — Quantitative methods on discourse, choice of texts, and instruments that score a text

Date of the searches: 23 December 2026. Web only, sites without login, free copies only. DOIs were resolved through Crossref; ACL Anthology and arXiv numbers on their own sites. What could not be verified is said where it happens and again in §11.

**Reading marks.** [F] full text or large parts read · [F, parts] only the passages needed (method, agreement, results) · [A] abstract · [W] project web page, paper not read · [M] metadata only: the record exists, nothing is claimed from it.

This note adds to the earlier ones and does not repeat them. Survival models on language in general, accuracy studies, STARD, QUADAS, COSMIN and TRIPOD are in note 05; dispersion, keyness and tests by text in note 02; procedures of critical discourse analysis (CDA), its critics and constructed-week sampling in note 01; language and power by form of domination in note 07.

## 0. The answer in short

1. **Survival models have been used on discourse, but nobody was found who times the first appearance of a frame or a blame inside one written text.** Published events are the disappearance of a frame from the press, the first personal attack in a conversation, the use of an argument in a policy debate, the death of a rumour or of a word (§2). The program does time first appearances, and its treatment of texts where the thing never appears is wrong and easy to correct.
2. **No study was found that compares ways of choosing texts by what the close reading then finds.** For concordance *lines* there is evidence: a sample spread evenly over texts and words beats a simple draw (Sönning 2024) (§4).
3. **No published questionnaire was found, in six languages, that scores a whole text to decide whether it deserves a critical analysis.** The closest in form is TEMPOS: ten criteria scored 0/1/2 on whole news articles about suicide, with a mean weighted κ of .62 (§5).
4. **For a thermometer:** naming the group under attack is more reliable than grading the attack; texts that quote or denounce are a large source of false alarms; and with our raters two texts scored by one rater have to differ by **five points out of 24** before the difference means anything, four with the mean of two raters (§7).
5. **"Diagnosing" discourse has a name in CDA but no measurements behind it.** The clinical model is good for designing the validation and bad for wording the result. The smallest honest validation needs about **140 texts**, two people who screen and three experts who read, in one language and one genre (§8).

## 1. Searches

| Where | Query (abridged) | Hits |
|---|---|---|
| Crossref | the seven seed DOIs of the brief · author Dennis Tay | 7 of 7 · 59 works |
| Crossref, prefix 10.34778 (DOCA, database of content-analysis variables) | racism · stereotypes · hate speech · populism · sexism · stigma · media bias · incivility | 0 · 1 · 4 · 0 · 1 · 0 · 9 · 4 |
| OpenCitations | works citing Baker and Levon (2015) · ProtAnt | 165 · 26 |
| Europe PMC | survival analysis with news frames or coverage · with conversation or interruption · hazard ratio or Kaplan-Meier with tweets, rumour or hashtag | 3 · 1 · 5 |
| Europe PMC | odds ratio with conversation analysis or discourse analysis · first words, officer, escalated | 2 · 0 |
| Europe PMC | ageism, news, reliability · stigma, newspaper, instrument, reliability · racism, newspaper, coding, scale | 0 · 0 · 0 |
| Europe PMC | stigmatising language, annotation · dehumanisation, news or speeches, coded · disability, newspaper, content analysis · suicide reporting, tool, reliability | 3 · 1 · 9 · 3 |
| arXiv | five queries on survival, framing, propaganda and hate scales · xenophobia with meter or scale | 24, 104, 92, 10, 7 · 2 |
| ERIC | six queries; the last one was "critical discourse analysis" with scale, rubric or checklist and interrater reliability | 1, 0, 0, 2, 0, **0** |
| La Referencia, DOAJ, PubMed, Europe PMC, ERIC, HAL (earlier runs for this review) | screening questionnaire, scale or checklist with critical discourse analysis | 0 to 8 each, none relevant |
| Web search | survival and odds ratios on discourse (9 queries) · named instruments (10) · scales and checklists in English, Spanish, Portuguese, French, Italian and German (10) · instruments by form of domination (8) · diagnosis of texts (8) · critique in the discourse-historical approach (3) · Xenophobia Meter (2) | read by hand |

After the first version of the note, twelve abstracts were read by DOI to close precise gaps (competing risks, sample size, independence, down-sampling, agreement between analysts, odds ratios in talk).

OpenAIRE and Semantic Scholar refused the queries (405 and 429). Ten web searches on the selection of texts returned nothing because of a technical stop, so §4 rests on citation tracking and on the seed articles. It is the weakest part of the search.

## 2. Survival analysis, hazard ratios and odds ratios on discourse

### 2.1 Who has done it

| Study | Unit | Event | Time axis | Censoring | Model and main result |
|---|---|---|---|---|---|
| Tromble and Meffert (2016) [F] | 82 runs of 54 frames (a run is a period in which the frame stays in the news) in 139 British press articles on the Muhammad cartoons | the frame is absent for more than six days | days (54) | none needed: the debate was followed from before it began to its end | logistic model for surviving the first day; Cox model with covariates that change in time, proportional hazards checked. 44% of the runs last one day. Hazard ratios: dramatic wording 0.47, Muslim source 0.04, both together 4.13, front page 0.14. α = .77 on 30% of the material |
| De Kock and Vlachos (2021) [F] | 3,466 disputes between Wikipedia editors | end of the conversation; first personal attack (1,569 disputes) | utterances | disputes without an attack are censored at their last utterance | Cox and neural survival models order the cases better than linear regression (concordance .605 and .627 against .497) |
| Leifeld and Brandenberger (2026) [F, parts, preprint] | statements of actors in the German pension debate, 1993–2001 | an actor voices a belief, for or against | 1,144 days with statements | every possible actor–belief pair is at risk each day | stratified Cox model, equal to a conditional logit; the weight of past statements is assumed to halve every 20 days |
| Stewart and Eisenstein (2018) [F, parts] | nonstandard words on Reddit | the word starts to decline | months | words still growing | the wider the range of contexts of a word, the lower its hazard (β = −0.330) |
| Zhu and Jurgens (2021) [F, parts] | over 80,000 new words in 4,420 communities | last month in which the word is used | months | words still used in the last three months | the network of the community helps to predict survival |
| Liu et al. (2024) [F, parts] | 754 rumours about COVID-19 | last appearance | days | – | half are gone in 25 days, the mean is 260; theme and emotional appeal matter, the credibility of the source does not |

**Odds ratios in talk** come from medicine. In Heritage et al. (2007) [A], with 20 doctors and 224 patients approached, asking whether there is *something* else to deal with removes 78% of the concerns that would otherwise go unattended (odds ratio 0.15); with *anything* no effect can be shown. In Pecanac and Brown (2017) [A], 36 family meetings about life support, conversation analysis is joined to counts of what follows what: a proposal that takes up the known wishes of the patient multiplies the odds of agreement by 8.3 (2.2 to 31).

**Inside written text**, two studies use a hazard function for the distance between one punctuation mark and the next (Stanisz et al. 2024 [M]; Dolina et al. 2025 [M]). They are the nearest thing to time measured within a text.

**Not found:** time from the start of a written text to the first appearance of a frame, an actor or a blame. The sentence of the review that says so stays true, but it should now cite the first three studies, because survival on frames, arguments and conversations does exist.

### 2.2 "Words until it first appears" needs another curve

The program censors a text at its last word when the thing never appears (`first_occurrence` in `linguistics/outcomes.py`). That is right for a conversation that the observer stops watching and wrong for a finished text.

- Censoring means that the event might still have come. A finished text was seen whole. Its end rules the event out, so it is a **competing event**.
- With competing events, one minus Kaplan-Meier always overstates how often the thing happens, and the cumulative incidence should be used instead (Austin et al. 2016 [A]).
- Example, run through the program's own function: ten texts, five of 200 words without it, five of 1,000 words with it at word 500. The curve says that by word 500 it has appeared in 100% of the texts, with a median of 500 words. The truth is 50%.
- Short genres leave the curve early, so a comparison of genres mixes length with position. The program warns about this but still draws the curve.

**The right description** for finished texts is simple: of *all* the texts, the share in which it has already appeared by word *w*. The hazard ratio and the log-rank test can stay under another name, the rate of first appearance among the texts that are still running: this is what the same source calls the cause-specific hazard. A second view, with the position as a percentage of each text, removes the effect of length and answers another question (where in the text, not after how many words).

## 3. Time series of discourse (Tay)

- Tay (2017) [A] splits the use of metaphor along the sessions of two therapy dyads into trend, season, cycle and irregular part. Each dyad needed a different model, so no general pattern follows from two cases.
- Tay (2020) [A] profiles sessions with word categories and groups them by hierarchical clustering.
- The two books, Tay (2019) and Tay (2024), are the manuals [M]. Their chapters are not free and were not read; two reviews of the second exist (Liu 2024 [M]; Cai and Liu 2025 [M]).

What can be used without the books: values that follow each other in time are not independent, so a before/after test on a dated corpus is too optimistic unless autocorrelation is looked at first. The program lets one compare groups of texts that are periods and does not say this.

## 4. How texts are chosen for close reading

| Way of choosing | Source | What is known about it |
|---|---|---|
| Prototypical: rank texts by how many of the keywords they contain | Anthony and Baker (2015) [A] | the authors' own trials: it finds typical texts and outliers; until then the choice was mostly ad hoc |
| Headlines as a reduced corpus | Haider and Hussein (2019) [A] | one topic, two newspapers: headlines and the 6.5-million-word corpus complement each other and mostly agree |
| Small sample read closely beside the whole corpus | Baker and Levon (2015) [A here; read for the review] | same question, 41.5 million words against 51 articles: shared and separate findings; recommends using both |
| A grid of what to look for while reading concordances | Kennedy (2022) [A] | worth, unity, numbers and commitment of protesters: makes the reading repeatable |
| Topic models to explore and pick | Bednarek (2024) [A]; replies by Murakami et al. [M] and Taboada [M] | useful to explore and together with keywords; the criticisms of the method are not minor |
| Fewer concordance lines, drawn evenly | Sönning (2024) [A] | **evidence**: 500 samples of 2,000 out of 11,645 hits by each method; giving every author and verb a similar share comes closer to the full data than a simple draw. Collocates also change with the sample (Kanner 2025, note 02) |
| Case-control draw of lines | Sönning (2025) [A] | proposes to take this design from the health sciences to corpora, with its terms and precautions |
| Random, stratified, constructed week | note 01 | evidence about sampling error in the content analysis of news |

**For whole texts, no evidence that one way is better.** No study was located that draws random, prototypical and odd texts from the same corpus, has them read by analysts who do not know which is which, and compares the findings. It is a small and publishable study, and the program could make it easy.

**A rule that can be defended today** follows from what each draw lets one say:

| Drawn by | Lets one say | Does not let one say |
|---|---|---|
| lot (by period, outlet, genre) | how common something is | what the clearest case looks like |
| typicality (keywords) | what the usual text of this corpus does | that there are no exceptions |
| oddity (lowest typicality, rare features) | what the pattern leaves out | how common that is |
| high score in the screen | how the hardest cases work | anything about the corpus as a whole |

A mixed draw (some by lot, some typical, some odd, some with high and low scores), with its seed and its rule printed in the report, answers the charge of cherry-picking better than any one method. Bednarek et al. (2024) [A] ask for this kind of open record in corpus-based discourse analysis.

## 5. Questionnaires, scales and checklists that score a text

### 5.1 Verdict

No questionnaire, scale, index or checklist was found, in English, Spanish, Portuguese, French, Italian or German, that gives a text a score to decide whether it deserves an in-depth critical analysis. The claim in section 10 of the review stands, worded as "none was located in open sources on these dates": Web of Science and Scopus were not searched.

### 5.2 The closest in form: TEMPOS

Sorensen et al. (2022) [F] score news articles on suicide against ten recommendations. Each criterion is 0, 1 or 2; those that do not apply lower the maximum; the result is a percentage. The unit is the whole article (220, in English). Agreement: 81.3% and a mean linear-weighted κ of .62. By criterion it goes from .98 (details of a suicide note) to .38 (sensational language) and .17 (glamorisation): the more a criterion asks the rater to judge, the lower it is, and κ falls further when almost every text gets the same mark.

**This is our design, on another subject, already published.** It belongs in section 10 of the review as the first relative. It shows that a sum of 0/1/2 questions with a variable maximum can pass peer review, and that the questions that need inference are the weak ones, as `voices` is in ours (α .45 in English, .06 in Spanish).

### 5.3 Other relatives since 2015

- **Measuring Hate Speech** (Kennedy et al. 2020 [F]; Sachdeva et al. 2022 [F]). Ten ordinal questions on one comment, joined by a Rasch model that also estimates how severe each rater is; about 50,000 comments and 11,000 raters. The scale reaches .94 although single questions stay under α = .5. Weak questions can still make a good scale if there are many raters and a model of their severity. We have two raters, so we do not have that rescue. For the extreme questions (dehumanising, violence) two levels worked better than five.
- **Populism.** Rondiat et al. (2026) [A] report strong agreement on descriptors of form and weak agreement on inferential ones: the same pattern as TEMPOS and as ours.
- **School materials.** The Washington Models (2009) [F] are a form for reviewers with blocks for gender, disability, culture, class and family and a total for each block: the nearest published *profile by form of domination*. Their successor, Screening for Biased Content (version 2.5, 2026) [F], drops the numbers, asks for evidence for every criterion and advises reviewers to compare their marks. Neither gives a reliability figure. A review of such tools finds the scale of the 2009 form hard to follow and says that it is not clear whether a high or a low score is the good one (Region 8 Comprehensive Center 2020 [F]).
- Scales for one form of domination are in §7.1.

## 6. What gets criticised in quantitative discourse studies

No study was found that counts what reviewers object to. The list comes from methodological articles, most of them already in note 02 (§14), and is set against the program.

| Criticism | Source | In the program today |
|---|---|---|
| Words, or texts by the same author or outlet, treated as independent | Winter and Grice (2021) [A], who add that mixed models do not repair a poor design; note 02 | tests go by text in `keyness` and `compare_query`. **`feature_table` runs χ² on words** and shows the adjusted p, against the program's own caution on χ² in `methods.json`. No warning about shared author or outlet |
| Dispersion not reported | note 02 | `keyness()` returns in how many texts each word occurs, **but the table of keywords does not show it** |
| Many tests, one threshold | note 02 | corrected in `keyness` and `feature_table`; **not in `outcome_model`**, up to eight p values |
| Keyness by significance without effect size | note 02 | avoided: log ratio with its interval, ordered by shrunken log-odds |
| Conclusions from a handful of texts | note 02 | the screen says that no keyword "holds" text by text; it does not say that with so few texts none *could*. With three texts a side the smallest exact p is .10. With 500 candidate words and one truly different, nine texts a side are needed (eleven with the approximation now used) |
| Rates from texts of very different length | note 02 | `outcome_model` uses rates per 1,000 words without a minimum length |
| Cut-off chosen and praised on the same data | note 05 | the screen warns, but offers no correction |
| Statistics that push the language out | Larsson et al. (2022) [A]: in four corpus journals the balance moved from describing language in 2009 to reporting statistics in 2019, with fewer examples | avoided: every figure leads to its passages. Worth saying in the paper |

## 7. Thermometer: scores by form of domination

### 7.1 Published instruments that score a text

| Instrument | Form | Unit and language | Items and scale | Agreement | Validation |
|---|---|---|---|---|---|
| Pingree et al. (1976) [A] | sexism | images of women in the media, English | one scale of five ordered levels | not in the abstract | – |
| Espín López et al. (2004) [F, pp. 215–219] | sexism | press and television adverts, Spanish | observation grids; the coders saw degrees of sexism and it was decided **not** to grade them | discussion until all coincided; no coefficient | announced in the abstract, section not read |
| Samory et al. (2021) [F] | sexism | tweets, English | four kinds of content taken from attitude scales, plus the wording (civil or not); five raters | κ .62 content, .82 wording | the codebook also classifies the items of the original scales |
| Chiril et al. (2020) [F] | sexism | 11,834 tweets, French | direct, descriptive, reported, none | κ .71 | classifier |
| EXIST 2023, Plaza et al. [F, parts] | sexism | tweets, Spanish and English | intention: direct, reported, judgemental | keeps the disagreement of the annotators as data | shared task |
| Kirk et al. (2023) [F, parts] | sexism | 20,000 comments, English | four categories, eleven sub-types | an expert decides when raters differ | shared task |
| Xenophobia Meter, Umarova et al. (2024) [A, W] | xenophobia | over 7,000 tweets of 11 accounts, English | **seven levels, from very hostile to very favourable to foreigners** | at least two raters; figure not found | classifier |
| Sanguinetti et al. (2018) [F, parts] | racism against immigrants | about 6,000 tweets, Italian | hate, aggressiveness, offence, irony, stereotype, intensity | first round κ .37 to .54 | – |
| Vidgen and Yasseri (2020) [F, parts] | islamophobia | 4,000 tweets rated, English | none, weak, strong | three experts, two pilot rounds: κ .84 (weak .74, strong .91) | classifier, balanced accuracy 83% |
| Centre for Media Monitoring (2019) [F, parts] | islamophobia | **whole articles** and broadcast clips, English | five yes/no questions; very biased from four; also a direction: supportive, antagonistic, mixed | none found in the passages read | – |
| Jikeli et al. (2023) [F, parts] | antisemitism | tweets, English | a definition cut into twelve paragraphs | κ .66 before discussion | – |
| Measuring Hate Speech (2020, 2022) [F] | eight kinds of identity | about 50,000 comments, English | ten ordinal questions, one continuous score from genocide to support | questions under α .5; **naming the group over .60 except for age** | Rasch model |
| Fortuna et al. (2019) [F, parts] | hate, 81 classes in a tree | tweets, Portuguese | yes/no by three volunteers; then classes by two raters | κ .17; then .72 | – |
| AUTALIC, Rizvi et al. (2025) · Phutane et al. (2025) [F, parts] | ableism | 2,400 sentences · 200 comments, English | yes, no or more context needed · type, explicit or implicit | κ .25 · .59 | compared with language models |
| AL-RE-CO protocol (c. 2020) and FARO note (2025) [F, parts] | several, Spain | messages in social media, Spanish | extreme hate, offensive, neutral, counter-speech; twelve target groups | κ recommended, none given | – |
| Washington Models (2009) [F] | gender, disability, class, culture, family | textbooks, English | 4 to 9 items per block, 3-2-1 or not applicable, one total per block | none given | – |

**What is missing by form.** *Class*: Kiritchenko et al. (2023) [F, parts] show that hostility to poor people is left out of nearly all resources. *Age*: nothing found that scores a text, and it is the weakest group in Measuring Hate Speech. *Sexual orientation and gender identity*: categories, not scores (Chakravarthi et al. 2021 [M]). *Religion*: islamophobia and antisemitism only.

**What the agreement column suggests.** Figures run from .17 to .84 for tasks of the same family. The low ones come from volunteers or from single sentences for which the raters missed context; the high ones from specialists, one narrow topic and a guide corrected after pilot rounds. A definition alone does not help: Ross et al. (2016) [A] showed one to one of two groups of raters, and reliability stayed very low. This is a reading across studies that are not strictly comparable.

**Verdict.** There are many scales for one form of domination, nearly all for tweets and comments. Only the Centre for Media Monitoring and the Washington Models score whole texts. None was found that gives a *whole text* a score on *several* forms with published reliability. That is the gap a thermometer would fill, and the reason why there is nothing to compare it with.

### 7.2 What attitude scales can and cannot lend

A statement of an attitude scale can become a question about a text when it is a proposition that a text can assert or take for granted. Samory et al. (2021) [F] did this with 764 items from some thirty scales of sexism.

| Dimension | Known from | As a question about a text | In our twelve questions? |
|---|---|---|---|
| Denial that discrimination continues | Modern Racism Scale (McConahay et al. 1980 [M]; Spanish version, Cárdenas 2007 [M]); Modern Sexism Scale (Swim et al. 1995 [M]) | does it say or assume that the discrimination is over or exaggerated? | **no** |
| Resentment at favours, reversal of roles | same | does it present rights or help as privileges, or the majority as the real victim? | **no**, only near `threat` |
| The group asks for too much | same | does it present the claims of the group as excessive? | partly, `blame` |
| Prescribed roles | scales of gender roles, in Samory et al. | does it say how the group should be or behave? | partly, `negative_traits` |
| Praise or protection that confines | Ambivalent Sexism Inventory (Glick and Fiske 1996 [M]) | does it praise the group for keeping to a role, or speak of it as someone to be looked after? | **no** |
| Defence of unequal rights | scales of hostility, in Samory et al. | does it justify unequal treatment? | partly, `taken_for_granted` |
| Stereotypes and comparisons | nearly all | – | yes, `opposition` and `negative_traits` |

What cannot be translated: how strongly a person agrees, emotions and social distance (would you mind a neighbour who…), and what people say they do. These belong to a reader or a writer, not to a text. A score of a text must never be reported as the prejudice of its author.

**Two gaps to close:** denial or minimising of discrimination, and kind or paternalistic wording. Note 07 reaches the second one by another road: kind sexism uses positive words, so neither `loaded` nor `negative_traits` sees it.

### 7.3 One form or another, and several at once

- **By the ground of the attack, not by who the target is.** A guide funded by the Council of Europe and the European Union [F], which turns the six-part test of the Rabat Plan of Action into questions, says to apply the test to the identity because of which the group is attacked. Spain's FARO note (2025) [F, parts] tells attacks on Muslims from attacks on North Africans by the central part of the message, and needs both a group and a motive.
- **Crossings.** Fortuna et al. (2019) [F, parts] give crossings of two groups a class of their own in a tree of 81. That is exact and leaves most classes nearly empty. Measuring Hate Speech lets the rater tick several groups.
- **Do not split or add.** A passage that attacks Muslim women as Muslim women belongs to both forms. Half a point each hides the crossing; one point each counts it twice. Count it once in the total, show it in both forms and mark it as a crossing. The profile then does not add up to the total, and the screen has to say so.
- **The forms differ in their language.** Yoder et al. (2022) [F, parts] find that hate changes more with the kind of group than with its power, and that detectors trained on one target work badly on another. A profile is therefore better founded than a single total, and equal scores on two forms do not mean equal harm.

### 7.4 Direction of the attack, and texts that denounce

**Direction.** Khurana et al. (2022) [F] propose to fix five things before annotating: the group, its social position, who speaks, the kind of negative reference and its possible consequence. On the social position they leave the choice open but explicit: exclude dominant groups, include them, or include them under stricter conditions. The guide of §7.3 asks about power twice, for the target and for the speaker. Nobody reads power from the words alone: it comes from the context, so it needs a place and a date.

**Quoting and denouncing.** This is where instruments fail:

- In the French corpus of Chiril et al. (2020) [F], **79.6% of the tweets with sexist content report or denounce it**; 1.1% are directly sexist.
- HateCheck (Röttger et al. 2021) [F, parts] tests three systems with texts that quote or mention hate to reject it. They judged only 15.6% to 32.9% of them correctly.
- Gligorić et al. (2024) [F, parts]: the best language model took mention for use in 20.0% of the cases for hate and 23.4% for misinformation. This matters here because our raters were language models.

Published answers: a separate label for the intention (EXIST), a pole below zero for texts that support the group (Xenophobia Meter, Measuring Hate Speech, AL-RE-CO, Centre for Media Monitoring), and test sets of near-identical pairs (HateCheck). Our instructions already say that a voice quoted to be rejected does not count. What is missing is a record of it: a text that denounces and a text that says nothing get the same zero today.

### 7.5 The smallest difference between two texts that can be taken seriously

**Formulas** (de Vet et al. 2006 [A]; Geerinck et al. 2019 [A]; Bland and Altman 1986, 1999 [M]). Two raters score the same texts; SD_diff is the standard deviation of their differences.

- Limits of agreement = mean difference ± 1.96 · SD_diff
- Standard error of measurement, SEM = SD_diff / √2
- Smallest detectable difference between two texts = 1.96 · √2 · SEM = **1.96 · SD_diff**, half the width of the limits of agreement
- With the mean of *k* raters, divide by √k

**With our data** (two language models as raters, points out of 24):

| | English, 59 texts | Spanish, 48 texts |
|---|---|---|
| Mean difference between raters | 0.2 | 1.0 |
| SD_diff | 2.38 | 1.82 |
| Limits of agreement | −4.5 to 4.8 | −2.6 to 4.6 |
| SEM | 1.68 | 1.29 |
| **Smallest difference, one rater, 95%** | **4.7** (bootstrap 3.3 to 6.1) | **3.6** |
| Smallest difference, mean of two raters, 95% | 3.3 (2.3 to 4.3) | 2.5 |
| Smallest difference, one rater, 90% | 3.9 | 3.0 |

In Spanish seven texts were screened twice by the same rater. The table uses the last screen, as the program does; with the first one the difference is 3.2 (see §10).

**The error grows with the score.** English texts, one rater: 3.0 points when the mean is under 4, 4.0 between 4 and 10, 6.3 from 10 up (groups of 16, 24 and 19 texts, so these are rough). The same happens in clinical scales (Navarro-Compán et al. 2014 [A]).

**Rule for the program**, rounded up to whole points. Two texts differ if their scores are at least **5 points** apart with one rater, **4** with the mean of two, and **6** with one rater when both are above ten. Below that the screen says "no difference shown", not "equal". In the English set 47–51% of the pairs of texts pass the first rule, depending on the rater, and 56% the second; among texts above ten points only 15% pass the third. To detect three points one needs three raters; to detect two, six. A high ICC does not remove the problem: Beckerman et al. (2001) [A] describe a scale with an ICC of .92 that still needs a change of 9.26%.

**Conditions.** Same language, same genre, similar length, same raters. Genre weighs more than anything else: in the Spanish set the median is 9.8 for political speeches and 0.5 to 1.2 for encyclopaedia articles. Length counts because level 2 often asks for repetition, and a longer text has more chances to repeat. The two raters were language models and may share errors, so these figures are probably optimistic; they have to be measured again with people.

**Two groups of texts are another question.** There the error of single scores averages out and the variation between texts dominates. The comparison by texts that the program already has (`compare_query`: bootstrap interval, Mann-Whitney, permutation) is the right tool, applied to the scores.

**Between languages and between forms.** Comparing scores needs measurement invariance: the same questions must work in the same way in each group (Putnick and Bornstein 2016 [M]). The usual tests assume one hidden trait behind the answers, and the review calls our score a formative index, a sum of distinct features, so they do not apply as they are. A direct check does: the same speech in two official languages (Union or United Nations documents) has to get the same score in both. Until that is done no ranking may mix languages, and "4 in racism, 2 in sexism" may not be read as twice as much racism.

### 7.6 The design: every point names its target, its form and the relation of power

**What is good in it.** It adds no questions; it uses the most reliable judgement there is (who is the target); every number in the profile leads back to a passage.

**What does not work as it stands:**

1. **Some questions often have no target.** `agency`, `loaded` and `taken_for_granted` may point at nobody, and `power` describes the speaker. Together they give 40% of all points in English and 46% in Spanish (31% and 37% without `power`). Forcing a target would produce invented ones.
2. **Few answers per form.** An English text scores on 5.75 of the twelve questions on average. Shared among nine forms, most profiles would rest on one or two answers, far below any reliable score.
3. **Power is asked twice.** `power` is already a scored question. It speaks of the situation, not of the text; its agreement is the lowest in English (α .37) and high in Spanish (.78), where the speeches of office holders make it easy: there it partly measures the genre.
4. **A zero hides two things:** nothing there, and there but rejected.
5. **Attacks on the powerful** would raise the temperature like attacks on the weak.
6. **The list mixes grounds and arenas.** "Politics" is not a form of domination: attacking a party is ordinary conflict. "Racism or xenophobia" and "nation or language" overlap.

**Improved design. The questions stay; what is added are fields of the answer:**

| Field | Values | Rule |
|---|---|---|
| `target` | the group as the text names it, or "nobody in particular" | asked only when the score is 1 or 2 |
| `form` | racism or xenophobia, sexism, class, religion, sexual orientation or gender identity, disability, age, nation or language, political side, none | the ground of the attack; a second form only for a crossing. Each value with a line that separates it from its neighbours: xenophobia, because they come from elsewhere; nation or language, because of a people or a language inside the state; religion, because of the faith and not the origin |
| `relation` | the group has less, equal or more power, or unknown | asked **once per target and text**, with a reason, a place and a date; not scored. It is the relation *on the ground of the attack*: insulting a minister for being a woman attacks a group with less power, although she holds office |
| `voice` | the author; quoted and accepted or left unanswered; quoted and rejected | "rejected" scores 0 and is counted apart as "denounces" |

**Rules for showing it:**

- `power` leaves the total and becomes `relation`. In English nothing is lost (AUC .869 without it against .861; ICC .881 in both). In Spanish the AUC falls from .935 to .903, because `power` was helping to recognise speeches.
- Three separate piles by direction: against groups with less power, between equals, against groups with more. Never subtract one from another. The profile by form of domination uses only the first; the other two are shown beside it, and "political side" goes to the second unless the rater explains why not.
- Each form as a **band** (absent, isolated, repeated, organises the text), with the passages behind it. No decimals and no ranking by form until its reliability is known.
- The total always with its band of error, and two texts compared with the rule of §7.5.
- Widen `taken_for_granted` to denial of discrimination and `negative_traits` to praise that confines, or try them as two candidate questions outside the total.

**How to test it.** 51 texts scored by two people are enough for an ICC of .80 with an interval .20 wide (Bonett 2002 [A], formula in §8.5). Report α for `target`, `form`, `relation` and `voice`, each with its interval, plus the 30 to 40 pairs of texts of proposal P8. A form that does not reach α = .67 is not shown as a band.

**The name.** "Meter" and "barometer" have precedents (Xenophobia Meter; Amnesty Italy's barometer of hate, 2018 [F, parts]). "Thermometer" suggests an exact scale with a zero, and the "feeling thermometer" of surveys measures persons. It can name the drawing on the screen if the drawing always shows its band of error. It should not name the instrument in the paper.

## 8. Diagnostic model: the text as a patient

### 8.1 Precedents

| Who | What is called a diagnosis | What is measured |
|---|---|---|
| Discourse-historical approach (Reisigl and Wodak 2016 [M]; Reisigl 2017 [M]; read in Žagar 2021, page seen through a reading tool) | **socio-diagnostic critique**: exposing the persuasive or manipulative character of a practice with knowledge of its context | nothing. Its **prognostic critique** proposes improvements and predicts nothing: a false friend of the clinical term |
| Fairclough, stages of critique (note 01, [FA13]; 2016 [M]) | a social wrong, the obstacles to addressing it and the ways past them | nothing |
| Symptomatic reading, discussed by Best and Marcus (2009) [F, parts] | what a text leaves out is read as the sign of something hidden | nothing; the authors object to always looking for the hidden |
| Framing in social movements (Snow et al. 2014 [M]) | "diagnostic" and "prognostic" frames: how a movement names a problem and its remedy | frames, by coding |
| Content analysis (Stryker et al. 2006 [M]) and hate-speech classifiers | no diagnosis | how many relevant texts a search or a classifier finds, and how many of those found are relevant |
| Forensic text comparison (Carne and Ishihara 2020 [M]) | no diagnosis | likelihood ratios for authorship |
| Corpus linguistics (Sönning 2025 [A]) | no diagnosis | case-control designs from the health sciences, for concordance lines |

No "critical diagnosis of discourse" was found by name in English or Spanish, and no test-accuracy study, decision curve or STARD-type report on discourse. As a *measurement* programme the idea seems new. The word is not: the paper has to cite the discourse-historical approach and say where it departs from it.

The program already uses the model in a modest way: `docs/METHOD.md` presents the questionnaire as a screen for malnutrition and the markers as a blood test. That comparison is sound and can stay.

### 8.2 The analogy, piece by piece

| Medicine | Discourse | Does it hold? | How to measure it |
|---|---|---|---|
| History taking | context: who, where, when, for whom, genre | yes, and it is compulsory | does the score change when the context is hidden from the rater? |
| Signs | markers in the text | partly: they are common in harmless texts too (AUC .34 to .71 in the program's own test) | sensitivity and specificity of each marker |
| Screening test | the twelve questions | yes: cheap, applied to many, followed by something better | sensitivity at a cut-off fixed beforehand |
| Reference standard | full analysis by experts who do not know the score | **breaks**: there is no biopsy, and experts agree only in part | agreement between experts first, accuracy afterwards |
| Differential diagnosis | quoted, ironic, denouncing or genre-bound uses | **holds best** | specificity on harmless texts chosen because they look alike |
| Severity | how far the problem organises the text | in ordered bands only | agreement on the bands |
| Staging | – | no: a text does not go through stages | – |
| Prognosis | circulation, reuse | belongs to the circulation, not to the text (see the frames and rumours of §2) | survival analysis of reuse, with dates |
| Follow-up | later texts by the same outlet or author | yes for an outlet, no for a text | time series (§3) |

### 8.3 Where it breaks, and the objections to expect

1. **No gold standard.** Five analysts who studied the same corpus agreed by majority on about a quarter of the findings, and about two thirds came from one analyst alone (Baker 2015 [A]; figures as reported by Baker and Levon 2015, in section 5 of the review). "Accuracy" can only mean agreement with an expert judgement.
2. **The verdict may come before the analysis.** Nonhoff (2017) [F, parts] argues that in classic CDA the social problem has already been judged when the analysis begins. In diagnostic terms this is incorporation bias: test and reference share the same assumption. The answer is blinding, and texts that nobody suspects.
3. **A text is not ill.** Meaning depends on readers and situation; the same words can wound or denounce. The program's own instructions for the screen say that the result is not a diagnosis of racism, manipulation or ideology. Calling it a diagnosis would contradict them.
4. **Medical wording is itself an object of critique.** CDA studies how medicine turns social conflicts into individual conditions (Brookes 2026 [F, parts]). And "diagnosis" is a nominalisation that hides who judges, which is what Billig (2008, note 01) reproaches to the prose of critical analysts.
5. **False objectivity.** A number with a decimal looks firmer than the judgement under it. The old charge that CDA finds what it looks for (Widdowson, Breeze, in note 01; Verschueren 2001 [M]) would come back stronger if the score were presented as a measurement of ideology.

**Recommendation.** Borrow the method, not the metaphor: "screening" for the questionnaire, "agreement with expert judgement" for its validity. One paragraph of the paper can present the clinical model as the origin of the design and state its limits. The result is never called a diagnosis.

### 8.4 What to borrow from diagnostic research

| Need | Guideline or method | Use here |
|---|---|---|
| Know which phase one is in | phases of diagnostic research (Sackett and Haynes 2002 [M]; Lijmer et al. 2009 [M]) | ours are the first phases: clear cases against clear controls |
| Report the study | STARD 2015 [M]; STARD-AI 2025 [M] if the rater is a model | flow of texts, blinding, cut-off fixed beforehand |
| Judge the risk of bias | QUADAS-2 (Whiting et al. 2011 [M]) | selection, index test, reference, flow |
| Reliability | GRRAS (Kottner et al. 2011 [M]); COSMIN (Mokkink et al. 2010 [M]; Prinsen et al. 2018 [M]) | who rates, how trained, error of measurement beside the ICC |
| If a formula predicts the verdict | TRIPOD+AI 2024 [M]; Riley et al. 2021 [A] for the sample | only if weights or a model are published |
| Clear cases against clear controls inflate accuracy | spectrum bias (Ransohoff and Feinstein 1978 [M]). Lijmer et al. (1999) [A]: over 218 evaluations this design multiplies the diagnostic odds ratio by 3 (2.0 to 4.5) | the AUC of .94 in Spanish, speeches against encyclopaedia and news, is this |
| Only high scores get the full reading | verification bias (Begg and Greenes 1983 [M]) | read in depth a random share of the low scores too, and weight them |
| No gold standard | Reitsma et al. 2009 [A]; Umemneku Chikere et al. 2019 [F, parts]; Dawid and Skene 1979 [M]; Passonneau and Carpenter 2014 [M] | a panel of experts as main reference; latent class models only as a sensitivity analysis |
| Is it worth using? | decision curves (Vickers and Elkin 2006 [M]) | readings saved against good texts missed |

Latent class models need enough raters. Three yes/no raters give seven free cells for seven unknowns: just enough, and only if their errors are independent. Two raters are not enough, and two language models do not have independent errors.

### 8.5 The smallest honest study

**What our own data say first.** In the English test (label: partisan or not, which is not the same as worth analysing; same texts, so optimistic) the cut-off that keeps a sensitivity of .90 is about 4 points of 24, and its specificity is **.47**. The cut-off of Youden's index, about 8, gives .79 and .83. In a corpus where 30 of 100 texts deserve the analysis:

| Cut-off | Texts to read | Good texts missed |
|---|---|---|
| 4 points (sensitivity .93) | 65 of 100 | 2 of 30 |
| 8 points (Youden) | 36 of 100 | 6 of 30 |

A screen that must not miss much saves a third of the reading, not two thirds. This is the figure to improve and to report.

**Design.**

- **Texts.** One language, one genre, new texts, drawn by lot from a defined corpus; at most one per author and three per outlet. None chosen because it looks problematic.
- **Screen.** Two people, trained on other texts, who do not know the verdicts. A model can be a third rater, reported apart.
- **Reference.** Three other experts who do not know the scores write a short analysis and answer yes or no: does this text deserve an in-depth critical analysis? Their agreement is published before anything else. The majority is the reference.
- **Cut-off.** Fixed beforehand (4 points, from the present data) and tested once. Everything registered before the reading starts.

| Aim | Assumption | Texts | Source |
|---|---|---|---|
| Sensitivity .90 ± .10 | – | 35 that deserve it | Buderer 1996 [M]: n = 1.96² · p(1 − p) / d² |
| Specificity .80 ± .10 | – | 62 that do not | same |
| Specificity .50 ± .10, as our data suggest | – | 97 that do not | same |
| **Both, 30% deserve it** | specificity .80 · **.50** | 117 · **139** | same, divided by the prevalence |
| Both, ± .07 | specificity .80 · .50 | 237 · 280 | same |
| Interval of an AUC of .85 | 42 and 97 texts | ± .08 | Hanley and McNeil 1982 [M], the formula of the program |
| Reliability: ICC .80, interval .20 wide | two raters · three raters | 51 · 36 | Bonett 2002 [A]: n = 1 + 8 · 1.96² (1 − ρ)² (1 + (k − 1)ρ)² / (k(k − 1)w²) |

So: **140 texts, two screeners, three experts.** The third expert need only read the texts on which the first two disagree, because the majority verdict comes out the same: if they disagree on a quarter, that makes about 315 short analyses instead of 420. With fewer than 35 texts that deserve the analysis, a good sensitivity cannot be told from a poor one. The present evidence (raters that are models, clear cases, partisan instead of worth analysing) prepares this study and does not replace any part of it.

A cheaper variant reads in depth every text above the cut-off and a random half of those below it, and corrects for the missing half (Begg and Greenes 1983). It saves about a sixth of the expert readings and widens the interval of the sensitivity.

## 9. What this changes in the program

In order of priority. Line numbers are those of commit 1a85c51; paths are relative to `src/discourselens/`.

### P1. Every point says who is attacked, on what ground, in whose voice; power leaves the total

- **What.** Three fields in each answer with 1 or 2 points: `target`, `form` (one, or two for a crossing), `voice`. One `relation` of power per target and text. `power` stops being a question. The form proposes the last group and ground used, so that most answers need only a confirmation. The result shows the profile in bands, in three piles by direction, and the count of "denounces".
- **Why.** §7.3, §7.4 and §7.6: the target is the most reliable judgement; a text that denounces and a text that says nothing get the same zero today; `power` describes the situation and, in part, the genre.
- **Source.** Khurana et al. 2022 [F]; Sachdeva et al. 2022 [F]; Chiril et al. 2020 [F]; the guide on the Rabat test [F].
- **Where.** `cda/screening.py`: `Answer` (51), `check` (72), `total` (105), `task` (181, the example of JSON shows four fields), `CONTEXTUAL`. `cda/schema.py` (43): `Model` ignores unknown fields, so a model that sends them today loses them without notice. `migrations.py` (66): the answers are JSON and need no change; two new columns, one for the relations and one for the version of the questionnaire, so that old totals are not compared with new ones. `locales/{en,es}/screening.json` (closed lists with a line for each value) and `instructions/screening.md`. `studio/assets/answers.js` and `screening.js`. `studio/mcp_tools.py` (321) and `tools.screen_text` in `mcp.json`, which tells the assistant that an answer is item, score, quote and note.
- **Check.** Tests with old and new answers. Then 51 texts scored by two people: α of each field; a form under .67 is not shown.

### P2. Show the error of the score

- **What.** In `Screenings.agreement()` (258): limits of agreement, SEM and smallest difference, from a new function in `linguistics/stats.py` next to `krippendorff_alpha` (588). The bar of points (`points` in `studio/assets/screening.js`) shows its band of error, ± 1.96 · SEM (3.3 points with one rater in English; the difference between two texts is larger because both carry error), and the line above the list (`screening.order`), which today only says that the texts with most points come first, says from how many points on two of them differ.
- **Also wrong today.** `mean_gap` subtracts raw points although two screens can have different maxima: use the scale of 24, as `calibration()` does. `overall` pools the answers to all the questions, so the differences between easy and hard questions count as agreement: .76 pooled in English, against a mean of **.64** for the eleven questions that can be computed. Show the median and the range by question instead.
- **Source.** de Vet et al. 2006 [A]; Geerinck et al. 2019 [A].
- **Where.** Also `agreementOf` in `studio/assets/screening.js` and the keys `screening.agreement_summary_*` and `screening.agreement_gap`.
- **Check.** With the stored English study the function has to give 2.38, 1.68 and 4.7.

### P3. Correct "First occurrence"

- **What.** `first_occurrence` (`linguistics/outcomes.py`, 125) returns for each group the share of *all* texts in which the thing has appeared by word *w*, the share in which it never does, and the word by which half the texts have it, or none. Log-rank and hazard ratio stay, named as the rate among the texts still running. A second axis: position in per cent of the text. `survival()` (93) stays as it is for the user's own data, where real censoring exists.
- **Why.** §2.2. The curve now overstates how often the thing appears.
- **Source.** Austin et al. 2016 [A].
- **Where.** Texts in both languages: `tool.first_occurrence.more` (it says that all that is known is that it had not appeared by then; for a finished text one knows that it never does), `.chart` and `.note`; `kaplan_meier.caution` in `methods.json`; `lengths_differ` in `codes.json`; `tools.statistics` in `mcp.json`. Drawing: `times` in `studio/assets/tools.js`. Section 7 of the review.
- **Check.** The ten texts of §2.2 have to give 50% and not 100%.

### P4. Stop testing words as if they were independent

- **What.** `feature_table` (`linguistics/corpus_lab.py`, 580) loses the p values; Cramér's V stays as a description. With two groups of texts, offer the comparison by text of `compare_query` (533).
- **Why.** §6. The caution of `chi2` in `methods.json` asks for independent units, and this table breaks it.
- **Source.** Winter and Grice 2021 [A]; note 02 (Lijffijt, Bestgen).
- **Where.** Also `features.show` in `tools.js` and `tool.features.star`.
- **Check.** Simulated for this note: two texts of 1,000 words with the same average rate (10 cases) in ten paragraphs. When the cases are spread at random the test calls them different 5% of the time, as it should. When they come in runs, so that the rate of the paragraphs varies as much as its mean, 17%; with half as much variation again, 27%. The replacement has to stay near 5% in the same simulation.

### P5. Keywords: in how many texts, and honest small samples

- **What.** (a) Show `range` and `range_ref`, which `keyness` (236) already returns and the table of `tools.js` leaves out. (b) Mark the words found in fewer than three texts or 5% of them, with a switch to hide them. (c) Exact p values in `mann_whitney` (`stats.py`, 463) for small groups. (d) A third message besides `tool.keyness.firm` and `tool.keyness.loose`, and besides `tool.compare.firm` and `.loose`: with so few texts, no result could have been firm. (e) `tool.compare.few` says that two texts per group are enough; the code asks for three.
- **Why.** §6.
- **Check.** Three texts against three, fully separated: the exact p is .10 and the function now gives .08.

### P6. A cut-off that serves a screen

- **What.** `calibration()` (275) and `cutoff` (`outcomes.py`, 42) take the point of Youden's index on the same texts. For the screen, offer the highest cut-off with a sensitivity of .90, correct both figures by bootstrap, say how many texts would be read and how many missed in 100, and let the user type the share of good texts expected. Allow one verdict per reader (`cda_verdict` is one per document) and ask for it at the end of the full analysis, before showing the points: today it is asked on the page that lists them.
- **Why.** §8.4 and §8.5.
- **Source.** Buderer 1996 [M]; note 05 (Leeflang).
- **Check.** Simulated scores with a known curve; the corrected figures have to be lower than the raw ones.

### P7. "Choose texts to read"

- **What.** A tool that draws some texts by lot (by period, outlet or genre), some typical, some odd and some with high and low scores, and prints rule and seed in the report. For concordances, a sample spread evenly over texts: `concordance()` (339) has a `sample` option that no screen offers. When it is used, `range` counts only the texts of the sample while `total` counts all the hits: count before drawing.
- **Why.** §4.
- **Source.** Anthony and Baker 2015 [A]; Sönning 2024 [A]; note 01.
- **Where.** `linguistics/corpus_lab.py`, `studio/service.py`, a form in `tools.js`, one MCP tool.
- **Check.** Same seed, same list. On the present corpora, the typical texts repeat when the reference corpus is changed for a similar one.

### P8. A test for raters, people or models

- **What.** 30 to 40 short pairs in each language: an attack and nearly the same text that quotes and rejects it; the same text with the group changed. Shown to a new rater or model before its scores count.
- **Why.** §7.4. **Source.** Röttger et al. 2021 [F, parts]; Gligorić et al. 2024 [F, parts].
- **Check.** Share of pairs told apart, by rater; the score must not change with the group unless the relation of power does.

### P9. Dated corpora

- **What.** When the groups are periods, say that neighbouring dates resemble each other and that a before/after test is then too optimistic; draw the series. **Why.** §3. **Where.** `compare_query` and `distribution` (510).

### P10. Outcome and features

- **What.** In `outcome_model` (`outcomes.py`, 53): adjust the p values for the number of features; warn when texts share author or outlet (`author` and `source` are already stored with each text); ask for a minimum length; estimate with Firth's correction when a feature separates the outcomes, where now it only reports that it cannot. **Why.** §6.

## 10. What this changes in the review and in the paper

**Review**

- **Section 7 (clinical statistics on texts).** Add Tromble and Meffert (2016), De Kock and Vlachos (2021) and Leifeld and Brandenberger (2026): survival has been applied to frames, conversations and arguments. Keep the statement about a first appearance *inside a text*. Say that the end of a finished text is a competing event (Austin et al. 2016). Mention Sönning (2025), who asks corpus linguists to learn case-control designs from the health sciences: it supports the whole approach of the project.
- **Section 5 or 6 (corpus).** Add Sönning (2024) on drawing concordance lines, and say that for whole texts no comparison was found.
- **Section 9 (reliability).** Add the error of measurement. An ICC of .88 and a smallest difference of 4.7 points out of 24 are both true, and the second is what a user needs.
- **Section 10 (screening).** Put TEMPOS first among the relatives, then Measuring Hate Speech, the Xenophobia Meter, the Centre for Media Monitoring and the Washington Models. Keep "none located", with dates and databases.
- **New paragraphs:** direction of the attack and texts that denounce (§7.4); the clinical model, its precedents and its limits (§8).
- **Section 12 (search strings).** Add: ("event history" OR "survival analysis" OR "Cox regression" OR "hazard ratio") AND (fram* OR discourse OR conversation* OR rhetoric*); (scale OR index OR checklist OR rubric) AND (interrater OR intercoder) AND (racis* OR xenophob* OR sexis* OR islamophob* OR antisemit* OR ageis* OR ableis*) AND (news OR text* OR article*).

**Paper and METHOD**

- **Agreement by question.** The α of .76 pools the answers to all the questions. The mean of the eleven computable questions is .64 in English and .62 in Spanish. Give the median and the range (.37 to .85 in English; .06 to .83 in Spanish).
- **Agreement in Spanish.** Seven texts have two screens by the same rater. The script of the study keeps the one with more points, because it reads a list ordered by points. With the last one, as the program does, the ICC is .89 and not .91; the AUC does not change. Say which one counts.
- **Report the error**: limits of agreement, SEM and smallest difference beside the ICC.
- **Report the useful cut-off**: at a sensitivity of .90 the specificity is .47 in the English test.
- **Limits to state.** Raters were language models; clear cases against clear controls; the label was partisan, not worth analysing; genre confounded with verdict in Spanish; comparability between languages untested.
- **Words.** "Screening" in title and abstract. Not "diagnosis", not "thermometer".

## 11. Not found, or not verified

- No instrument that scores a text to decide whether it deserves a critical analysis. No profile of a whole text by form of domination with published reliability. No scale for ageism in texts.
- No comparison of random, typical and odd texts by the findings of the close reading.
- No survival analysis of a first appearance inside a written text. No decision curve and no STARD-type study on discourse.
- No study that counts what reviewers criticise in quantitative discourse work.
- The books by Tay were not read: their chapters are not free. The preprint of Sönning (2025) could not be downloaded (the server failed twice); only its abstract was read.
- Xenophobia Meter: abstract and project page only; its agreement figure was not found.
- The agreement figures of §7.1 use different coefficients and tasks. They give an order of magnitude, not a ranking.
- Pages that refused automated reading and were not forced: the ICWSM site, OBERAXE's page on the HODIO index, a University of Tilburg repository, committees.parliament.uk.
- Web of Science and Scopus were not searched.
- The calculations of §7.5, §7.6 and §8.5 were made for this note on the stored answers of the program's own test. They have not been checked by a second person.

## 12. References

The nine that carry the note, read in full or in large part: Chiril et al. 2020; De Kock and Vlachos 2021; Kennedy et al. 2020 with Sachdeva et al. 2022; Khurana et al. 2022; Samory et al. 2021; Sorensen et al. 2022; Tromble and Meffert 2016; the guide on the Rabat test; the Washington Models.

- AL-RE-CO: de Botton, L., Cabré, J., & Pulido, C. (c. 2020). *Protocolo y sistema de indicadores para la detección del discurso de odio en las redes sociales*. OBERAXE and partners. [F, parts]
- Amnesty International Italia (2018). *Conta fino a 10: il barometro dell'odio*. [F, parts]
- Anthony, L., & Baker, P. (2015). ProtAnt: A tool for analysing the prototypicality of texts. *International Journal of Corpus Linguistics*, 20(3), 273–292. https://doi.org/10.1075/ijcl.20.3.01ant [A]
- Austin, P. C., Lee, D. S., & Fine, J. P. (2016). Introduction to the analysis of survival data in the presence of competing risks. *Circulation*, 133(6), 601–609. https://doi.org/10.1161/CIRCULATIONAHA.115.017719 [A]
- Baker, P. (2015). Does Britain need any more foreign doctors? Inter-analyst consistency and corpus-assisted (critical) discourse analysis. In *Studies in Corpus Linguistics* 73, 283–300. John Benjamins. https://doi.org/10.1075/scl.73.13bak [A]
- Baker, P., & Levon, E. (2015). Picking the right cherries? A comparison of corpus-based and qualitative analyses of news articles about masculinity. *Discourse & Communication*, 9(2), 221–236. https://doi.org/10.1177/1750481314568542 [A here; text read for the review]
- Beckerman, H., Roebroeck, M., Lankhorst, G., Becher, J., Bezemer, P., & Verbeek, A. (2001). Smallest real difference, a link between reproducibility and responsiveness. *Quality of Life Research*, 10(7), 571–578. https://doi.org/10.1023/A:1013138911638 [A]
- Bednarek, M. (2024). Topic modelling in corpus-based discourse analysis: Uses and critiques. *Discourse Studies*, 27(4), 659–671. https://doi.org/10.1177/14614456241293075 [A]
- Bednarek, M., Schweinberger, M., & Lee, K. K. H. (2024). Corpus-based discourse analysis: from meta-reflection to accountability. *Corpus Linguistics and Linguistic Theory*, 20(3), 539–566. https://doi.org/10.1515/cllt-2023-0104 [A]
- Begg, C. B., & Greenes, R. A. (1983). Assessment of diagnostic tests when disease verification is subject to selection bias. *Biometrics*, 39(1), 207–215. https://doi.org/10.2307/2530820 [M]
- Best, S., & Marcus, S. (2009). Surface reading: An introduction. *Representations*, 108(1), 1–21. https://doi.org/10.1525/rep.2009.108.1.1 [F, parts]
- Billig, M. (2008). The language of critical discourse analysis: the case of nominalization. *Discourse & Society*, 19(6), 783–800. https://doi.org/10.1177/0957926508095894 [M here; A in note 01]
- Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476), 307–310. https://doi.org/10.1016/S0140-6736(86)90837-8 [M]
- Bland, J. M., & Altman, D. G. (1999). Measuring agreement in method comparison studies. *Statistical Methods in Medical Research*, 8(2), 135–160. https://doi.org/10.1177/096228029900800204 [M]
- Bonett, D. G. (2002). Sample size requirements for estimating intraclass correlations with desired precision. *Statistics in Medicine*, 21(9), 1331–1335. https://doi.org/10.1002/sim.1108 [A; the formula was not checked against the text]
- Bossuyt, P. M., et al. (2015). STARD 2015: an updated list of essential items for reporting diagnostic accuracy studies. *BMJ*, h5527. https://doi.org/10.1136/bmj.h5527 [M]
- Brookes, G. (2026). Critical Discourse Studies and health communication. In *Handbook on Critical Discourse Studies* (pp. 322–333). Edward Elgar. https://doi.org/10.4337/9781035319763.00044 [F, parts]
- Buderer, N. M. F. (1996). Statistical methodology: I. Incorporating the prevalence of disease into the sample size calculation for sensitivity and specificity. *Academic Emergency Medicine*, 3(9), 895–900. https://doi.org/10.1111/j.1553-2712.1996.tb03538.x [M]
- Cai, F., & Liu, X. (2025). Review of Tay (2024). *Natural Language Processing*, 31(5), 1308–1311. https://doi.org/10.1017/nlp.2024.64 [M]
- Cárdenas, M. (2007). Modern Racism Scale, Spanish version. *PsycTESTS*. https://doi.org/10.1037/t80892-000 [M]
- Carne, M., & Ishihara, S. (2020). Feature-based forensic text comparison using a Poisson model for likelihood ratio estimation. *Proceedings of the 18th Annual Workshop of the Australasian Language Technology Association*, 32–42. https://aclanthology.org/2020.alta-1.4/ [M]
- Centre for Media Monitoring: Hanif, F. (2019). *State of media reporting on Islam & Muslims. Quarterly report: Oct–Dec 2018*. London. [F, parts]
- Chakravarthi, B. R., et al. (2021). Dataset for identification of homophobia and transophobia in multilingual YouTube comments. arXiv:2109.00227 [M]
- Chiril, P., Moriceau, V., Benamara, F., Mari, A., Origgi, G., & Coulomb-Gully, M. (2020). He said "who's gonna take care of your children when you are at ACL?": Reported sexist acts are not sexist. *Proceedings of ACL 2020*, 4055–4066. https://doi.org/10.18653/v1/2020.acl-main.373 [F]
- Collins, G. S., et al. (2024). TRIPOD+AI statement. *BMJ*, 385, e078378. https://doi.org/10.1136/bmj-2023-078378 [M]
- Dawid, A. P., & Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Applied Statistics*, 28(1), 20–28. https://doi.org/10.2307/2346806 [M]
- De Kock, C., & Vlachos, A. (2021). Survival text regression for time-to-event prediction in conversations. *Findings of ACL-IJCNLP 2021*, 1219–1229. https://doi.org/10.18653/v1/2021.findings-acl.104 [F]
- de Vet, H. C. W., Terwee, C. B., Knol, D. L., & Bouter, L. M. (2006). When to use agreement versus reliability measures. *Journal of Clinical Epidemiology*, 59(10), 1033–1039. https://doi.org/10.1016/j.jclinepi.2005.10.015 [A]
- Dolina, M., et al. (2025). Quantifying patterns of punctuation in modern Chinese prose. *Chaos*, 35, 023155. https://doi.org/10.1063/5.0248520 [M]
- Espín López, J. V., Marín Gracia, M. A., & Rodríguez Lajo, M. (2004). Análisis del sexismo en la publicidad. *Revista de Investigación Educativa*, 22(1), 203–231. [F, pp. 215–219]
- Fairclough, N. (2016). A dialectical-relational approach to critical discourse analysis in social research. In *Methods of Critical Discourse Studies*. SAGE. https://doi.org/10.4135/9781036235192.n4 [M; stages in note 01]
- FARO: Observatorio Español del Racismo y la Xenofobia (2025). *Nota metodológica. Sistema FARO* (version 1, 11 March 2025). [F, parts]
- Fortuna, P., Rocha da Silva, J., Soler-Company, J., Wanner, L., & Nunes, S. (2019). A hierarchically-labeled Portuguese hate speech dataset. *Proceedings of the Third Workshop on Abusive Language Online*, 94–104. https://doi.org/10.18653/v1/W19-3510 [F, parts]
- Geerinck, A., et al. (2019). Standard error of measurement and smallest detectable change of the SarQoL questionnaire. *PLOS ONE*, 14(4), e0216065. https://doi.org/10.1371/journal.pone.0216065 [A]
- Glick, P., & Fiske, S. T. (1996). The Ambivalent Sexism Inventory. *Journal of Personality and Social Psychology*, 70(3), 491–512. https://doi.org/10.1037/0022-3514.70.3.491 [M]
- Gligorić, K., Cheng, M., Zheng, L., Durmus, E., & Jurafsky, D. (2024). NLP systems that can't tell use from mention censor counterspeech, but teaching the distinction helps. *Proceedings of NAACL 2024*, 5942–5959. https://doi.org/10.18653/v1/2024.naacl-long.331 [F, parts]
- Guide on the Rabat test: *Toolkit for analysing a case of hate speech. Advanced guide* (no date). Project funded by the European Union and the Council of Europe; it gives the view of its author only. [F]
- Haider, A. S., & Hussein, R. F. (2019). Analysing headlines as a way of downsizing news corpora. *Digital Scholarship in the Humanities*, 35(4), 826–844. https://doi.org/10.1093/llc/fqz074 [A]
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747 [M]
- Heritage, J., Robinson, J. D., Elliott, M. N., Beckett, M., & Wilkes, M. (2007). Reducing patients' unmet concerns in primary care: the difference one word can make. *Journal of General Internal Medicine*, 22(10), 1429–1433. https://doi.org/10.1007/s11606-007-0279-0 [A]
- Jikeli, G., Karali, S., Miehling, D., & Soemer, K. (2023). Antisemitic messages? A guide to high-quality annotation and a labeled dataset of tweets. arXiv:2304.14599 [F, parts]
- Kennedy, C. J., Bacon, G., Sahn, A., & von Vacano, C. (2020; version read, 2026). Measuring a hate speech spectrum with faceted Rasch item response theory and perspective-aware, explainable-by-design deep learning. arXiv:2009.10277v2 [F]
- Kennedy, C. R. (2022). Worthiness, unity, numbers and commitment: Strengthening qualitative corpus methods in the critical discourse analysis of protest press coverage. *Discourse & Society*, 33(5), 611–630. https://doi.org/10.1177/09579265221093650 [A]
- Khurana, U., Vermeulen, I., Nalisnick, E., Van Noorloos, M., & Fokkens, A. (2022). Hate speech criteria: A modular approach to task-specific hate speech definitions. *Proceedings of WOAH 2022*, 176–191. https://doi.org/10.18653/v1/2022.woah-1.17 [F]
- Kiritchenko, S., Curto Rex, G., Nejadgholi, I., & Fraser, K. C. (2023). Aporophobia: An overlooked type of toxic language targeting the poor. *Proceedings of WOAH 2023*, 113–125. https://doi.org/10.18653/v1/2023.woah-1.12 [F, parts]
- Kirk, H., Yin, W., Vidgen, B., & Röttger, P. (2023). SemEval-2023 Task 10: Explainable detection of online sexism. *Proceedings of SemEval-2023*, 2193–2210. https://doi.org/10.18653/v1/2023.semeval-1.305 [F, parts]
- Kottner, J., et al. (2011). Guidelines for Reporting Reliability and Agreement Studies (GRRAS) were proposed. *Journal of Clinical Epidemiology*, 64(1), 96–106. https://doi.org/10.1016/j.jclinepi.2010.03.002 [M]
- Larsson, T., Egbert, J., & Biber, D. (2022). On the status of statistical reporting versus linguistic description in corpus linguistics: a ten-year perspective. *Corpora*, 17(1), 137–157. https://doi.org/10.3366/cor.2022.0238 [A]
- Leifeld, P., & Brandenberger, L. (2026). Endogenous coalition formation in policy debates. *American Journal of Political Science*, ajps.70079. https://doi.org/10.1111/ajps.70079 [F, parts, of the preprint arXiv:1904.05327]
- Lijmer, J. G., et al. (1999). Empirical evidence of design-related bias in studies of diagnostic tests. *JAMA*, 282(11), 1061–1066. https://doi.org/10.1001/jama.282.11.1061 [A]
- Lijmer, J. G., Leeflang, M., & Bossuyt, P. M. M. (2009). Proposals for a phased evaluation of medical tests. *Medical Decision Making*, 29(5), E13–E21. https://doi.org/10.1177/0272989X09336144 [M]
- Liu, X., Zhang, L., Sun, L., & Liu, R. (2024). Survival analysis of the duration of rumors during the COVID-19 pandemic. *BMC Public Health*, 24, 519. https://doi.org/10.1186/s12889-024-17991-3 [F, parts]
- Liu, Y. (2024). Review of Tay (2024). *Digital Scholarship in the Humanities*, 39(4), 1164–1167. https://doi.org/10.1093/llc/fqae060 [M]
- McConahay, J. B., Hardee, B. B., & Batts, V. (1980). Modern Racism Scale. *PsycTESTS*. https://doi.org/10.1037/t03873-000 [M]
- Mokkink, L. B., et al. (2010). The COSMIN study reached international consensus on taxonomy, terminology, and definitions of measurement properties. *Journal of Clinical Epidemiology*, 63(7), 737–745. https://doi.org/10.1016/j.jclinepi.2010.02.006 [M]
- Murakami, A., Hunston, S., & Thompson, P. (2024). Contextualising topic models in corpus linguistics. *Discourse Studies*, 27(4), 672–674. https://doi.org/10.1177/14614456241293896 [M]
- Navarro-Compán, V., et al. (2014). Measurement error in the assessment of radiographic progression in rheumatoid arthritis (RA) clinical trials: the smallest detectable change (SDC) revisited. *Annals of the Rheumatic Diseases*, 73(6), 1067–1070. https://doi.org/10.1136/annrheumdis-2012-202939 [A]
- Nonhoff, M. (2017). Discourse analysis as critique. *Palgrave Communications*, 3, 17074. https://doi.org/10.1057/palcomms.2017.74 [F, parts]
- Passonneau, R. J., & Carpenter, B. (2014). The benefits of a model of annotation. *Transactions of the Association for Computational Linguistics*, 2, 311–326. https://doi.org/10.1162/tacl_a_00185 [M]
- Pecanac, K. E., & Brown, R. L. (2017). Decision proposals in the family conference. *Patient Education and Counseling*, 100(12), 2255–2261. https://doi.org/10.1016/j.pec.2017.06.011 [A]
- Phutane, M., Seelam, A., & Vashistha, A. (2025). "Cold, calculated, and condescending": How AI identifies and explains ableism compared to disabled people. *Proceedings of FAccT 2025*, 1927–1941. https://doi.org/10.1145/3715275.3732128 [F, parts]
- Pingree, S., Hawkins, R. P., Butler, M., & Paisley, W. (1976). A scale for sexism. *Journal of Communication*, 26(4), 193–201. https://doi.org/10.1111/j.1460-2466.1976.tb01958.x [A]
- Plaza, L., Carrillo-de-Albornoz, J., Morante, R., Amigó, E., Gonzalo, J., Spina, D., & Rosso, P. (2023). Overview of EXIST 2023. CEUR Workshop Proceedings 3497, paper 070 (extended); short version https://doi.org/10.1007/978-3-031-42448-9_23 [F, parts]
- Prinsen, C. A. C., et al. (2018). COSMIN guideline for systematic reviews of patient-reported outcome measures. *Quality of Life Research*, 27(5), 1147–1157. https://doi.org/10.1007/s11136-018-1798-3 [M]
- Putnick, D. L., & Bornstein, M. H. (2016). Measurement invariance conventions and reporting. *Developmental Review*, 41, 71–90. https://doi.org/10.1016/j.dr.2016.06.004 [M]
- Ransohoff, D. F., & Feinstein, A. R. (1978). Problems of spectrum and bias in evaluating the efficacy of diagnostic tests. *New England Journal of Medicine*, 299(17), 926–930. https://doi.org/10.1056/NEJM197810262991705 [M]
- Region 8 Comprehensive Center (2020). *Tools and guidance for evaluating bias in instructional materials*. ERIC ED612040. [F]
- Reisigl, M. (2017). The discourse-historical approach. In *The Routledge Handbook of Critical Discourse Studies* (pp. 44–59). https://doi.org/10.4324/9781315739342-4 [M]
- Reisigl, M., & Wodak, R. (2016). The discourse-historical approach (DHA). In *Methods of Critical Discourse Studies*. SAGE. https://doi.org/10.4135/9781036235192.n2 [M]
- Reitsma, J. B., Rutjes, A. W. S., Khan, K. S., Coomarasamy, A., & Bossuyt, P. M. (2009). A review of solutions for diagnostic accuracy studies with an imperfect or missing reference standard. *Journal of Clinical Epidemiology*, 62(8), 797–806. https://doi.org/10.1016/j.jclinepi.2009.02.005 [A]
- Riley, R. D., et al. (2021). Minimum sample size for external validation of a clinical prediction model with a binary outcome. *Statistics in Medicine*, 40(19), 4230–4251. https://doi.org/10.1002/sim.9025 [A]
- Rizvi, N., et al. (2025). AUTALIC: A dataset for anti-autistic ableist language in context. *Proceedings of ACL 2025*, 20999–21015. https://doi.org/10.18653/v1/2025.acl-long.1022 [F, parts, of the preprint]
- Rondiat, C., Niessen, C., De Cock, B., & Hambye, P. (2026). Intercoder reliability in qualitative discourse analysis. In *An Interdisciplinary Approach to Discourse on Populism* (pp. 47–70). Routledge. https://doi.org/10.4324/9781003610489-5 [A]
- Ross, B., Rist, M., Carbonell, G., Cabrera, B., Kurowsky, N., & Wojatzki, M. (2016). Measuring the reliability of hate speech annotations: The case of the European refugee crisis. *Proceedings of NLP4CMC III*, 6–9. https://doi.org/10.17185/duepublico/42132 [A]
- Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H., & Pierrehumbert, J. (2021). HateCheck: Functional tests for hate speech detection models. *Proceedings of ACL-IJCNLP 2021*, 41–58. https://doi.org/10.18653/v1/2021.acl-long.4 [F, parts]
- Sachdeva, P. S., Barreto, R., Bacon, G., Sahn, A., von Vacano, C., & Kennedy, C. J. (2022). The Measuring Hate Speech corpus: Leveraging Rasch measurement theory for data perspectivism. *Proceedings of NLPerspectives 2022*, 83–94. https://aclanthology.org/2022.nlperspectives-1.11/ [F]
- Sackett, D. L., & Haynes, R. B. (2002). The architecture of diagnostic research. *BMJ*, 324(7336), 539–541. https://doi.org/10.1136/bmj.324.7336.539 [M]
- Samory, M., Sen, I., Kohne, J., Flöck, F., & Wagner, C. (2021). "Call me sexist, but…": Revisiting sexism detection using psychological scales and adversarial samples. *Proceedings of ICWSM*, 15, 573–584. https://doi.org/10.1609/icwsm.v15i1.18085 [F, of arXiv:2004.12764]
- Sanguinetti, M., Poletto, F., Bosco, C., Patti, V., & Stranisci, M. (2018). An Italian Twitter corpus of hate speech against immigrants. *Proceedings of LREC 2018*. https://aclanthology.org/L18-1443/ [F, parts]
- Snow, D., Benford, R., McCammon, H., Hewitt, L., & Fitzgerald, S. (2014). The emergence, development, and future of the framing perspective. *Mobilization*, 19(1), 23–46. https://doi.org/10.17813/maiq.19.1.x74278226830m69l [M]
- Sönning, L. (2024). Down-sampling from hierarchically structured corpus data. *International Journal of Corpus Linguistics*, 29(4), 507–533. https://doi.org/10.1075/ijcl.23079.son [A]
- Sönning, L. (2025). Case-control down-sampling in corpus research. Preprint. https://doi.org/10.31219/osf.io/g74bk_v1 [A]
- Sorensen, C. C., et al. (2022). The Tool for Evaluating Media Portrayals of Suicide (TEMPOS): Development and application of a novel rating scale to reduce suicide contagion. *International Journal of Environmental Research and Public Health*, 19(5), 2994. https://doi.org/10.3390/ijerph19052994 [F]
- Sounderajah, V., et al. (2025). The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nature Medicine*, 31(10), 3283–3289. https://doi.org/10.1038/s41591-025-03953-8 [M]
- Stanisz, T., Drożdż, S., & Kwapień, J. (2024). Statistics of punctuation in experimental literature: the remarkable case of "Finnegans Wake" by James Joyce. *Chaos*, 34, 083124. https://doi.org/10.1063/5.0203530 [M]
- Stewart, I., & Eisenstein, J. (2018). Making "fetch" happen: The influence of social and linguistic context on nonstandard word growth and decline. *Proceedings of EMNLP 2018*, 4360–4370. https://doi.org/10.18653/v1/D18-1467 [F, parts]
- Stryker, J. E., Wray, R. J., Hornik, R. C., & Yanovitzky, I. (2006). Validation of database search terms for content analysis: The case of cancer news coverage. *Journalism & Mass Communication Quarterly*, 83(2), 413–430. https://doi.org/10.1177/107769900608300212 [M]
- Swim, J. K., Aikin, K. J., Hall, W. S., & Hunter, B. A. (1995). Sexism and racism: Old-fashioned and modern prejudices. *Journal of Personality and Social Psychology*, 68(2), 199–214. https://doi.org/10.1037/0022-3514.68.2.199 [M]
- Taboada, M. (2024). Topic modelling is a means to an end. *Discourse Studies*, 27(4), 682–684. https://doi.org/10.1177/14614456241298915 [M]
- Tay, D. (2017). Time series analysis of discourse: A case study of metaphor in psychotherapy sessions. *Discourse Studies*, 19(6), 694–710. https://doi.org/10.1177/1461445617727187 [A]
- Tay, D. (2019). *Time series analysis of discourse: Method and case studies*. Routledge. https://doi.org/10.4324/9780429505881 [M]
- Tay, D. (2020). A computerized text and cluster analysis approach to psychotherapy talk. *Language and Psychoanalysis*, 9(1), 4–25. https://doi.org/10.7565/landp.v9i1.1701 [A]
- Tay, D. (2024). *Data analytics for discourse analysis with Python: The case of therapy talk*. Routledge. https://doi.org/10.4324/9781003360292 [M]
- Tromble, R., & Meffert, M. F. (2016). The life and death of frames: Dynamics of media frame duration. *International Journal of Communication*, 10, 5079–5101. Open access, no DOI. [F]
- Umarova, K., et al. (2024). Xenophobia Meter: Defining and measuring online sentiment toward foreigners on Twitter. *Proceedings of ICWSM*, 18, 1517–1530. https://doi.org/10.1609/icwsm.v18i1.31406 [A, W]
- Umemneku Chikere, C. M., Wilson, K., Graziadio, S., Vale, L., & Allen, A. J. (2019). Diagnostic test evaluation methodology: A systematic review of methods employed to evaluate diagnostic tests in the absence of gold standard. An update. *PLOS ONE*, 14(10), e0223832. https://doi.org/10.1371/journal.pone.0223832 [F, parts]
- Verschueren, J. (2001). Predicaments of criticism. *Critique of Anthropology*, 21(1), 59–81. https://doi.org/10.1177/0308275X0102100104 [M]
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: A novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574. https://doi.org/10.1177/0272989X06295361 [M]
- Vidgen, B., & Yasseri, T. (2020). Detecting weak and strong Islamophobic hate speech on social media. *Journal of Information Technology & Politics*, 17(1), 66–78. https://doi.org/10.1080/19331681.2019.1702607 [F, parts]
- Washington Office of Superintendent of Public Instruction (2009). *Washington models for the evaluation of bias content in instructional materials*. [F] · (2026). *Screening for biased content in instructional materials*, version 2.5. [F]
- Whiting, P. F., et al. (2011). QUADAS-2: A revised tool for the quality assessment of diagnostic accuracy studies. *Annals of Internal Medicine*, 155(8), 529–536. https://doi.org/10.7326/0003-4819-155-8-201110180-00009 [M]
- Winter, B., & Grice, M. (2021). Independence and generalizability in linguistics. *Linguistics*, 59(5), 1251–1277. https://doi.org/10.1515/ling-2019-0049 [A]
- Yoder, M., Ng, L., Brown, D. W., & Carley, K. (2022). How hate speech varies by target identity: A computational analysis. *Proceedings of CoNLL 2022*, 27–39. https://doi.org/10.18653/v1/2022.conll-1.3 [F, parts]
- Zhu, J., & Jurgens, D. (2021). The structure of online social networks modulates the rate of lexical change. *Proceedings of NAACL 2021*, 2201–2218. https://doi.org/10.18653/v1/2021.naacl-main.178 [F, parts]
- Žagar, I. Ž. (2021). *Four critical essays on argumentation*. Pedagoški inštitut. https://doi.org/10.32320/978-961-270-336-3 [one page, through a reading tool]

Cited through the earlier notes: Breeze 2011, Widdowson 1995 and 2004, Fairclough (note 01); Bestgen, Gries, Hardie, Kanner, Lijffijt and others (note 02); Leeflang (note 05).
