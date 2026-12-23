# Similar projects on GitHub

Date of searches: 23 December 2026. GitHub repository search (REST API), 29 queries in English, Spanish and Portuguese: names and descriptions (critical discourse analysis, análisis crítico del discurso, análise crítica do discurso, corpus-assisted discourse, discourse-historical approach, media bias, propaganda, framing, persuasion techniques, dehumanisation, racism, sexism, populism, corpus or discourse MCP servers), topics (critical-discourse-analysis, discourse-analysis, corpus-linguistics) and README texts (critical discourse analysis with LLM, van Dijk, prompts, questionnaire or score or index; Fairclough; análisis crítico del discurso). Only the first 12 to 20 results of each query were seen.

**Read-level tags**: [R] README read in full or in large part; [F] README and some of the project's own files read; [L] only its line in the results list. Nothing was cloned, installed or run, so what follows is what each project says about itself.

## 1. Closest projects

| Project | What it is | State and licence | What it has that matters here |
|---|---|---|---|
| Halfofthesky/reading-protocolized [F] | Instructions for assistants: social actors, social action, transitivity, appraisal, legitimation, discourse-historical strategies, narrative, metaphor | version 1.0.1, 11 December 2026; CC BY-NC 4.0 | closed list of codes, exact quotation and location for every row, scripts that check quotations and count; a table of what was stable between runs and what to reread |
| klab-ilc-cnr/critical-discourse-analysis [F] | Material of a pilot by an Italian group: articles on Gaza, eight closed questions, prompts, answers of human raters and of two models | no licence stated | the closest thing to a questionnaire on a text. Its questions are tied to one event and give no total |
| mvega09/lente [R] | Teaching tool in Spanish for secondary school pupils, from the University of Manizales: macrostructure, superstructure and microstructure of a news item | December 2026; all rights reserved | the teacher approves every analysis of the model before it is used; quotations are verified |
| lirikpuspita-stack/CDAV-2.0 [R] | Browser tool in Indonesian with ten approaches and no language model | September 2026; no licence stated | keeps apart the researcher's input, what is measured, candidates, interpretation, and claims that still need context |
| PsychandMe/cda-workbench [R] | Browser page on Fairclough's three dimensions with six feature detectors | November 2026; MIT | densities per 1,000 words; each mark is presented as a reason to look |
| orichter84/news_analyser [R] | News analysis with indices of extremism, manipulation and unfounded certainty, and 28 techniques | October 2026; AGPL-3.0 | the closest thing to a thermometer. No validation of the indices was seen in the part read |
| katjkennedy/hai-research-skills [R] | Instructions for assistants for qualitative discourse research: document screening, codebook, coding, Fairclough write-up | August 2026; MIT | "screening" here means inclusion of documents in a study, not a score of the text |
| waleedmandour/CorpusMind [R] | Corpus linguistics and multimodal analysis, English and Arabic in full | version 2.0.8; AGPL-3.0 | says openly when a tool is not available for a language |
| motajama/discourseLab [R] | Local program for coding by hand | beta; GPL-2.0 | links segments, codes, actors and research questions |

Others read and less close: TomiToivio/LaclauGPT-Data-Analysis, wtn273/txdot-uam-discourse (planned, all its steps still open), noemi-difiandra/masters-thesis--cda-llm, tiborequiem/rhetor (bias of sentences, trained on BABE), Mathieu-Aristegui/youtube-discourse-network-toolkit, joserolania-boop/CDA_models_tool, guadapascal/CCDA-aap, professordyx/qda-integrated-report and yashmary18224-stack/discourse-lens (one prompt with four sections).

**Verdict.** No project was found that combines a short questionnaire scoring a text, a profile by form of domination, and an evaluation as a diagnostic test. This means not found by the searches above, not proof that none exists.

**Same name.** yashmary18224-stack/discourse-lens, created on 27 July 2026, is also called DiscourseLens and also does critical discourse analysis with a model.

## 2. What the tests of reading-protocolized show

Its author compared runs of the same module on the same text (between two and three runs, one or two models, small tests, mostly one Russian text). For the critical discourse modules, the share of passages found by both runs went from 0.47 to 0.92, and the agreement on how to code the shared passages was usually higher. The weak points it reports: hidden agents and nominalisations, the strength and target of evaluations, leading topoi, and whether an argument is the author's own or quoted in order to refute it. The author also warns that agreement between runs shows stability, not correctness.

This matches our own results: agents left out and missing voices are the least reliable parts of the screen.

## 3. What this suggests for the program

1. **Say what is stable and what must be reread**, by question and by level of analysis, next to each result. Source: reading-protocolized. Check: the figures come from repeated runs on our own test texts, not from theirs.
2. **Record whose voice a passage is** (author, quoted, quoted in order to refute) as a field of the answer and not only as a warning. Needed for texts that denounce racism or sexism by quoting it.
3. **Two passes compared** as a function of the program: same text, two independent runs, and a list of what only one of them found.

Ideas can be reused; texts cannot. The first project does not allow commercial use, and the second, third and fourth state no open licence, so none of their wording may be copied into this repository.
