# Corpus-linguistic statistics for a CDA/CDS app: formulas, fixtures, reporting rules

Research date: 2026-12-22. **I have no Web of Science or Scopus subscription; neither was searched.** Sources: Crossref, OpenAlex (rate-limited near the end), PubMed, ACL Anthology, web search (not a Google Scholar export) and open PDFs/pages. No journal-indexing claims are made. A DOI-resolution log is in the last section.

**Conventions.** [Key] = source in the reference list. † = number I computed (plain Python, script \`fixtures.py\` next to this file). "pub" = the number is printed in the source and † reproduces it. "recall" = input data typed from memory of the source, not re-read; re-check before citing it as published. UNVERIFIED = not confirmed. Where a formula is standard and I did not re-read the original, the key names the originating work.

**Read depth (matters for trust).** Text read, at least the relevant parts: Rayson-LL, Krippendorff11, Gries08, LijffijtGries12, Gries13, Gries21, Stefanowitsch03, Evert08 manuscript, Monroe08, Rychly08, SkE-stat, SkE-ARF, Hardie14, Law11, Porras20, Munoz06 and manual, Wongpakaran13, LancsBox, tlda, LexRich, koRpus. Abstract (sometimes truncated) only: Kilgarriff05, Koplenig19, Lijffijt16, Egbert19, Egbert20, Burch17, Gries22, Baker08, Brookes19, vanAtteveldt21, Maier18, Grimmer13, Pojanapunya18, Sonning23, Zenker21, McCarthy10, Artstein08, Gablasova17, Brezina15, Kanner25, Wolfer25, Krippendorff04, CovingtonMcFall10, Evert17, FdezVivanco25, Schmid13, Gries15. **Every other key: bibliographic record only; what it is cited for is standard knowledge not re-checked against the text.** Verify those before quoting them in user-facing explanations.

## 0. Decisions for the product

1. Statistics produce **candidates for reading**, not findings. Every number must link to concordance lines and text counts; corpus methods in CDA work by directing the analyst to patterns and representative texts for qualitative analysis [Baker08]. This is the direct remedy for "summary plus labels".
2. **The text is the sampling unit.** Word-level G2/χ² assumes independent tokens, which is false [Kilgarriff05][Lijffijt16]. Default tests: Wilcoxon rank-sum, Welch t or bootstrap over per-text rates [Lijffijt16][Sonning23].
3. **Never rank by a p-value or G2.** Rank by an effect size, filter by evidence and dispersion [Hardie14][Gries21].
4. Keyword lists depend on the metric: LL favours commoner words suited to genre description, odds ratio favours specialised words suited to critical analysis [Pojanapunya18]. Show the metric and let the analyst switch.
5. **Single text:** no dispersion across texts and no population inference. Give counts, concordances, and at most a descriptive Log Ratio against a named reference corpus.
6. Keep LLM output away from arithmetic: compute deterministically, pass numbers plus concordances to the model.

## 1. Frequency

Contingency notation used throughout keyness: a, b = item frequency in target and reference; c, d = corpus sizes; N = c+d.

| Statistic | Formula | Fixture | Notes |
|---|---|---|---|
| Per million | f/N·10^6 | 150 in 10^6 → 150 pmw † | Store raw f and N too. Normalised lists stayed comparable across corpus sizes in one six-language test [Wolfer25] |
| Wilson score CI | (p+z²/2n ∓ z·√(p(1−p)/n+z²/4n²))/(1+z²/n) [Wilson27] | x=81,n=263 → .2553–.3662 † (recall: Newcombe's table [Newcombe98]); x=15,n=10^6 → 9.09–24.75 pmw †; x=0,n=10 → 0–.2775 † | Prefer over Wald [Brown01]. Valid only for independent trials: for tokens use bootstrap over texts [Gries22] |
| Text bootstrap CI | resample **texts** with replacement (B≥10 000, my recommendation), recompute pooled rate, take percentiles [Gries22][Lijffijt16] | property test: identical rate in all equal-size texts → zero-width CI | Fix and record the seed |
| ARF | v=N/f; d_i = cyclic gaps between positions; ARF=(1/v)·Σmin(d_i,v) [Savicky02] | N=60, positions 0,11,13,16,56 → **2.667** † (Sketch Engine documents this example [SkE-ARF]) | 1 ≤ ARF ≤ f; depends on text order in the corpus |
| Zipf / Zipf–Mandelbrot | f(r)=C/r^α ; C/(r+β)^α [Piantadosi14] | C=1000, α=1, r=10 → 100 † | Descriptive only; a Zipf-like fit is not evidence about discourse [Piantadosi14] |

## 2. Keyness

**Worked fixture K** (a=150, c=1 000 000, b=50, d=2 000 000; all † unless stated):

| Measure | Formula | Value on K |
|---|---|---|
| Expected | E1=c(a+b)/N, E2=d(a+b)/N [Rayson-LL] | 66.667, 133.333 |
| G2, 2-term | 2(a ln(a/E1)+b ln(b/E2)); 0·ln0=0; sign from relative frequencies [Rayson-LL][Rayson00] | **145.196** |
| G2, 4-term | 2ΣO ln(O/E) over [[a,b],[c−a,d−b]] [Dunning93] | **145.207** |
| χ² / Yates | Σ(O−E)²/E ; with −0.5 | 156.260 / 154.391 |
| BIC (approx. Bayes factor) | G2 − df·ln N, df=1 [Wilson13 via Rayson-LL] | 130.282 (2-term G2) |
| %DIFF | (NF_t−NF_r)·100/NF_r [Gabrielatos12 via Rayson-LL; Gabrielatos18] | 500.0 |
| Log Ratio | log2((a/c)/(b/d)) [Hardie14] | 2.585 |
| Relative risk | (a/c)/(b/d) | 6.000 |
| Odds ratio | (a/(c−a))/(b/(d−b)) | 6.0008 |
| OR 95% CI | exp(ln OR ∓ 1.96·√(1/a+1/(c−a)+1/b+1/(d−b))) | 4.357–8.264 |
| Log Ratio 95% CI (token-independence only) | log2 RR ∓ 1.96·√(1/a−1/c+1/b−1/d)/ln2 | 2.123–3.047 |
| Simple maths | (fpm_t+n)/(fpm_r+n) [Kilgarriff09][SkE-stat] | n=1: 5.808; n=100: 2.000 |
| phi | √(χ²/N) | .0072 |

- **Interpretation.** G2 critical values (df=1): 3.84, 6.63, 10.83, 15.13 for p<.05/.01/.001/.0001 [Rayson-LL]. BIC: 0–2 bare mention, 2–6 positive, 6–10 strong, >10 very strong [Rayson-LL]. Log Ratio: +1 = doubling of the ratio; 0 = "lockword" [Hardie14] (ratio .0006/.0002=3 is the source's example; log2=1.585 †).
- **Zeros.** Rayson's wizard substitutes 0.5 for a zero frequency in effect sizes [Rayson-LL]: b=0 on K → LR 9.229 †. Flag such rows "absent from reference".
- **2- vs 4-term.** Nearly equal for rare words; the 4-term is the contingency-table G2. Pick one, name it. Rayson uses the 2-term form [Rayson-LL].
- **ELL** (Johnston): commonly G2/(N·ln minE) [Johnston06] — formula UNVERIFIED (not re-read); not recommended for UI.
- **Critique.** G2 conflates frequency with association [Gries21]; NHST on corpus frequencies rests on unmet assumptions [Koplenig19]; Cochran-style minimum expected frequencies were examined by [Rayson04] (thresholds UNVERIFIED here, so none given).

**Recommended defaults (my synthesis):** show LR + 95% CI from text bootstrap, raw and pmw frequencies, range in both corpora, dispersion; filter by a minimum range (e.g. ≥ max(3 texts, 5%)) and BH-adjusted text-level p; G2/BIC as secondary columns. No published universal cut-off for LR or %DIFF was found.

### 2.1 Log-odds with informative Dirichlet prior [Monroe08]
δ_w = ln((y1+α_w)/(n1+α0−y1−α_w)) − ln((y2+α_w)/(n2+α0−y2−α_w)); Var≈1/(y1+α_w)+1/(y2+α_w); z=δ/√Var. α_w = α0·(background frequency of w)/(background size). The source gives no small numeric example; fixture †: K with α0=1000, α_w=0.1 → δ=1.7901, Var=.026622, **z=10.971**. α0=500, α_w=.05 → z=10.972. Good default ranking: shrinks rare words. Still token-independent; report α0 and the background.

### 2.2 Text dispersion keyness [Egbert19]
Same G2, with a,b = **number of texts containing w**, c,d = number of texts [Egbert19][Gries21]. Fixture: a=2 of 3 texts, b=6 of 8 (table shown in [Gries21]) → 4-term G2 = **0.0745** †. Authors report better content-generalisability and distinctiveness than four alternatives [Egbert19]. Limits: discards within-text frequency and part size [Gries21]; needs many texts of comparable length.

### 2.3 Gries 2021: keyness as two dimensions [Gries21]
KL divergence of p(corpus|w) from corpus size shares: D = Σ p_i log2(p_i/q_i), signed towards the preferred corpus; combine with a dispersion difference. Fixture (pub): "college" a=106, b=26, corpus sizes 117 289 / 445 730 → **D=1.168** †=pub. (Same table: 4-term G2 213.783, 2-term 213.716 †.) Source also gives D≈0.0006, G2≈0.151 for a proportionally distributed word ("instead"; counts not extracted).

### 2.4 Text-level tests [Lijffijt16]
Per-text relative frequencies. Wilcoxon rank-sum fixture †: S=[5,7,9], T=[1,2,3] → U=9, exact two-sided p=0.10. Bootstrap: resample texts in each corpus, count how often mean(S*) ≤ mean(T*), convert to a two-sided p with +1 smoothing (exact estimator per [Lijffijt16], body not re-read). Property test: every S rate > every T rate → minimal attainable p. The authors recommend t, Wilcoxon or bootstrap, and found word-independence overstates significance, especially for poorly dispersed words [Lijffijt16]. A 32-metric evaluation favoured Wilcoxon and dispersion-based measures for one task (key verbs in academic writing) [Sonning23].

## 3. Association (collocation)

O = co-occurrences, f1 node, f2 collocate, N; E=f1·f2/N. **With window spans the usual correction is E=f1·f2·span/N** [Evert08]; record which you use.

**Fixture A** †: O=30, f1=1000, f2=500, N=10^6 (no span correction), E=0.5.

| Measure | Formula | Fixture A | Bias / use |
|---|---|---|---|
| MI [Church90] | log2(O/E) | 5.907 | effect size; inflates rare pairs; always with min frequency [Evert08] |
| MI2 / MI3 | log2(O^k/E) [Evert08] | 10.814 / 15.721 | heuristic reduction of low-frequency bias |
| local MI | O·log2(O/E) [Evert08] | 177.21 | behaves like significance |
| t-score | (O−E)/√O | 5.386 | favours frequent pairs |
| z | (O−E)/√E | 41.72 | — |
| Dice / logDice [Rychly08] | 2O/(f1+f2) ; 14+log2 Dice | .040 / **9.356** | independent of N; max 14; +1 = twice as often [Rychly08] |
| G2 [Dunning93] | 4-term | 189.32 | evidence, two-sided: check O>E |
| ΔP [Gries13] | ΔP(2\|1)=O/f1−(f2−O)/(N−f1); ΔP(1\|2)=O/f2−(f1−O)/(N−f2) | .02953 / .05903 | directional, range −1..1 |
| Lexical gravity [Daudaravicius04][Gries10LG] | log(O·types_after(w1)/f1)+log(O·types_before(w2)/f2) | types 400, 200, base 2: 7.170 † | uses type variety; needs positional type counts; log base/formula from memory, UNVERIFIED |

Published fixtures:
- [Evert08]: pair-token sample, "young gentleman" signature (O,f1,f2,N)=(1,3,3,9) (pub) → E=1, MI=0, t=0, z=0, ΔP=0, G2=0, Dice=.333, logDice=12.415 †. Good independence/edge test (high logDice despite independence).
- [Stefanowitsch03] Table 3, used as a 2×2 table: O=14, f1=35, f2=8 620, N=10 206 300 (pub) → MI 8.888, t 3.734, z 81.26, logDice 5.728, G2 151.09, ΔP(word\|cxn) .3992, ΔP(cxn\|word) .00162 †.

**Network and window reporting.** [Brezina15] (GraphColl): make explicit the statistic, its cut-off, window span L/R, minimum collocate and collocation frequency, and filters ("CPN" notation). LancsBox manual lists these formulas [LancsBox]. [Gablasova17] argues measures answer different questions and should not be swapped as if equivalent. Conventional cut-offs MI≥3, t≥2, O≥5 are habits, not derived thresholds (UNVERIFIED origin). Downsampled concordances can change collocate rankings [Kanner25].

### 3.1 Collostructional analysis [Stefanowitsch03]
Collexeme analysis: 2×2 of word × construction, one-tailed Fisher–Yates exact p (hypergeometric tail); strength often −log10 p. Fixture (pub): accident in [N waiting to happen]: cells 14 / 21 / 8 606 / 10 197 659 → **p=2.12E-34** †=pub (−log10=33.67). Disaster: p=1.36E-33 (pub). Critique: p mixes effect and sample size; corpus-total definition matters [Schmid13]; rebuttal [Gries15]. Implement: report −log10p **and** ΔP or log OR; compute in log space.

## 4. Dispersion

n parts, v_i frequency in part i, f=Σv, s_i part size share, R_i=v_i/size_i, r_i=R_i/ΣR. Formulas as implemented in [tlda] and [Gries08][LijffijtGries12][Burch17].

| Measure | Formula (1 = even unless said) |
|---|---|
| Range | parts with v_i>0 |
| Juilland D [Juilland64] | 1 − (popSD(R)/mean R)/√(n−1) |
| Carroll D2 [Carroll70] | −Σ r_i log2 r_i / log2 n |
| Rosengren S [Rosengren71] | (Σ√(s_i v_i))² / f |
| DP [Gries08] (**0 = even**) | ½Σ\|v_i/f − s_i\| |
| DPnorm [LijffijtGries12] (0 = even) | DP/(1−min s_i) |
| DA [Burch17] | 1 − mean_{i<j}\|R_i−R_j\| / (2·mean R) |
| D_KL [Gries21][Gries24] (0 = even) | Σ(v_i/f) log2((v_i/f)/s_i) |

**Fixture G** [Gries08]: 5 parts of 10 tokens: \`bamnibeupk|basatbewqn|bcagabesta|baghabeaat|bahaabeaxa\` (letters = words). "a" v=(1,2,3,4,5):
D=.7643, D2=.9256, S=.9368, DP=.2, DPnorm=.25, DA=.6667, D_KL=.1727 † (D2≈.926 and S≈.937 are printed in the source).
"e"/"b" (equal in every part): D=D2=S=DA=1, DP=0. "x" (one occurrence, last part): D=0, D2=0, S=.2, DP=.8, DPnorm=1, DA=0, D_KL=2.322 †.

**Correction fixtures** (pub [LijffijtGries12]): equal parts v=(2,1,0) → DP .333, DPnorm .5; sizes (.4,.3,.3), shares (.6,.2,.2) → DP .2, DPnorm .2857. [Gries08] extreme: sizes (1,1,98)%, shares (98,1,1)% → DP .97.

**Edge cases.** f=0 → undefined (null, not 0). n=1 → D, D2, DA undefined. Unequal parts break the original DPnorm [LijffijtGries12]. Juilland D tends towards 1 as parts multiply (my recollection of the literature, UNVERIFIED). Values depend on what a "part" is: use texts or other meaningful units, not arbitrary slices [Egbert20]. Burch et al. prefer the pairwise-difference index DA [Burch17]. D_KL normalisations differ (e.g. [tlda] uses 1/(1+D_KL), conventional direction): report raw D_KL or name the transform. Dispersion correlates with frequency; a min–max frequency adjustment has been proposed [Gries22][tlda]. DPnorm/D_KL criticisms and replies exist [Nelson23][Gries-corr24].

## 5. Lexical diversity and density

| Index | Formula / algorithm |
|---|---|
| TTR | V/N — length dependent [CovingtonMcFall10] |
| Guiraud R / Herdan C | V/√N ; ln V/ln N — still length dependent [Tweedie98] |
| MATTR [CovingtonMcFall10] | mean TTR of all windows of W tokens (step 1); N<W → report as TTR/NA |
| MTLD [McCarthy10] | walk text; when running TTR reaches the threshold (.72) count 1 factor and reset; remainder adds (1−TTR_rem)/(1−.72); MTLD=N/factors; mean of forward and backward |
| HD-D [McCarthy07][McCarthy10] | Σ_types (1 − C(N−f,s)/C(N,s))·(1/s), s=42; needs N≥42; approximates vocd-D |

No numeric MTLD example could be extracted from the paper (full text not retrieved). **Fixture L** †: "the cat sat on the mat and the dog sat on the rug and the cat saw the dog" (N=19, V=9): TTR .4737; Guiraud 2.0647; Herdan .7462; MTLD forward 10.593 (1.7937 factors), backward 12.581 (1.5102), mean **11.587** (strict "TTR < .72" trigger, as I coded it); MATTR W=5 .8933, W=10 .7200; HD-D with s=10 .6523. **Implementation trap:** the open LexicalRichness code closes a factor at TTR ≤ threshold [LexRich]; koRpus exposes the factor size and a min-token option [koRpus]. Pin <, ≤ and tokenisation in the tests.

Evidence: MTLD was the only index in the validation set not varying with length, and the authors advise reporting MTLD, vocd-D/HD-D and Maas together [McCarthy10]; in L2 essays MATTR and MTLD were most stable, MATTR across all lengths [Zenker21]. MATTR has trade-offs [Bestgen25] (only title/record checked). Do not compare values across languages or tokenisers (my inference; Spanish is morphologically richer: state lemma vs form).

**Lexical density** = content words / all tokens ·100 (Ure's proportion of lexical items; original chapter UNVERIFIED). Depends on the POS tagger's function-word definition; publish the tag list. Fixture † definitional: 6 content words in 10 tokens → 60%.

## 6. Readability

W words, S sentences, Sy syllables.

| Index | Formula | Fixture (W=100,S=5) † |
|---|---|---|
| Flesch RE (en) [Flesch48] | 206.835 − 1.015·W/S − 84.6·Sy/W | Sy=150 → 59.64 |
| Flesch–Kincaid grade [Kincaid75] | .39·W/S + 11.8·Sy/W − 15.59 | Sy=150 → 9.91 |
| Szigriszt-Pazos / IFSZ (es) [Szigriszt93 via Porras20] | 206.835 − 62.3·Sy/W − W/S | Sy=200 → 62.24 |
| Fernández Huerta as usually printed [FH59 via Law11] | 206.84 − .60·P − 1.02·F (P = syllables/100 words, F = **sentences**/100 words) | Sy=200 → **81.74** |
| FH as corrected by Law [Law11] | 206.84 − 60·Sy/W − 1.02·W/S | Sy=200 → **66.44** |
| Legibilidad µ [Munoz06] | (n/(n−1))·(x̄/σ²)·100, x̄,σ² of letters per word | see below |

- **FH is probably misprinted/inverted at source:** as printed, more sentences lower the score [Law11]. Offer the corrected form, label it, or drop FH and use IFSZ. A secondary article also prints a wrong constant 286.84 [Porras20]; do not copy it.
- **INFLESZ** is a band scale on IFSZ, not another formula: 0–40 very difficult, 40–55 somewhat difficult, 55–65 normal, 65–80 fairly easy, >80 very easy [Barrio08 table as reproduced in Porras20].
- **µ fixture conflict:** the manual's example (18 words, mean 6.9444, variance 13.5844) prints 51.12, which equals x̄/σ²·100 **without** n/(n−1); with the factor it is 54.12 † [Munoz-manual]. Likely the printed variance already is the corrected (n−1) one — but then the factor in the formula must not be applied twice. My test sentence "El análisis del discurso estudia cómo el lenguaje construye relaciones de poder" (letter counts 2,8,3,8,7,4,2,8,9,10,2,5): x̄=5.667, population σ²=8.222 → µ=75.18 with factor; using sample variance plus factor gives 68.92 †.
- Caveat: these formulas use surface length only; a recent Spanish review criticises exactly this [FdezVivanco25]. Never present readability as ideological or comprehension evidence. Syllabification and sentence splitting must be tested separately.

## 7. Multivariate methods

- **Multidimensional analysis** [Biber88]: normalise ~67 features per text, z-score, factor analysis, dimension score = Σz(positive features) − Σz(negative). Projecting onto Biber's English 1988 dimensions (as the MAT tagger does [Nini19]) is not valid for Spanish (inference). The usual loading cut-off |.35| is UNVERIFIED here. Toy test †: z=(1.0, 0.5 | −1.0) → score 2.5.
- **Correspondence analysis** [Greenacre17][Glynn14]: SVD of standardised residuals S=D_r^-½(P−rc')D_c^-½; inertia=χ²/N. Fixture (recall of the artificial "smoke" table [smoke]; † values): rows (4,2,3,2),(4,3,7,4),(25,10,12,4),(18,24,33,13),(10,6,7,2) → χ² 16.442, inertia **.08519**, axis 1 .07476 (**87.8%**), axis 2 .01002 (11.8%). Report % inertia per axis; do not read distances between a row point and a column point in symmetric maps [Greenacre17]; axis signs are arbitrary (test absolute values).
- **Clustering** [Moisl15]: report features, scaling, distance, linkage; dendrograms always yield clusters, so check stability (resampling) and compare linkages. Toy test †: 1-D points 0,1,5, average linkage: merge at 1, then 4.5.
- **Stylometry.** Burrows Δ = (1/m)Σ|z_i(test)−z_i(candidate)|, z from the candidate-corpus mean and SD of the m most frequent words [Burrows02][Argamon08]. Cosine Δ = 1−cos of z-vectors [SmithAldridge11]; vector length normalisation is what drives its gain [Evert17]. Fixture †: A(60,20,10), B(50,30,12), C(70,15,8), test (62,19,11), sample SD → mean (60,21.667,10), SD (10,7.638,2); Δ to A .2770, B 1.0467, C .9412; cosine Δ .4560, 1.0706, .9955. Authorship measure only: not evidence of ideology. Validated mainly on long texts (UNVERIFIED minimum length).

## 8. Inter-coder agreement

- Percent: A_o = matches/N. Cohen κ=(A_o−A_e)/(1−A_e), A_e=Σp_i· p_·i [Cohen60]. Gwet AC1: A_e=Σπ_k(1−π_k)/(q−1), π_k averaged marginal [Gwet08]. Fleiss κ: P_i=(Σn_ij²−n)/(n(n−1)), P_e=Σp_j² [Fleiss71]. Krippendorff α=1−D_o/D_e, any number of coders, missing data, metrics [Krippendorff11][Hayes07].

**Published fixtures**
- [Krippendorff11] binary, Meg=0100000010, Owen=1110010000 → **α=.095** (pub †). Same data: A_o=.60, κ=.091, AC1=.310 †.
- [Krippendorff11] 4 coders × 12 units with gaps (units 1..12; "." missing):
  A: 1 2 3 3 2 1 4 1 2 . . .
  B: 1 2 3 3 2 2 4 1 2 5 . 3
  C: . 3 3 3 2 3 4 2 2 5 1 .
  D: 1 2 3 3 2 4 4 1 2 5 1 .
  → nominal **.743**, ordinal **.815**, interval **.849** (all pub, reproduced †; 40 pairable values).
- [Wongpakaran13] one rater pair, 19 subjects, prevalence 2/19: table [[15,1],[1,2]] (cells reconstructed by me from the reported figures) → agreement 89%, **κ=.604, AC1=.857** (pub †). Scott's π equals κ here.
- Fleiss κ (recall of the common 10 subjects × 14 raters × 5 categories teaching table; rows of counts 0,0,0,0,14 / 0,2,6,4,2 / 0,0,3,5,6 / 0,3,9,2,0 / 2,2,8,1,1 / 7,7,0,0,0 / 3,2,6,3,0 / 2,5,3,2,2 / 6,5,2,1,0 / 0,2,2,3,7) → P̄=.378, P_e=.213, **κ=.210** †.

**Thresholds.** Krippendorff: rely on α≥.800; .667–.800 only for tentative conclusions [Krippendorff04]. Landis–Koch bands (.41–.60 moderate, .61–.80 substantial, >.80 almost perfect) are arbitrary conventions [Landis77]. Artstein & Poesio stress that interpretation is hard, especially for weighted coefficients [Artstein08]. High agreement with low κ under skewed prevalence is a known paradox [Feinstein90]. **Report** α (with bootstrap CI), % agreement, confusion matrix, category prevalence, number of coders and units; per category, not only overall. LLM-as-coder counts as a coder and must be validated against humans.

## 9. Multiple testing

Bonferroni p≤α/m. Holm step-down: compare sorted p_(i) with α/(m−i+1), stop at first failure [Holm79]. BH step-up: largest i with p_(i)≤(i/m)·α, reject 1..i; controls FDR [BH95] (under independence/positive dependence).

Fixture (p-values recall of the example in [BH95]; results †): .0001 .0004 .0019 .0095 .0201 .0278 .0298 .0344 .0459 .3240 .4262 .5719 .6528 .7590 1.000 → Bonferroni 3 rejections, Holm 3, **BH 4**. Adjusted BH (first 8): .0015 .003 .0095 .03562 .0603 .06386 .06386 .0645. Adjusted Holm (first 5): .0015 .0056 .0247 .114 .2211. The family is **all items tested**, not the ones displayed.

## 10. Contingency tables

- Cramér's V=√(χ²/(N·(min(r,c)−1))); phi for 2×2. Cohen's w anchors .1/.3/.5 are generic conventions [Cohen88], not corpus-specific.
- Adjusted residual (O−E)/√(E(1−row/N)(1−col/N)) [Haberman73]; |res|>1.96 flags a cell (before multiplicity correction).
- Fixture †: [[30,10,20],[15,25,20]] → χ²=11.429, G2=11.738, V=.3087, residuals row 1: 2.828, −3.013, 0 (row 2 mirrored).
- OR CI as in §2; undefined with a zero cell (add .5 and say so). Tokens nested in speakers/texts need mixed-effects models, not one χ² (inference from [Lijffijt16][Brezina14]).

## 11. Why a corpus is not a bag of words, and sample size

- Word choice is never random, so with enough data the null is almost always rejected and rejection does not show the association matters [Kilgarriff05]; follow-up arguing effect sizes and corrections [Gries05].
- Random-sampling assumptions behind inference about "the language" are usually unmet [Koplenig19].
- Pooled sociolinguistic data can yield significance for arbitrary speaker groupings [Brezina14] (from a search summary; article body not read).
- Report: corpus design, population claimed, sampling, N texts and tokens, text length distribution, tokeniser/lemmatiser, case/stopword handling, reference corpus (results change with it [Pojanapunya21]).
- **Sample size:** no defensible universal minimum. Design for the variability of the feature and register [Biber93][Egbert22]. Common features stabilise in shorter samples than rare ones (Biber 1993; specific figures not re-checked, UNVERIFIED). App rule of thumb (my proposal, not literature): suppress text-level p-values below ~10 texts per group and say why.

## 12. Topic models and sentiment

- Topic models: preprocessing, number of topics, reliability across runs and interpretation all need explicit validation [Maier18]. On patient feedback, topics were only partly coherent and discourse analysis gave a more nuanced reading [Brookes19]; see the discussion in [Taboada24] (body not read). Require fixed seed, stability check, top-document reading; never present a topic label as a discourse.
- Automated text methods need problem-specific validation and do not replace close reading [Grimmer13].
- Sentiment: on Dutch economic headlines, no dictionary reached acceptable validity; human/crowd coding was best, ML beat dictionaries [vanAtteveldt21]. Do not equate polarity with stance or evaluation; validate on a hand-coded sample from the user's own domain and language.

## 13. Research question → statistic → reporting

| Research question | Statistic | Effect size | Uncertainty | Must report |
|---|---|---|---|---|
| How frequent is X? | raw, pmw | — | text bootstrap CI | f, N, texts, range |
| Is X spread or bursty? | range, DPnorm or DA | the index | text bootstrap | definition of parts, direction of scale |
| What characterises corpus A vs B? | Log Ratio / log-odds prior; text dispersion keyness | LR, OR, δ | bootstrap CI; Wilcoxon + BH | both corpora, reference choice, thresholds, metric, α0 |
| What co-occurs with node? | logDice + ΔP (G2 as filter) | logDice, ΔP | text bootstrap; concordance check | window, min freq, span correction, lemma/form, filters |
| Which words does a construction attract? | collostructional | ΔP, log OR (p as strength) | CI on OR | full 2×2 and corpus-total definition |
| Do groups differ in choice of variant? | 2×2/r×c; mixed model | OR, V | CI, adjusted residuals | tokens per text/speaker |
| Which texts resemble which? | Δ, CA, clustering | distance, % inertia | resampling stability | features, scaling, linkage |
| How varied is vocabulary? | MTLD, MATTR | difference in index | bootstrap over texts | parameters, tokeniser, lengths |
| How hard to read? | IFSZ / Flesch | band | per-text distribution | formula version, syllabifier |
| Do coders agree? | α (+AC1, %) | α | bootstrap CI | matrix, prevalence, units |
| Many tests at once? | BH (Holm if confirmatory) | — | q-values | m |

## 14. Misuses a linguist reviewer would reject

1. Ranking keywords or collocates by G2 or p and calling the top ones "most important" [Hardie14][Gries21].
2. "Significant" keyness from a word concentrated in one text [Lijffijt16][Egbert19].
3. A significance test or CI on one text as if it sampled a discourse [Koplenig19].
4. Raw frequencies compared across unequal corpora.
5. Keyness with an unnamed or unsuitable reference corpus [Pojanapunya21].
6. MI without a minimum frequency [Evert08]; symmetric measure read as directional [Gries13].
7. Collocation lists without window, thresholds, node form [Brezina15].
8. Dispersion reported without parts definition or scale direction; uncorrected DPnorm on unequal parts [LijffijtGries12][Egbert20].
9. TTR compared across different lengths [CovingtonMcFall10].
10. English readability formula on Spanish; FH printed form without warning [Law11]; readability as proof of manipulation.
11. χ² on percentages or normalised frequencies; χ² on non-independent tokens [Bestgen18].
12. Percent agreement alone, or one global κ for many categories [Feinstein90][Artstein08].
13. Hundreds of tests with p<.05 uncorrected [BH95].
14. Topic-model outputs or sentiment scores presented as findings without validation [Grimmer13][Brookes19][vanAtteveldt21].
15. Numbers with no concordance evidence, or interpretive labels not traceable to lines [Baker08].

## References

"nd" = no DOI found; verification status given.

- [Argamon08] Argamon, S. (2007/2008). Interpreting Burrows's Delta: geometric and probabilistic foundations. LLC. https://doi.org/10.1093/llc/fqn003
- [Artstein08] Artstein, R. & Poesio, M. (2008). Inter-coder agreement for computational linguistics. Computational Linguistics. https://doi.org/10.1162/coli.07-034-r2
- [Baker08] Baker, P., Gabrielatos, C., KhosraviNik, M. et al. (2008). A useful methodological synergy? Discourse & Society. https://doi.org/10.1177/0957926508088962
- [Barrio08] Barrio-Cantalejo, I. et al. (2008). Validación de la Escala INFLESZ. An. Sist. Sanit. Navar. https://doi.org/10.4321/s1137-66272008000300004
- [Bestgen18] Bestgen, Y. (2018). Getting rid of the chi-square and log-likelihood tests… Quaderns de Filologia. https://doi.org/10.7203/qf.22.11299
- [Bestgen25] Bestgen, Y. (2024/2025). MATTR: pros and cons. Research Methods in Applied Linguistics. https://doi.org/10.1016/j.rmal.2024.100168
- [BH95] Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. JRSS B. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- [Biber88] Biber, D. (1988). Variation across speech and writing. CUP. https://doi.org/10.1017/cbo9780511621024
- [Biber93] Biber, D. (1993). Representativeness in corpus design. LLC. https://doi.org/10.1093/llc/8.4.243
- [Brezina14] Brezina, V. & Meyerhoff, M. (2014). Significant or random? IJCL. https://doi.org/10.1075/ijcl.19.1.01bre
- [Brezina15] Brezina, V., McEnery, T. & Wattam, S. (2015). Collocations in context. IJCL. https://doi.org/10.1075/ijcl.20.2.01bre
- [Brookes19] Brookes, G. & McEnery, T. (2018/2019). The utility of topic modelling for discourse studies. Discourse Studies. https://doi.org/10.1177/1461445618814032
- [Brown01] Brown, L., Cai, T. & DasGupta, A. (2001). Interval estimation for a binomial proportion. Statistical Science. https://doi.org/10.1214/ss/1009213286
- [Burch17] Burch, B., Egbert, J. & Biber, D. (2017). Measuring and interpreting lexical dispersion. JRDS. https://doi.org/10.1558/jrds.33066
- [Burrows02] Burrows, J. (2002). 'Delta'. LLC. https://doi.org/10.1093/llc/17.3.267
- [Carroll70] Carroll, J. B. (1970). An alternative to Juilland's usage coefficient… Computer Studies in the Humanities and Verbal Behavior. nd, UNVERIFIED (cited through [tlda], [Gries08])
- [Church90] Church, K. & Hanks, P. (1990). Word association norms, mutual information, and lexicography. Computational Linguistics 16(1). https://aclanthology.org/J90-1003/
- [Cohen60] Cohen, J. (1960). A coefficient of agreement for nominal scales. Educ. Psychol. Meas. https://doi.org/10.1177/001316446002000104
- [Cohen88] Cohen, J. (1988). Statistical power analysis (reissue). https://doi.org/10.4324/9780203771587
- [CovingtonMcFall10] Covington, M. & McFall, J. (2010). The moving-average type–token ratio. J. Quant. Ling. https://doi.org/10.1080/09296171003643098
- [Daudaravicius04] Daudaravičius, V. & Petrauskaitė (Marcinkevičienė), R. (2004). Gravity counts for the boundaries of collocations. IJCL. https://doi.org/10.1075/ijcl.9.2.08dau
- [Dunning93] Dunning, T. (1993). Accurate methods for the statistics of surprise and coincidence. Computational Linguistics 19(1):61–74. https://aclanthology.org/J93-1003/
- [Egbert19] Egbert, J. & Biber, D. (2019). Incorporating text dispersion into keyword analyses. Corpora. https://doi.org/10.3366/cor.2019.0162
- [Egbert20] Egbert, J., Burch, B. & Biber, D. (2020). Lexical dispersion and corpus design. IJCL. https://doi.org/10.1075/ijcl.18010.egb
- [Egbert22] Egbert, J., Biber, D. & Gray, B. (2022). Designing and evaluating language corpora. CUP. https://doi.org/10.1017/9781316584880
- [Evert08] Evert, S. (2009). Corpora and collocations. Corpus Linguistics handbook ch. 58. https://doi.org/10.1515/9783110213881.2.1212 ; extended manuscript https://stephanie-evert.de/PUB/Evert2007HSK_extended_manuscript.pdf
- [Evert17] Evert, S., Jannidis, F., Proisl, T. et al. (2017). Understanding and explaining Delta measures. DSH. https://doi.org/10.1093/llc/fqx023
- [FdezVivanco25] Fernández Vivanco & Sanfilippo (2025). La lecturabilidad de textos escritos en lengua española. ELUA 44. https://doi.org/10.14198/elua.29266
- [Feinstein90] Feinstein, A. & Cicchetti, D. (1990). High agreement but low kappa I. J. Clin. Epidemiol. https://doi.org/10.1016/0895-4356(90)90158-l
- [FH59] Fernández Huerta, J. (1959). Medidas sencillas de lecturabilidad. Consigna 214:29–32. nd, UNVERIFIED original (bibliographic data from [Law11])
- [Fleiss71] Fleiss, J. (1971). Measuring nominal scale agreement among many raters. Psych. Bulletin. https://doi.org/10.1037/h0031619
- [Flesch48] Flesch, R. (1948). A new readability yardstick. J. Appl. Psychol. https://doi.org/10.1037/h0057532
- [Gablasova17] Gablasova, D., Brezina, V. & McEnery, T. (2017). Collocations in corpus-based language learning research. Language Learning. https://doi.org/10.1111/lang.12225
- [Gabrielatos12] Gabrielatos, C. & Marchi, A. (2012). Keyness: appropriate metrics and practical issues. CADS conference. nd, listed by [Rayson-LL]
- [Gabrielatos18] Gabrielatos, C. (2018). Keyness analysis. In Corpus Approaches to Discourse. https://doi.org/10.4324/9781315179346-11
- [Glynn14] Glynn, D. (2014). Correspondence analysis. https://doi.org/10.1075/hcp.43.17gly
- [Greenacre17] Greenacre, M. (2017). Correspondence analysis in practice. https://doi.org/10.1201/9781315369983
- [Gries05] Gries, S. Th. (2005). Null-hypothesis significance testing of word frequencies. CLLT. https://doi.org/10.1515/cllt.2005.1.2.277
- [Gries08] Gries, S. Th. (2008). Dispersions and adjusted frequencies in corpora. IJCL. https://doi.org/10.1075/ijcl.13.4.02gri (PDF https://www.stgries.info/research/2008_STG_Dispersion_IJCL.pdf)
- [Gries10LG] Gries, S. Th. & Mukherjee, J. (2010). Lexical gravity across varieties of English. IJCL. https://doi.org/10.1075/ijcl.15.4.04gri
- [Gries13] Gries, S. Th. (2013). 50-something years of work on collocations. IJCL. https://doi.org/10.1075/ijcl.18.1.09gri
- [Gries15] Gries, S. Th. (2015). More (old and new) misunderstandings of collostructional analysis. Cognitive Linguistics. https://doi.org/10.1515/cog-2014-0092
- [Gries21] Gries, S. Th. (2021). A new approach to (key) keywords analysis. RiCL 9(2). https://doi.org/10.32714/ricl.09.02.02
- [Gries22] Gries, S. Th. (2022). Toward more careful corpus statistics. RMAL. https://doi.org/10.1016/j.rmal.2021.100002
- [Gries24] Gries, S. Th. (2024). Frequency, dispersion, association, and keyness. Benjamins. https://doi.org/10.1075/scl.115 (content not read)
- [Gries-corr24] (2024). Corrections to Nelson (2023): DPnorm and DKLnorm… J. Quant. Ling. https://doi.org/10.1080/09296174.2024.2324616
- [Grimmer13] Grimmer, J. & Stewart, B. (2013). Text as data. Political Analysis. https://doi.org/10.1093/pan/mps028
- [Gwet08] Gwet, K. (2008). Computing inter-rater reliability… Br. J. Math. Stat. Psychol. https://doi.org/10.1348/000711006x126600
- [Haberman73] Haberman, S. (1973). The analysis of residuals in cross-classified tables. Biometrics. https://doi.org/10.2307/2529686
- [Hardie14] Hardie, A. (2014). Log Ratio: an informal introduction. CASS blog. https://cass.lancs.ac.uk/log-ratio-an-informal-introduction/
- [Hayes07] Hayes, A. & Krippendorff, K. (2007). Answering the call for a standard reliability measure. Comm. Methods & Measures. https://doi.org/10.1080/19312450709336664
- [Holm79] Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scand. J. Statist. 6:65–70. nd, UNVERIFIED (not found in Crossref)
- [Johnston06] Johnston, J., Berry, K. & Mielke, P. (2006). Measures of effect size for chi-squared and likelihood-ratio tests. Percept. Mot. Skills. https://doi.org/10.2466/pms.103.2.412-414
- [Juilland64] Juilland, A. & Chang-Rodríguez, E. (1964). Frequency dictionary of Spanish words. https://doi.org/10.1515/9783112415467
- [Kanner25] Kanner (2025). Collocations in downsampled corpora. Corpora. https://doi.org/10.3366/cor.2025.0346
- [Kilgarriff05] Kilgarriff, A. (2005). Language is never, ever, ever, random. CLLT. https://doi.org/10.1515/cllt.2005.1.2.263
- [Kilgarriff09] Kilgarriff, A. (2009). Simple maths for keywords. Corpus Linguistics 2009, Liverpool. nd, UNVERIFIED record; formula confirmed in [SkE-stat]
- [Kincaid75] Kincaid, J. P., Fishburne, R. et al. (1975). Derivation of new readability formulas. https://doi.org/10.21236/ada006655
- [Koplenig19] Koplenig, A. (2017 online/2019). Against statistical significance testing in corpus linguistics. CLLT. https://doi.org/10.1515/cllt-2016-0036
- [koRpus] koRpus MTLD documentation. https://search.r-project.org/CRAN/refmans/koRpus/html/MTLD.html
- [Krippendorff04] Krippendorff, K. (2004). Reliability in content analysis. Human Comm. Research. https://doi.org/10.1111/j.1468-2958.2004.tb00738.x
- [Krippendorff11] Krippendorff, K. (2011). Computing Krippendorff's alpha-reliability. https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf (nd)
- [LancsBox] #LancsBox 5.1 manual. http://corpora.lancs.ac.uk/lancsbox/docs/pdf/LancsBox_5.1_manual.pdf
- [Landis77] Landis, J. R. & Koch, G. (1977). The measurement of observer agreement. Biometrics. https://doi.org/10.2307/2529310
- [Law11] Law, G. (2011). Error in the Fernández Huerta readability formula. LINGUIST List 22.2332. https://linguistlist.org/issues/22/2332/
- [LexRich] LexicalRichness source code. https://github.com/LSYS/LexicalRichness
- [Lijffijt16] Lijffijt, J., Nevalainen, T., Säily, T. et al. (2014 online/2016). Significance testing of word frequencies in corpora. DSH 31(2):374–397. https://doi.org/10.1093/llc/fqu064
- [LijffijtGries12] Lijffijt, J. & Gries, S. Th. (2012). Correction to "Dispersions and adjusted frequencies". IJCL 17(1). https://doi.org/10.1075/ijcl.17.1.08lij
- [Maier18] Maier, D., Waldherr, A., Miltner, P. et al. (2018). Applying LDA topic modeling in communication research. Comm. Methods & Measures. https://doi.org/10.1080/19312458.2018.1430754
- [McCarthy07] McCarthy, P. & Jarvis, S. (2007). vocd: a theoretical and empirical evaluation. Language Testing. https://doi.org/10.1177/0265532207080767
- [McCarthy10] McCarthy, P. & Jarvis, S. (2010). MTLD, vocd-D, and HD-D. Behavior Research Methods (abstract read). https://doi.org/10.3758/brm.42.2.381
- [Moisl15] Moisl, H. (2015). Cluster analysis for corpus linguistics. https://doi.org/10.1515/9783110363814
- [Monroe08] Monroe, B., Colaresi, M. & Quinn, K. (2008). Fightin' words. Political Analysis. https://doi.org/10.1093/pan/mpn018
- [Munoz06] Muñoz Baquedano, M. (2006). Legibilidad y variabilidad de los textos. https://www.legibilidadmu.cl/1.pdf (nd)
- [Munoz-manual] Muñoz Baquedano, M. & Muñoz Urra, J. (2006). Legibilidad Mµ, manual. https://www.legibilidadmu.cl/Manual%20Legibilidad.pdf (nd)
- [Nelson23] Nelson, R. (2023). Too noisy at the bottom… J. Quant. Ling. https://doi.org/10.1080/09296174.2023.2172711
- [Newcombe98] Newcombe, R. (1998). Two-sided confidence intervals for the single proportion. Stat. Med. https://doi.org/10.1002/(sici)1097-0258(19980430)17:8<857::aid-sim777>3.0.co;2-e
- [Nini19] Nini, A. (2019). The Multidimensional Analysis Tagger. https://doi.org/10.5040/9781350023857.0012
- [Piantadosi14] Piantadosi, S. (2014). Zipf's word frequency law in natural language. Psychon. Bull. Rev. https://doi.org/10.3758/s13423-014-0585-6
- [Pojanapunya18] Pojanapunya, P. & Watson Todd, R. (2016/2018). Log-likelihood and odds ratio. CLLT. https://doi.org/10.1515/cllt-2015-0030
- [Pojanapunya21] Pojanapunya, P. & Watson Todd, R. (2021). The influence of the benchmark corpus on keyword analysis. Register Studies. https://doi.org/10.1075/rs.19017.poj
- [Porras20] Porras-Garzón, J. & Estopà, R. (2020). Escalas de legibilidad aplicadas a informes médicos. CLAC 83. https://doi.org/10.5209/clac.70574
- [Rayson00] Rayson, P. & Garside, R. (2000). Comparing corpora using frequency profiling. https://doi.org/10.3115/1117729.1117730
- [Rayson04] Rayson, P., Berridge, D. & Francis, B. (2004). Extending the Cochran rule… JADT 2004, 926–936. nd, listed by [Rayson-LL]
- [Rayson-LL] Rayson, P. Log-likelihood and effect size calculator. https://ucrel.lancs.ac.uk/llwizard.html
- [Rosengren71] Rosengren, I. (1971). The quantitative concept of language… Études de linguistique appliquée 1:103–127. nd, UNVERIFIED (cited through [tlda])
- [Rychly08] Rychlý, P. (2008). A lexicographer-friendly association score. RASLAN 2008. https://nlp.fi.muni.cz/raslan/2008/papers/13.pdf (nd)
- [Savicky02] Savický, P. & Hlaváčová, J. (2002). Measures of word commonness. J. Quant. Ling. https://doi.org/10.1076/jqul.9.3.215.14124
- [Schmid13] Schmid, H.-J. & Küchenhoff, H. (2013). Collostructional analysis and other ways… Cognitive Linguistics. https://doi.org/10.1515/cog-2013-0018
- [SkE-ARF] Sketch Engine, Average Reduced Frequency. https://www.sketchengine.eu/documentation/average-reduced-frequency/
- [SkE-stat] Lexical Computing (2015). Statistics used in the Sketch Engine. https://www.sketchengine.eu/wp-content/uploads/ske-statistics.pdf
- [smoke] ca R package, smoke data (from Greenacre 1984). https://rdrr.io/cran/ca/man/smoke.html
- [SmithAldridge11] Smith, P. & Aldridge, W. (2011). Improving authorship attribution: optimizing Burrows' Delta. J. Quant. Ling. https://doi.org/10.1080/09296174.2011.533591
- [Sonning23] Sönning, L. (2023). Evaluation of keyness metrics: performance and reliability. CLLT. https://doi.org/10.1515/cllt-2022-0116
- [Stefanowitsch03] Stefanowitsch, A. & Gries, S. Th. (2003). Collostructions. IJCL. https://doi.org/10.1075/ijcl.8.2.03ste
- [Szigriszt93] Szigriszt Pazos, F. (1993). Sistemas predictivos de legibilidad del mensaje escrito. PhD thesis. nd, UNVERIFIED (title from memory; formula from [Porras20], whose "207" I replaced by the usual 206.835, also seen in web sources)
- [Taboada24] Taboada, M. (2024). Topic modelling is a means to an end. Discourse Studies. https://doi.org/10.1177/14614456241298915
- [tlda] Sönning, L. tlda R package source (disp.R). https://github.com/lsoenning/tlda
- [Tweedie98] Tweedie, F. & Baayen, R. H. (1998). How variable may a constant be? Comput. Humanit. https://doi.org/10.1023/a:1001749303137
- [vanAtteveldt21] van Atteveldt, W., van der Velden, M. & Boukes, M. (2021). The validity of sentiment analysis. Comm. Methods & Measures. https://doi.org/10.1080/19312458.2020.1869198
- [Wilson13] Wilson, A. (2013). Embracing Bayes factors for key item analysis in corpus linguistics. nd, UNVERIFIED (cited through [Rayson-LL])
- [Wilson27] Wilson, E. B. (1927). Probable inference… JASA. https://doi.org/10.1080/01621459.1927.10502953
- [Wolfer25] Wolfer, S. & Koplenig, A. (2025). Does corpus size influence normalised frequencies? CLLT. https://doi.org/10.1515/cllt-2024-0040
- [Wongpakaran13] Wongpakaran, N. et al. (2013). Cohen's kappa vs Gwet's AC1. BMC Med. Res. Methodol. https://doi.org/10.1186/1471-2288-13-61
- [Zenker21] Zenker, F. & Kyle, K. (2021). Minimum text lengths for lexical diversity indices. Assessing Writing. https://doi.org/10.1016/j.asw.2020.100505

## Verification log

Run 2026-12-22: every doi.org link above (80) was requested from the Crossref REST API (`/works/{doi}`); all 80 resolved, and first authors, year and title were compared by eye with the entry. Online/print year differences (Argamon, Brookes, Koplenig, Lijffijt, Pojanapunya, Evert) are Crossref's two dates. Cohen88 resolves to the 2013 e-reissue. Crossref titles the [LijffijtGries12] record as a "Review" of Gries 2008; the PDF is headed "Correction". Entries marked nd were not resolvable by DOI.
