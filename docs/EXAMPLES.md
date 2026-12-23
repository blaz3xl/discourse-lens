# Core engine: examples and scope

Reference for the command line, the Python SDK and the research records of the core engine: scopes, evidence, findings and bundles. Commands are run from the root of the repository. For the analysis of texts in the browser or with an assistant, see [METHOD.md](METHOD.md). The MCP tools named here belong to the [previous tool set](MCP_SETUP.md#previous-tool-set---toolset-full), started with `discourselens-mcp --toolset full`.

## Runnable examples

Run the fully offline corpus workflow with synthetic text, explicit scopes,
deterministic evidence, and a verified portable bundle:

```bash
uv run python examples/offline_corpus_workflow.py ./offline-corpus-demo
```

The selected output directory must be new or empty. The script prints its corpus
frequency, KWIC rows, evidence-bound findings, and bundle verification result.

Run the targeted, model-free scope-question example the same way:

```bash
uv run python examples/offline_scope_question_workflow.py ./offline-question-demo
```

It prints the candidate count, targeted coverage mode, and evidence passages for
two selected synthetic documents. Both workflows keep their project offline and
accept only a new or empty output directory.

Research bundles can be checked independently of their original project. Current
bundle exports include a canonical JSON SHA-256 digest for accidental-corruption
detection (not a digital signature):

```bash
discourselens export research-bundle research ANALYSIS_RUN ./bundle
discourselens export verify-bundle ./bundle/manifest.json
```

Canonical document text for revisions with cited textual evidence is excluded
by default, but cited evidence excerpts are still included and may be long, or
even cover an entire revision if that was the saved evidence span. To include
the full canonical text for those revisions in an archival bundle, opt in explicitly with
`--include-canonical-text` in the CLI or `include_canonical_text=True` in the
Python SDK/MCP tool. Embedded source text can contain sensitive research
material; use the option only when the bundle's destination and recipients are
appropriate, and review cited excerpts even when leaving the option off. The
complete manifest, including any embedded text, remains
bounded by the 64 MiB manifest limit. For opted-in v15 bundles the verifier
checks source locations against the included canonical text; default exports
continue to report `NOT_VERIFIED_CANONICAL_TEXT_NOT_INCLUDED` for textual
evidence.

Verification reports `source_location_verification` separately. For default
bundles with textual evidence its value is
`NOT_VERIFIED_CANONICAL_TEXT_NOT_INCLUDED`: span IDs, revision IDs, offsets,
excerpt hashes and excerpt-length checks are preserved, but canonical document
text and source PDFs are omitted. Therefore a same-length offset change cannot
be checked against the source text from a default bundle alone. When v15
canonical text is explicitly included, the verifier checks its revision hash
and cited span text and reports `VERIFIED_CANONICAL_TEXT`. The SHA-256 manifest
digest detects accidental changes only; anyone editing a manifest can recompute
it. Without textual evidence, the field is `NOT_APPLICABLE`.

The Python SDK exposes the same offline check as
`discourselens.verify_research_bundle("./bundle/manifest.json")`. Legacy bundle
version 10 remains structurally checkable but has no verifiable integrity digest.

The wheel also publishes Draft 2020-12 contracts under
`discourselens/_resources/schemas/`: `evidence-reference-v1.json` and
`evidence-reference-v2.json`, `finding-report-v1.json` and
`finding-report-v2.json`, `analysis-run-v1.json`, `analysis-report-v1.json` and
`analysis-report-v2.json`,
`research-bundle-v11.json`, `research-bundle-v12.json`,
`research-bundle-v13.json`, `research-bundle-v14.json`,
`research-bundle-v15.json`, `research-bundle-v16.json`, and
`skill-manifest-v0.1.json`. Bundle v12 adds ordered human review history; v13
adds source-span lineage for qualitative annotations; v14 adds canonical
source-span records for textual finding evidence and its link rationale. Report
schema v2 adds the persisted rationale for each
finding/evidence relationship; v1 report schemas remain published unchanged for
legacy consumers. Bundle v15 adds optional, revision-hash-bound canonical text;
text is included only when explicitly requested. Bundle v16 includes immutable
document-extraction manifests and structural hashes. These specify the
machine-readable interchange shape; Core validation remains responsible for
cross-record and methodological invariants.

Derived token artifacts are also available through the same `Project` Core API:
`project.build_surface_token_artifact(revision_id)` uses the `corpus` extra, and
`project.build_parsed_token_artifact(revision_id, backend)` accepts an explicitly
loaded local backend from `discourselens.nlp` (the `nlp` extra). Neither operation
downloads a model or changes the immutable document revision.

Scopes are explicit and immutable. Import results retain the document/revision
IDs and extraction status; close and reopen projects with `Project.open(path)`.
Deterministic analysis is available directly from `Project`; for model-assisted
workflows, `project.analyze_controlled_cda(revision_ids, preset_name=...)` requires
an explicitly saved model preset and uses the same controlled pipeline as CLI/MCP.

Every document operation uses an immutable revision. Every search and analysis
requires an explicit scope; it cannot silently retrieve text from other documents.

Lexical bundles are deterministic surface-token n-grams. Results include raw
occurrence and document-frequency counts, a calculation version, and explicit
thresholds; they are descriptive, not discourse interpretations. Dependency
patterns require one selected parsed-token artifact for every revision in the
scope, so incomplete or out-of-scope parses cannot silently influence counts.
They report syntactic head-lemma/relation/dependent-lemma candidates, not
methodological claims about agency or social meaning.
`corpus collocation-analysis` complements raw window counts with observed and
expected co-occurrence, mutual information and t-score, tied to the explicit
scope, token population, window, minimum frequency, and calculation version.
Expected frequency uses the observed number of non-focus neighbor slots and the
collocate's rate among non-focus tokens, so edge effects and the chosen window
are represented. These are descriptive association rankings, not significance tests.
Use `corpus collocation-evidence PROJECT REVISIONS QUERY COLLOCATE` to persist
one selected pair's exhaustive frequencies and association measures as
`CorpusStatisticEvidence` with a `CoverageDescriptor`; this revision-list form
creates a scope from the supplied revisions; MCP exposes the same form as
`corpus_collocation_evidence(revision_ids, query, collocate, window=5,
min_frequency=2)`. For an already-frozen
`ScopeSnapshot`, use `corpus collocation-evidence-scope PROJECT SCOPE_ID QUERY
COLLOCATE [--window N] [--min-frequency N]` or the write-enabled MCP tool
`corpus_collocation_evidence_for_scope(scope_id, query, collocate, window=5,
min_frequency=2)`. The scope form reuses the saved membership without creating
a new snapshot and persists exhaustive deterministic corpus-statistic evidence
with coverage/provenance for the exact scope. Both measures (mutual information,
or MI, and t-score) are descriptive association measures, not significance tests
or p-values. Each token must be one surface token of at most 256 characters;
self-collocations are not supported. The MCP scope tool is unavailable in
`--read-only` sessions.
`corpus lexical-bundle-evidence PROJECT REVISION_IDS BUNDLE --size N` remains
the revision-list form. For an existing immutable `ScopeSnapshot`, use
`corpus lexical-bundle-evidence-scope PROJECT SCOPE_ID BUNDLE --size N` or MCP's
write-enabled `corpus_lexical_bundle_evidence_for_scope(scope_id, bundle,
size)`. The scope form does not create a fresh snapshot; it persists the exact
bundle count as `CorpusStatisticEvidence` with exhaustive coverage over the
contiguous n-gram positions in that saved scope. It uses the existing
`surface-lexical-bundles-v1` tokenization; `BUNDLE` must contain exactly `N`
surface tokens with `N` between 2 and 10. It is a descriptive count, not a CDA
interpretation. The MCP operation is unavailable in `--read-only` sessions.
`nlp capabilities LANGUAGE` can inspect the configured local spaCy model, or
probe one already-installed backend explicitly with `--backend`, `--model`, and
for Stanza `--model-dir`. The probe parses a small local fixture; it measures
available output fields only, not general language quality or CDA validity.
Saved controlled profiles may pin an exact local backend/model per language in
`nlp_routes`. A Stanza route names an environment variable for the local
resources directory rather than storing an absolute machine path. Preflight
records the selected backend/model and observed capability statuses; an
unavailable explicit route blocks execution and never falls back to another
backend. For example:

```json
{
  "languages": ["ar"],
  "required_capabilities": ["dependency_parse"],
  "nlp_routes": {
    "ar": {
      "backend": "stanza",
      "model": "ar-padt",
      "model_dir_env": "DL_STANZA_RESOURCES"
    }
  }
}
```

Profiles may opt into the deterministic parser candidate preprocessors with
`local_preprocessors`, choosing `social_actor_candidates` and/or
`agency_candidates`. These require matching `pos` / `dependency_parse`
capabilities and an explicit route for each scoped document language. Set that
language as document metadata first; DiscourseLens does not guess or silently
apply one language's parser to another:

```bash
discourselens document set-metadata research DOCUMENT_ID language '"en"'
```

The generated parsed-token artifact IDs and parser/model provenance are frozen
into the AnalysisRun and consumed by candidate-only built-in skills. Those
skills record parser observations, not Fairclough/van Leeuwen interpretations,
and never infer author intent. `local_preprocessors` remains empty unless
explicitly requested.

Scanned PDFs are never OCRed implicitly. To request local OCR, install Tesseract
with the needed `tessdata` language packs and run, for example,
`discourselens document import research scan.pdf --ocr-language eng+spa --ocr-dpi 300`.
DiscourseLens invokes PyMuPDF's local Tesseract integration only for that explicit
request; the language and DPI are persisted with the immutable revision and its
research-bundle provenance. OCR output is warning-bearing text, not a claim of
transcription accuracy. No cloud OCR is used.

Document metadata can create a reproducible selection without turning metadata
into a live query scope:

```bash
discourselens document set-metadata research DOCUMENT_ID genre '"speech"'
discourselens document select-metadata research --filters-json '{"genre":"speech"}'
```

The result is an immutable `scope_id`; later metadata changes or imports do not
expand it.

Read corpus counts, KWIC results, collocations, n-grams, and dispersion from
that same saved scope:

```bash
discourselens corpus frequency-scope research SCOPE_ID \
  --offset 0 --limit 100 --format json
discourselens corpus kwic-scope research SCOPE_ID migration \
  --window 5 --offset 0 --limit 100 --format json
discourselens corpus collocations-scope research SCOPE_ID migration \
  --window 5 --offset 0 --limit 100 --format json
discourselens corpus ngrams-scope research SCOPE_ID --size 2 \
  --offset 0 --limit 100 --format json
discourselens corpus dispersion-scope research SCOPE_ID migration \
  --offset 0 --limit 100 --format json
discourselens corpus lexical-bundles-scope research SCOPE_ID --size 3 \
  --min-frequency 2 --min-documents 1 --offset 0 --limit 100 --format json
```

These commands read the existing scope membership without creating a snapshot,
expanding it with later imports, or writing project data. Page limits are
1..1,000 (default 100); JSON carries frequency totals, KWIC `total_count`,
collocation or distinct n-gram totals, and dispersion totals with page metadata
such as `has_more`. `kwic-scope --window` sets context tokens per side, defaults
to 5, and accepts 0..100. The collocations
query is one surface token; `collocations-scope --window` defaults to 5 and
accepts 1..100. The scope readers support `--offset`, `--limit`, and `--format`
(`json`, `jsonl`, `csv`, or `table`).
MCP exposes the same existing-scope read as
`corpus_collocations_for_scope(scope_id, query, window=5, offset=0, limit=100)`.
The existing `corpus collocations PROJECT REVISION_ID QUERY` CLI command and
`corpus_collocations(revision_id, query, window=5, offset=0, limit=100)` MCP
tool remain revision-only. `ngrams-scope --size N` selects n-gram length; the
CLI `--format` options are `json`, `jsonl`, `csv`, and `table`. The existing
`corpus ngrams PROJECT REVISION_ID --size N` form remains revision-only. The
scope page preserves the Core fields `scope_id`, `size`, `offset`, `limit`,
`rows`, `total_values`, and `has_more`. MCP exposes the same read-only,
existing-scope operation as `corpus_ngrams_for_scope(scope_id, size, offset=0,
limit=100)`, with a 64 KiB UTF-8 JSON response bound.

`dispersion-scope` reports exact full-scope occurrence and document totals, with
the `documents` listing limited to the requested page. MCP exposes this reader
as `corpus_dispersion_for_scope(scope_id, term, offset=0, limit=100)`; it uses
the same existing frozen membership and is available in read-only sessions.

`lexical-bundles-scope` applies bundle-size and frequency filters to that same
saved membership. Its bounded pages report the full `candidate_count` and keep
each bundle string intact. MCP exposes it as
`corpus_lexical_bundles_for_scope(scope_id, size=3, min_frequency=2,
min_document_frequency=1, offset=0, limit=100)`. Both readers use the existing
snapshot directly without creating or changing scope membership. The existing
`corpus lexical-bundles PROJECT REVISION_IDS` command and
`corpus_lexical_bundles(revision_ids, ...)` MCP tool take a revision selection
instead and make their own scope for that selection.

For a count that needs to become citable evidence rather than transient CLI
output, use `discourselens corpus frequency-evidence PROJECT REVISION TERM`.
That revision-only form creates a one-revision scope and persists the exact
deterministic count with exhaustive scope provenance. To use a saved scope
without creating another snapshot, run the scope-specific form:

```bash
discourselens corpus frequency-evidence-scope research SCOPE_ID migration
```

It reuses the existing `ScopeSnapshot` and persists the exhaustive count as
`CorpusStatisticEvidence` with a `CoverageDescriptor`; it does not create or
change the scope membership. `TERM` is one surface token. MCP exposes the same
write-enabled operation as `corpus_frequency_evidence_for_scope(scope_id,
term)`. It is unavailable in `--read-only` MCP sessions.

The `corpus frequency` and `corpus frequency-scope` commands, along with
`normalized-frequency`, `document-frequency`, and `parsed-frequency`, return
bounded pages (100 values by default; use `--offset` and `--limit`, capped at
1,000). `frequency-scope` reads an existing frozen `ScopeSnapshot`; it does not
create or expand the scope or write project data. JSON includes scope/artifact
provenance where applicable, exact type totals, and `has_more`; CSV/JSONL/table
write only the requested rows.

For parser-derived counts over an already-frozen scope, use the read-only
`corpus parsed-frequency-scope PROJECT SCOPE_ID --artifacts ID1,ID2 --field
{lemma,pos,dependency_relation} [--offset N] [--limit N]` command. It consumes
the saved `ScopeSnapshot` directly without creating a new one. The supplied
artifacts must exactly cover the scope: one compatible parsed-token artifact per
revision. `lemma` counts stored lemma annotations, `pos` counts POS tags, and
`dependency_relation` counts dependency labels; the result includes annotation
coverage metadata because incomplete parser output can limit counts. Pages
default to 100 values and allow up to 1,000 rows.

```bash
discourselens corpus parsed-frequency-scope research SCOPE_ID \
  --artifacts PARSED_ARTIFACT_A,PARSED_ARTIFACT_B \
  --field lemma --offset 0 --limit 100 --format json
```

This differs from `corpus parsed-frequency PROJECT --revisions REV_A,REV_B
--artifacts ID_A,ID_B --field lemma`, which creates a scope from the supplied
revision list. MCP provides the existing-scope read as
`corpus_parsed_frequency_for_scope(scope_id, artifact_ids, field, offset=0,
limit=100)`; it is read-only, reuses the saved membership, and caps the complete
JSON response at 64 KiB. The revision-list MCP tool
`corpus_parsed_frequency(revision_ids, artifact_ids, field, offset=0,
limit=100)` creates a scope and is unavailable in read-only mode.

Dependency-pattern candidates can also be read from an existing saved scope
with `corpus dependency-patterns-scope PROJECT SCOPE_ID --artifacts ID1,ID2
[--relation RELATION] [--head-lemma LEMMA] [--dependent-lemma LEMMA]
[--offset N] [--limit N]`. This read-only command uses the immutable
`ScopeSnapshot` as-is: it does not create a new snapshot or include later
imports. Artifacts must provide exactly one compatible parsed-token artifact
per scoped revision and share parser/model/schema identity. `coverage.patterns`
reports whether the parser annotations are fully operational or limited.

Rows contain a syntactic `(head_lemma, relation, dependent_lemma)` candidate,
its occurrence `frequency`, and `document_frequency` across distinct scoped
revisions. The relation filter matches exactly; lemma filters are
case-insensitive. Each supplied filter is nonblank and at most 256 characters.
These parser-derived patterns are candidates for research,
not a discourse interpretation or evidence of agency, intention, or ideology.
Filtered or limited results cannot establish corpus-wide absence. Pages default
to 100 rows and allow up to 1,000. MCP exposes the same saved-scope operation as
`corpus_dependency_patterns_for_scope(scope_id, artifact_ids, relation=None,
head_lemma=None, dependent_lemma=None, offset=0, limit=100)`; it is available in
read-only sessions and rejects a serialized page larger than 64 KiB. Lower the
page limit if a response exceeds that cap.

The revision-list forms remain separate: CLI `corpus dependency-patterns
PROJECT --revisions REV_A,REV_B --artifacts ID_A,ID_B` and MCP
`corpus_dependency_patterns(revision_ids, artifact_ids, ...)` create a scope
from the supplied revisions.

For artifact-derived surface-token rankings in MCP, the read-only tools
`corpus_normalized_frequency_for_scope(scope_id, artifact_ids, offset=0,
limit=100)` and `corpus_document_frequency_for_scope(scope_id, artifact_ids,
offset=0, limit=100)` read an existing
`ScopeSnapshot` directly. They require a complete, compatible set of
surface-token artifacts, one per scoped revision, and return bounded pages
with scope and artifact provenance, `total_values`, and `has_more`; each
response is limited to 64 KiB of JSON. Normalized frequency counts token
occurrences, while document frequency counts distinct scoped revisions
containing each token. The existing revision-list tools
`corpus_normalized_frequency(revision_ids, artifact_ids, offset=0, limit=100)`
and `corpus_document_frequency(revision_ids, artifact_ids, offset=0, limit=100)`
instead take an explicit revision selection and create a scope for that
selection.
KWIC output is paginated (100 rows by default; use `--offset` and `--limit` to
continue, with a maximum of 1,000 rows per page). The `corpus kwic-scope`
command reads an existing frozen scope in the same way and does not create or
expand a snapshot. JSON returns `total_count` and `has_more`; the SDK exposes
`corpus_kwic_page`, and MCP uses the same bounded response contract. KWIC rows
include canonical half-open character offsets. To persist a selected hit
returned by `kwic-scope`, pass its revision ID and offsets, the same query, and
the existing scope ID to `corpus kwic-evidence-scope`:

```bash
discourselens corpus kwic-evidence-scope research SCOPE_ID REVISION_ID \
  migration START_OFFSET END_OFFSET
```

The command rejects revisions outside the frozen scope and offsets that do not
identify a matching hit. On success, it stores textual evidence with scope and
coverage provenance and a deterministic citation. It does not create or expand
the scope and requires a write-enabled project. MCP provides the write-enabled
`corpus_kwic_evidence_for_scope(scope_id, revision_id, query, start_offset,
end_offset)` tool for the same flow; it is unavailable with `--read-only`.
The existing `corpus kwic-evidence PROJECT REVISION QUERY START END` command
and MCP `corpus_kwic_evidence(revision_id, query, start_offset, end_offset)`
tool remain the single-revision forms. Token, document-frequency,
and parser-derived frequency MCP results also use bounded pages with `offset`,
`limit`, `total_values`, and `has_more`, while retaining explicit scope and
artifact provenance. Literal exact search is paginated consistently across the
CLI, SDK and MCP and includes the exact count of matching paragraphs. The
single-revision form, `search exact PROJECT REVISION_ID PHRASE` (MCP
`search_exact`), remains confined to that revision. For a saved multi-revision
selection, use `search exact-scope PROJECT SCOPE_ID PHRASE` or the MCP tool
`search_exact_for_scope(scope_id, phrase, offset=0, limit=100)`; these read the
existing frozen scope without creating or expanding it or writing project data.
Both forms return a paged result with the full `total_count` and a `has_more`
continuation flag. The CLI uses `--offset` and `--limit`; MCP uses `offset` and
`limit`. Both accept page sizes of 1..1,000 rows, defaulting to 100.

Parser-lemma KWIC takes an explicit revision list and one compatible parsed-token
artifact ID per revision. To persist a row, copy its `revision_id`,
`start_offset`, and `end_offset` from the `corpus lemma-kwic` JSON page into
`corpus lemma-kwic-evidence`; that command verifies the canonical occurrence and
returns its exact text, citation, and persisted evidence ID:

```bash
discourselens corpus lemma-kwic research migrant \
  --revisions REV_A,REV_B \
  --artifacts PARSED_ARTIFACT_A,PARSED_ARTIFACT_B --format json
discourselens corpus lemma-kwic-evidence research migrant \
  --revisions REV_A,REV_B \
  --artifacts PARSED_ARTIFACT_A,PARSED_ARTIFACT_B \
  --revision-id REV_A --start-offset 24 --end-offset 31
```

The revision-list `lemma-kwic-evidence` form creates a scope from `--revisions`.
If a frozen scope already exists, use
`corpus lemma-kwic-evidence-scope PROJECT SCOPE_ID LEMMA --artifacts ID1,ID2
--revision-id REV --start-offset N --end-offset N` instead. This form consumes
that immutable `ScopeSnapshot` directly and does not create a new snapshot. The
artifact IDs must cover the selected scope with compatible parsed-token
artifacts, and `--revision-id` must be a member of that scope. Copy the offsets
from the exact lemma-KWIC result row; the command verifies the lemma occurrence
against both the artifacts and canonical revision text before saving evidence.

```bash
discourselens corpus lemma-kwic-evidence-scope research SCOPE_ID migrant \
  --artifacts PARSED_ARTIFACT_A,PARSED_ARTIFACT_B \
  --revision-id REV_A --start-offset 24 --end-offset 31
```

Direct CLI surface-frequency and keyness comparisons are paginated too:

```bash
discourselens corpus compare-frequency PROJECT LEFT_REVISION RIGHT_REVISION \
  --limit 100 --offset 0
discourselens corpus keyness PROJECT LEFT_REVISION RIGHT_REVISION \
  --limit 100 --offset 100
discourselens corpus keyness-scopes PROJECT LEFT_SCOPE_ID RIGHT_SCOPE_ID \
  --limit 100 --offset 0 --format json
```

`keyness-scopes` compares the two existing frozen `ScopeSnapshot`s directly; it
is read-only and does not create or expand either scope. Its page size defaults
to 100 and accepts 1..1,000 rows. Use `--offset` (zero-based, default 0),
`--limit`, and `--format` (`json`, `jsonl`, `csv`, or `table`). The JSON response
carries `left_scope_id`, `right_scope_id`, `total_rows`, and `has_more`; other
formats contain only requested rows and report status with both scope IDs.
The existing `corpus keyness PROJECT LEFT_REVISION RIGHT_REVISION` remains
revision-only. MCP's `corpus_keyness(left_scope_id, right_scope_id, offset=0,
limit=100)` already accepts two saved scope IDs. Python callers can use
`Project.corpus_compare_frequency_page` or `Project.corpus_keyness_page`. The
legacy `compare_frequency` and `keyness_log_likelihood` helpers still
materialize full lists for callers that explicitly need all rows.
CLI CSV output prefixes formula-like text cells and headers with an apostrophe
to prevent spreadsheet execution; use JSON/JSONL when values must remain
byte-for-byte unmodified.

Persisted comparison Markdown is also paged to avoid loading every ranked row
when rendering a short report:

```bash
discourselens report comparison research COMPARISON_ID --limit 25 --offset 25
discourselens corpus compare-documents research REVISION_A REVISION_B \
  --metric keyness --limit 100 --offset 100
```

Persisted corpus comparisons are now ranked and stored as normalized SQLite
rows while the canonical result hash is computed incrementally. The comparison
API returns a bounded page (`limit`/`offset`) and a total count; use
`get_comparison` in MCP or the report command for subsequent pages. Earlier
projects with JSON-backed comparison records remain readable. The direct
`compare_frequency` and `keyness_log_likelihood` Python helpers still return a
full list for callers explicitly choosing those convenience APIs.

To turn one selected comparison row into a validated, deterministic
`COMPARATIVE` Finding, use the same Core workflow from Python, CLI, or writable
local MCP. The workflow creates a completed `AnalysisRun` over exactly the
union of both frozen scopes, preserves both populations separately, and asks
the researcher to state why those populations are comparable; it does not
make a model call or independently certify that rationale:

```bash
discourselens corpus comparison-finding research COMPARISON_ID migration \
  --comparability-basis "Both texts are policy speeches from the same period."
```

The MCP tool is `create_comparative_finding`. Read-only MCP mode omits it.
The generated Finding reports descriptive counts/rates or the selected
keyness statistic with a hash-verified row and deterministic citation.
`corpus compare-named` supports `--format json|jsonl|csv|table`; JSON preserves
the complete page envelope, while row-oriented formats repeat the comparison ID,
frozen scope IDs, calculation version and pagination metadata on each row.
For named corpora, freeze their current memberships into a comparison before
creating the Finding:

```bash
discourselens corpus create research left-sample
discourselens corpus add research LEFT_CORPUS_ID LEFT_REVISION_ID
discourselens corpus create research right-sample
discourselens corpus add research RIGHT_CORPUS_ID RIGHT_REVISION_ID
discourselens corpus compare-named research LEFT_CORPUS_ID RIGHT_CORPUS_ID --metric keyness
discourselens corpus comparison-finding research COMPARISON_ID migration \
  --comparability-basis "Both samples cover the same genre and period."
```

Export an evidence-validated analysis as a portable local report:

```bash
discourselens report export research ANALYSIS_RUN report.pdf --format pdf
discourselens report export research ANALYSIS_RUN report.docx --format docx
discourselens report export research ANALYSIS_RUN report.html --format html
```

## Current scope

The current release includes deterministic textual descriptors, an optional
controlled evidence-bound CDA review profile, corpus operations, evidence
validation, reproducible reports and local vector-index primitives. The review
profile records framework/version and cannot mint citations; it is not a claim
that the system has methodologically validated every CDS framework. Its seed
pass scans a limited, versioned English/Spanish sentence-cue inventory and
attaches a capped set of exact candidate passages. These cues are selection
heuristics, not discourse classifications; an empty result is not evidence of
absence. Framework reviews also run a separate, deterministic, capped lexical
retrieval against the original immutable scope, so the seed inventory does not
restrict later evidence selection. This retrieval is targeted, not exhaustive;
it cannot support corpus-wide absence, universal, or prevalence claims. When no
seed candidates are selected, framework stages are explicitly skipped rather
than reported as analyzed. After successful reviews, a synthesis stage consumes
only validated findings and their existing evidence IDs; it cannot add new
citations or unsupported corpus-wide claims. OCR is opt-in and requires a local
Tesseract installation; without the explicit OCR option, scanned PDFs are surfaced
as requiring OCR instead of silently yielding an empty text.
Counterevidence literal matches are persisted as scoped retrieval candidates,
not pre-labeled as refutations; only a later review can attach the
`COUNTEREVIDENCE` role to a Finding. The exhaustive scan writes candidates in
batches of at most 512 and returns 100 at a time by default; use the CLI/MCP
`offset` and `limit` fields plus the returned `retrieval_run_id` to continue the
same persisted result set without rescanning; Python uses
`project.counterevidence_review(finding_id, phrase, retrieval_run_id=...)`. The exact
candidate count describes literal occurrences found under that scan, not the
number of passages that substantively refute the Finding. To prevent an overly
broad literal query from creating unbounded local records, a run rejects more
than 10,000 matches before persisting a partial result; refine the query and retry.
