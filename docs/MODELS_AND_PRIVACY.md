# Models and privacy

Details on providers, credentials, evidence sent to models, embeddings and reranking.


CLI and MCP diagnostics are quiet by default. `--verbose` emits allowlisted JSONL
lifecycle events to **stderr**; `--debug` adds non-content import preflight events.
Neither mode logs document names/text, prompts, completions, credential aliases,
secret references or secret values, so stdout remains usable for JSON/CSV and MCP
stdio remains protocol-only:

```bash
discourselens --verbose document import research speech.pdf
discourselens-mcp --toolset full --project /absolute/path/research --verbose
```

When a model-assisted review or synthesis runs, it receives Core-issued evidence
IDs with typed provenance. `EXTERNAL_SOURCE` evidence sends its supplied source
label, title, retrieval date and excerpt, but not its stored URL; DiscourseLens
does not independently verify that source. `USER_CONTEXT` sends its researcher
label and content and is kept distinct from corpus text. These context records
are included only when explicitly linked to the finding being reviewed or
synthesized. A standalone context artifact can be supplied to a new finding
review by ID; it is attached to the new review finding only if the model cites
it, and the original finding remains unchanged.

The web conversation also supports situated document analysis. `read_document`
returns bounded canonical text, page references, explicit coverage and a
continuation offset; it does not create geometric annotations. For an initial
interpretation of an identifiable public document, the conversation policy asks
for research into its authorship, public background, communicative situation and
relevant actors before interpreting it. A completion check can request missing
contextual research before the first final answer.
`research_web_context` uses native web search with the selected OpenAI preset
and then fetches up to two returned sources. Search queries should contain public
names, titles and dates. Direct `fetch_web_source` works independently of the
model provider; automatic discovery currently requires OpenAI. Offline mode
blocks both network operations.

Fetched contextual evidence stores the URL, title, retrieval time, content hash
and inspected excerpt separately from the primary document. Conversation tools
send those URLs and excerpts to the selected model so it can cite and discuss
them; a discovery summary is not verified evidence. Explicit text-only requests
and private or unidentified documents require a different research scope. The
assistant distinguishes textual observations, dated external information and
theoretical interpretation. See the [contextual analysis plan](architecture/CONTEXTUAL_ANALYSIS_PLAN.md).

Create context from a UTF-8 file (or use `-` to read an excerpt from stdin), then
pass its returned ID explicitly to a review. Context is limited to 20,000
characters per artifact and ten supplemental artifacts per review. URLs are
provenance metadata only: they are never fetched or sent to the model.

```bash
discourselens evidence add-external-source PROJECT "Council archive" 2026-09-28 excerpt.txt \
  --title "Council record"
discourselens evidence add-user-context PROJECT "field memo" notes.txt
discourselens analyze evidence-review PROJECT FINDING REVIEW_PRESET \
  --context-evidence-id EXTERNAL_EVIDENCE_ID \
  --context-evidence-id USER_CONTEXT_EVIDENCE_ID
```

Inspect reviewed provider transports locally before configuring a credential:

```bash
discourselens providers list
```

Direct OpenAI, Anthropic and Gemini adapters are included. DeepSeek, Z.AI, xAI,
Mistral, OpenRouter, Together, Groq, Fireworks, Ollama, LM Studio and vLLM use
the explicit generic OpenAI-compatible transport. OpenAI defaults to its official
endpoint, while compatible providers require an explicit endpoint. The catalog
never assumes a model's reasoning or embedding capability; those remain
endpoint/model-specific.

## Chat and embedding models in the browser workspace

In **Perfil y configuración → Modelos de chat y embeddings**, choose the model's
role before loading a provider catalog. The chat selector lists generation
models; the embedding selector lists models declared for vectors. A saved
credential can serve both roles. For OpenAI, keep `gpt-6-luna` for chat and use
`text-embedding-3-small` for embeddings. GPT-6 writes the answer; the separate
embedding model turns passages and search questions into vectors through the
Embeddings API.

The vector index is stored in the local project and is tied to its embedding
provider and model. Building an index sends the selected passages to that
provider, and semantic search sends the query there too. Rebuild an index if
you change embedding provider or model. See OpenAI's [embeddings guide](https://developers.openai.com/api/docs/guides/embeddings).

Provider HTTP throttling is surfaced as `RateLimitError`; a numeric
`Retry-After` value is available as `retry_after_seconds`. Recognized quota or
billing exhaustion is surfaced as `QuotaError`. DiscourseLens does not retry
automatically: callers decide whether and when to retry, avoiding hidden repeat
requests or usage charges. Provider response bodies are not copied into these
errors or the execution ledger.

The [Cohere Embed v2 API](https://docs.cohere.com/reference/embed) is available as the embedding-only provider
`cohere-embeddings`. DiscourseLens sends `search_document` for indexed passages
and `search_query` for query text, batches at Cohere's documented request limit,
and disables silent input truncation. It does not imply Cohere generation
support.

The [Voyage text embedding API](https://docs.voyageai.com/reference/embeddings-api-1) is available as `voyage-embeddings` (also
embedding-only). It sends distinct `document` / `query` input types and rejects
silent truncation; over-limit inputs return the provider's error for the user
to address rather than silently changing the indexed text.

The [Jina Embeddings API](https://jina.ai/embeddings/) is available separately
from the Jina reranker as the embedding-only provider `jina-embeddings`. For
documented v3–v5 model families, index and query requests use the distinct
`retrieval.passage` / `retrieval.query` task adapters. Older model families use
symmetric embeddings; the selected mode is frozen in index provenance. Inputs
are sent in bounded batches without enabling provider-side truncation.

The [Gemini Embeddings API](https://ai.google.dev/gemini-api/docs/embeddings)
is available as the separate embedding-only provider `gemini-embeddings`.
`gemini-embedding-001` uses `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`; for
`gemini-embedding-2`, DiscourseLens applies Google's documented
`title: none | text: ...` and `task: search result | query: ...` text formats
and batches inputs as independent requests. The chosen document-side format is
recorded in vector provenance. Only these explicitly reviewed model IDs are
accepted by this adapter; other Gemini embedding models fail closed until their
retrieval behavior is reviewed.

Vector artifacts record the embedding provider, model, dimension, paragraph
segmentation version, and document input mode. Semantic search rejects legacy
indexes without provenance or indexes built with a different provider/model;
rebuild the index after changing either.

Derived NLP artifacts record the parser implementation version and model version
when the local backend exposes them. Unknown versions remain explicitly unset;
they are never guessed from a model name. The derivation fingerprint includes
the recorded parser/model versions, so selecting a new version produces a
distinct artifact identity while preserving the immutable source revision.
Surface-token Parquet artifacts are built incrementally in bounded row groups
from the project-local canonical text file; the builder verifies the canonical
revision hash and rejects source paths that escape project storage.
Parsed-token artifacts follow the same bounded-write policy: the selected local
NLP backend parses one persisted paragraph at a time, token annotations are flushed
to Zstandard Parquet row groups, and canonical offsets and dependency heads are
rebased to the revision-wide token/text coordinates. The canonical source hash and
paragraph slices are verified before an artifact is registered.

The [Jina Reranker API](https://jina.ai/en-US/reranker/) and [Cohere Rerank v2 API](https://docs.cohere.com/v2/reference/rerank)
are exposed as reranking-only providers, separate from their embedding or
generation transports. Both accept only the query and candidate texts the caller
supplies, return candidate indices with relevance scores (not probabilities),
and never retrieve or expand corpus scope themselves. Cohere requests are capped
at 1,000 candidates and explicitly set `max_tokens_per_doc=4096`; Cohere may
truncate longer candidates at that limit, so callers should pass bounded passages
when that behavior is not appropriate.
The Core's opt-in `rerank_framework_context` operation validates the original
`ScopeSnapshot` and every candidate against canonical paragraph records before
sending candidate text. It preserves lexical scores, records reranker scores
separately, and keeps coverage `TARGETED`; it does not turn a bounded result
into evidence of absence or corpus-wide prevalence.
Evidence-bound model review can opt in with an explicit reranking gateway,
provider ID, and model. Provider/model/query, candidate mapping, and separate
reranker ranks/scores are persisted and included in reports and research bundles.
From the CLI, opt in with a named credential alias (the key itself is never a
CLI argument):

```bash
discourselens analyze evidence-review PROJECT FINDING REVIEW_PRESET \
  --reranking-provider jina-reranker \
  --reranking-credential university \
  --reranking-model jina-reranker-v3.5 \
  --context-evidence-id CONTEXT_EVIDENCE_ID
```

Store only a secret reference, never a key value. Environment-variable references
remain supported through `--secret-env` (an alias for `--secret-reference`). A
local OpenAI-compatible server that genuinely requires no key can use `--no-auth`,
but only with an explicit loopback URL (`localhost`, `127.0.0.1`, or `::1`); remote
and private-LAN endpoints must use a secret reference:

```bash
discourselens providers add-credential research openai-compatible local \
  --no-auth --endpoint http://localhost:11434/v1
discourselens models save-preset research local openai-compatible local my-model
```

Alternatively, with `discourselens[secrets]` installed, point to an entry already
managed in the operating-system keyring. The reference format is
`keyring:SERVICE:ACCOUNT`; DiscourseLens stores the reference, not the key:

```bash
discourselens providers add-credential research anthropic university \
  --secret-reference keyring:discourselens:anthropic/university
```

Credential listing displays references and aliases only; it does not resolve
them. The keyring entry must be provisioned separately using the user's OS
keyring tooling.

Remote execution is explicit. Use `models generate --prompt-file prompt.txt` so
research text is not placed in shell history. Execution audit records store hashes,
not prompts, completions, or secret values.

Evidence-bound review and synthesis use a provider-native JSON Schema response
format only when the exact provider/model capability profile explicitly enables
`structured_output`. For example, declare the capability only after checking the
selected model and endpoint:

```bash
discourselens models set-capabilities research anthropic claude-model \
  --capabilities-json '{"structured_output":true}' --assurance TESTED
```

Without that declaration, the request remains prompt-guided and locally validated;
there is no silent claim that the provider constrained its response. With either
mode, DiscourseLens still validates the JSON payload, evidence IDs, scope and
citations locally. Constrained output guarantees shape only, not methodological
validity or evidential truth.

Before a request, `models preview-request` shows the effective destination,
including native defaults such as OpenAI's endpoint. Add `--include-prompt` only
when you intentionally want the exact local payload printed; the preview never
persists it.

For paragraph embeddings, inspect a bounded window before building an index:

```bash
discourselens vectors preview-paragraphs research embed PRESET_REVISION_ID \
  --offset 0 --limit 20
```

This preview is local: it does not resolve the credential value or contact the
provider. By default it reports paragraph offsets, text hashes, provider-specific
input preparation, endpoint and request shape without printing corpus text. Add
`--include-text` only when you deliberately want the exact prepared text and
request body displayed. The command previews only the selected window; advance
`--offset` to inspect later paragraphs. Offline-mode restrictions are reported
before any embedding execution. Python callers can use the same read-only method:
`project.preview_paragraph_embedding_request("embed", revision_id, offset=0, limit=20)`.
