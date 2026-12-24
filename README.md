# DiscourseLens

Español: [README.es.md](README.es.md)

DiscourseLens is an application for linguists, above all for critical discourse analysis. It has four parts that work on the same documents:

- **A corpus linguistics laboratory.** Concordances, frequencies with dispersion, keywords, collocations, word sketches, grammar and social actors, comparison of groups of texts, and statistical tests. The program computes every figure, with no language model.
- **A screen.** Thirteen questions, each answer backed by a quotation, and ten computed markers, to decide which texts to analyse first. The result is shown as a thermometer with its margin of error, and says which forms of domination appear and against whom. Read [what has been tested and what is missing](docs/METHOD.md#the-screen-and-the-markers).
- **A studio for critical discourse analysis.** A document is read segment by segment: context, coding, actors, findings, ideology, silences, critical examination and report, in a sociocognitive framework after van Dijk. Each quotation is checked against the text. You accept, edit or reject each coded proposition.
- **A connection for assistants (MCP).** Claude, ChatGPT or another assistant can do the analysis with the program's tools. No API key is needed.

A study can also be run by a model you configure with your own API key. Automatic coding is a proposal to be reviewed, not a validated result. Read [how it analyses and where its limits are](docs/METHOD.md).

The interface and reports are in Spanish and English. Parsers in the standard web image cover Spanish, English, Catalan, Portuguese, French and German; the lists of discourse forms for the last four, and for Italian, have not been reviewed by native speakers.

## Guides

| Guide | Content |
|---|---|
| [Method](docs/METHOD.md) ([español](docs/METODO.es.md)) | Theory, stages, checks, statistics, review, limits, how to report it |
| [Literature review](docs/research/REVISION.es.md) (Spanish) | The research behind the design |
| [Connecting an assistant](docs/MCP_SETUP.md) ([español](docs/MCP.es.md)) | claude.ai, Claude Desktop, Claude Code, ChatGPT and others |
| [Web deployment](docs/WEB_DEPLOYMENT.md) | Running, updating and publishing the web application |
| [Models and privacy](docs/MODELS_AND_PRIVACY.md) | Providers, keys and what leaves your machine |
| [Examples](docs/EXAMPLES.md), [CLI](docs/CLI_REFERENCE.md), [Python SDK](docs/PYTHON_SDK.md) | The core engine |
| [Licensing](docs/LICENSING.md) | Licences of the program and of the language models |

## Install

You need Docker with Compose. From a copy of this repository:

```bash
./scripts/start-local.sh
```

The script builds the image, creates a private project folder and opens the application at `http://127.0.0.1:8000`. The image includes the parsers listed above and optical character recognition for scanned pages. The first build takes a while. Add `--local-embeddings` to run local embeddings with Ollama.

To update after getting new code:

```bash
docker compose -f compose.web.yaml up -d --build web
```

The application stays on your computer unless you publish it. See [remote access and accounts](docs/WEB_DEPLOYMENT.md#remote-access).

To install without Docker (for example to use the local MCP command), with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra web --extra mcp --extra linguistics --group models
```

The Italian parser is separate because its licence is non-commercial: add `--group models-noncommercial` only if that licence fits your use.

## Quick start

1. Open `http://127.0.0.1:8000` and create an account with your email and a password.
2. Upload a document: PDF, DOCX, TXT, Markdown or HTML. Read it in the application to check the extracted text.
3. Open the studio at `http://127.0.0.1:8000/estudio`.
4. Explore the language in the laboratory, or start a critical analysis: state your research question and what you know about the text. A hypothesis, if you give one, is held back until the end.
5. Review the coded propositions and export the report.

The first page of the application also has a conversation about your documents, which needs a model configured in the settings.

To work from an assistant instead, without the browser:

```bash
claude mcp add discourselens -- uv run --project /path/to/discourselens discourselens-mcp --language en
```

## MCP

With the web application running with accounts, its MCP address is the application address followed by `/mcp`. Clients sign in with your account or use a personal token. claude.ai and ChatGPT need the application published over HTTPS. The local command `discourselens-mcp` needs no network; it keeps its own workspace (`--project`), can be made read only (`--read-only`) and speaks Spanish or English (`--language`).

The earlier, low-level tool set is started with `--toolset full`. All of this is in [Connecting an assistant](docs/MCP_SETUP.md).

## Command line

The `discourselens` command works directly with project folders and the core engine. The published package may be older than this repository:

```bash
uv tool install "discourselens[corpus,vectors,mcp]"
discourselens --version
```

```bash
discourselens project init research
discourselens document import research speech.pdf
discourselens document import-many research corpus/*.pdf
discourselens document show research REVISION_ID
discourselens corpus frequency research REVISION_ID
discourselens corpus ngrams research REVISION_ID --size 2 --format csv
discourselens corpus collocation-analysis research REVISION_ID1,REVISION_ID2 migration
discourselens corpus lexical-bundles research REVISION_ID1,REVISION_ID2 --size 3 --offset 0 --limit 100
discourselens corpus lexical-bundle-evidence research REVISION_ID1,REVISION_ID2 "the public must" --size 3
discourselens corpus lexical-bundle-evidence-scope research SCOPE_ID "the public must" --size 3
discourselens corpus dispersion research REVISION_ID1,REVISION_ID2 migration
discourselens corpus dispersion-evidence research REVISION_ID1,REVISION_ID2 migration
discourselens search exact research REVISION_ID "public interest" --format json --limit 100 --offset 0
discourselens analyze textual-descriptors research REVISION_ID
discourselens analyze evidence-extraction research REVISION_ID --languages en,es
discourselens skills list
discourselens skills info builtin.evidence-extraction
discourselens skills docs builtin.evidence-extraction
```

Local NLP is optional and requires the `nlp` extra. Install a distribution
including both `corpus` and `nlp` before using the parser examples below. If you
already installed the base tool above, replace it with the complete optional
set using:

```bash
uv tool install --force "discourselens[corpus,vectors,mcp,nlp]"
```

The `nlp` extra installs spaCy and Stanza libraries; it does not install
language models or Stanza resource files. Install the selected model/resource
separately and pass its local model ID or resource directory explicitly:

```bash
discourselens corpus build-nlp research REVISION_ID es --backend spacy --model es_core_news_sm
discourselens corpus dependency-patterns research --revisions REVISION_ID --artifacts ARTIFACT_ID --relation nsubj
discourselens corpus dependency-patterns-scope research SCOPE_ID --artifacts ARTIFACT_A,ARTIFACT_B --relation nsubj
discourselens nlp capabilities ar --backend stanza --model ar-padt --model-dir /path/to/stanza_resources
```

`document import-many` imports each explicit input as an independent document
and reports per-file outcomes; it does not concatenate a corpus into one
revision. Successful files remain imported if another file fails.

`skills list`, `providers list`, `profiles list PROJECT`, and
`models list-presets`, `models list-capabilities`, and `models list-routing`
use concise tables for interactive discovery; project-backed commands take the
project path as their first argument. Pass `--format json`, `jsonl`, or `csv`
when scripting them. These listings expose configuration metadata only; model
discovery never resolves or prints secret values.

See the [CLI reference](docs/CLI_REFERENCE.md) for command groups, reproducible
workflow examples, output guidance, and provider-safety notes. The [Python SDK
guide](docs/PYTHON_SDK.md) covers project lifecycle, scopes, deterministic
analysis, local NLP artifacts, and explicit model-assisted workflows. For local
or Docker-backed stdio integration, see the [MCP setup guide](docs/MCP_SETUP.md).
## Python SDK

The Python API uses the same Core services as the CLI and MCP. `Project` is a
context manager, and file import dispatches through the shared Document Engine:

```python
from pathlib import Path

from discourselens import Project

with Project.init(Path("research-project")) as project:
    imported = project.import_document(Path("speech.pdf"))
    assert imported.revision_id is not None

    scope_id = project.snapshot([imported.revision_id])
    counts = project.corpus_frequency(scope_id)
    print(counts.most_common(20))
    concordance = project.corpus_kwic(scope_id, "migration", window=5)

    candidates = project.extract_evidence([imported.revision_id], languages=("en",))
    print(candidates["finding_ids"])

    result = project.analyze_textual_descriptors([imported.revision_id])
    finding_id = result["finding_ids"][0]
    validation = project.validate_finding(finding_id)
    assert validation.valid  # structural provenance/scope, not semantic entailment
    assert validation.semantic_entailment_assessed is False
    project.export_analysis_report(result["analysis_run_id"], "report.md")
    project.export_research_bundle(result["analysis_run_id"], "research-bundle")
```

For a model-assisted, evidence-bound answer to a research question, select the
revisions and a registered framework explicitly, then name a saved model
preset. Retrieval is targeted: no matching examples means no answer, and does
not establish absence from the corpus.

```python
with Project.open(Path("research-project")) as project:
    answer = project.ask_question(
        [imported.revision_id],
        "How is responsibility represented?",
        "fairclough-text",
        preset_name="analysis",
        limit=8,
    )
    if answer["status"] == "answered":
        print(answer["answer_interpretation"])
        for item in answer["evidence"]:
            print(item["citation"], item["excerpt"])
```

The default candidate retrieval is local lexical search; only retrieved
passages in the selected scope are sent to the configured answer model. Hybrid
retrieval is an explicit opt-in and also sends the question to the selected
embedding provider. Review both provider destinations before running it.
See the [Python SDK guide](docs/PYTHON_SDK.md#evidence-bound-research-question)
for its result and no-candidate semantics.

Runnable offline examples are in [docs/EXAMPLES.md](docs/EXAMPLES.md).

## Models and privacy

- The laboratory, the reading of documents and the statistics run on your machine and use no language model.
- When an assistant connects through MCP, what it reads goes to its provider.
- When you run a study or a conversation with a configured model, the text goes to that provider. Before a study starts, the program asks you to confirm it.
- Searches in an encyclopedia or a scholarly index send only the words you type.
- A project can be set to offline mode, which blocks remote model calls.
- API keys are never written in project files in clear text; see the details.

Do not send to any provider material that you are not allowed to share. Providers, credentials, embeddings, reranking and diagnostics are described in [Models and privacy](docs/MODELS_AND_PRIVACY.md). Spending estimates are in the [balance guide](docs/SPENDING.es.md), and the conversation in the [conversation guide](docs/CONVERSATION_GUIDE.es.md) (both in Spanish).

## Docker (optional)

Docker is first-class but never required. The image exposes **no ports**; these
services use MCP over stdin/stdout only, and start the current tool set (the
`compose.web.yaml` file above is the one for the web application). Mount an explicit project directory and use the temporary
writable filesystem configured by Compose:

CI and the Docker image install the exact dependency set in `uv.lock`; refresh
that lock deliberately when updating dependencies. Native package installs remain
compatible with the declared version ranges.

```bash
DISCOURSELENS_PROJECT_DIR="$PWD/research" docker compose run --rm mcp
```

Compose tags the built image as `discourselens:<project-name>`, using the
Compose project name (normally the checkout directory name) by default. When
multiple checkouts share a Docker engine, give each a distinct name with
`COMPOSE_PROJECT_NAME` (or `docker compose --project-name dl-checkout-a`); for
example, prefix the command above with `COMPOSE_PROJECT_NAME=dl-checkout-a`.

For a container-level read-only MCP session (read-only project bind mount and no
container network), use the opt-in profile:

```bash
DISCOURSELENS_PROJECT_DIR="$PWD/research" docker compose --profile read-only run --rm mcp-readonly
```

The default image omits the OCR binary. To build an English/Spanish local-OCR
image, run `docker build --build-arg DISCOURSELENS_INSTALL_OCR=1 -t discourselens:ocr .`,
then set `DISCOURSELENS_IMAGE=discourselens:ocr` when using Compose. OCR still
requires explicit `--ocr-language`; the container never sends documents to a
remote OCR service. Other languages require their corresponding Tesseract language
package in a custom image.

For multiple checkouts sharing one Docker engine, use a distinct tag for each
custom OCR or NLP image too.

Local NLP backends are also opt-in to keep the default image lean. Build an image
with the spaCy and Stanza libraries using
`docker build --build-arg DISCOURSELENS_INSTALL_NLP=1 -t discourselens:nlp .`,
or set `DISCOURSELENS_INSTALL_NLP=1` when building with Compose. This installs
backend libraries only; language model weights/resources are not downloaded or
embedded in the image and must be installed or mounted explicitly for the selected
language/backend. The full `nlp` extra includes Stanza/PyTorch and its current
Linux package resolution also installs CUDA runtime wheels; expect a much slower
build and substantially larger image. This optional profile does not configure or
promise GPU execution. The default image remains free of spaCy, Stanza, and PyTorch.

If your host UID/GID differs from `1000:1000`, set `DISCOURSELENS_UID` and
`DISCOURSELENS_GID` to the owning non-root user before running Compose.

For a direct CLI invocation, choose a unique image tag for each checkout if
multiple copies use the same Docker engine:

```bash
docker build -t discourselens:local-checkout-a .
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/research:/workspace/project" discourselens:local-checkout-a \
  discourselens document show /workspace/project REVISION_ID
```

## Author

Damir E. Blazevic Limone (limonebcn@gmail.com). Made with the help of Claude, by Anthropic. To cite the program, use [CITATION.cff](CITATION.cff).

## License

DiscourseLens is distributed under the GNU Affero General Public License v3.0
only. This permits commercial use when the license terms are followed, so the
public license does not require every commercial user to pay DiscourseLens.
The project may offer a separate written commercial license for proprietary use;
see [LICENSING.md](docs/LICENSING.md) for the separate DiscourseLens and
PyMuPDF terms and the limits of that option.
