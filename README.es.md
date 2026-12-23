# DiscourseLens

English: [README.md](README.md)

DiscourseLens es una aplicación para lingüistas, pensada sobre todo para el análisis crítico del discurso. Tiene cuatro partes que trabajan con los mismos documentos:

- **Un laboratorio de lingüística de corpus.** Concordancias, frecuencias con su dispersión, palabras clave, colocaciones, perfiles de palabra, gramática y actores sociales, comparación de grupos de textos y pruebas estadísticas. Todas las cifras las calcula el programa, sin modelos de lenguaje.
- **Un cribado.** Trece preguntas con cita obligatoria y diez marcadores calculados, para decidir qué textos analizar antes. El resultado se ve como un termómetro con su margen de error y dice qué formas de dominación aparecen y contra quién. Lea [qué se ha comprobado y qué falta](docs/METODO.es.md#el-cribado-y-los-marcadores).
- **Un Estudio para el análisis crítico del discurso.** El documento se lee segmento a segmento: contexto, codificación, actores, hallazgos, ideología, silencios, examen crítico e informe, en un marco sociocognitivo según van Dijk. Cada cita se comprueba en el texto. Usted acepta, corrige o rechaza cada proposición codificada.
- **Una conexión para asistentes (MCP).** Claude, ChatGPT u otro asistente puede hacer el análisis con las herramientas del programa. No hace falta ninguna clave de API.

Un estudio también puede ejecutarlo un modelo que usted configure con su propia clave. La codificación automática es una propuesta que hay que revisar, no un resultado validado. Lea [cómo analiza y dónde están sus límites](docs/METODO.es.md).

La interfaz y los informes existen en español e inglés. La imagen web estándar trae analizadores para español, inglés, catalán, portugués, francés y alemán. Las listas de formas discursivas de las cuatro últimas, y las del italiano, no las han revisado hablantes nativos.

## Instalación

Necesita Docker con Compose. Desde una copia de este repositorio:

```bash
./scripts/start-local.sh
```

El guion construye la imagen, crea una carpeta de proyecto privada y abre la aplicación en `http://127.0.0.1:8000`. La imagen incluye los analizadores citados y el reconocimiento óptico de caracteres para páginas escaneadas. La primera construcción tarda. Con `--local-embeddings` se usan además vectores semánticos locales con Ollama.

Para actualizar después de recibir código nuevo:

```bash
docker compose -f compose.web.yaml up -d --build web
```

La aplicación no sale de su equipo mientras usted no la publique.

Sin Docker (por ejemplo, para usar la orden local de MCP), con [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra web --extra mcp --extra linguistics --group models
```

El analizador del italiano va aparte porque su licencia no permite el uso comercial: añada `--group models-noncommercial` solo si esa licencia se ajusta a su caso.

## Primeros pasos

1. Abra `http://127.0.0.1:8000` y cree una cuenta con su correo y una contraseña.
2. Suba un documento: PDF, DOCX, TXT, Markdown o HTML. Léalo en la aplicación para comprobar el texto extraído.
3. Abra el Estudio en `http://127.0.0.1:8000/estudio`.
4. Explore la lengua en el laboratorio o inicie un análisis crítico: escriba su pregunta de investigación y lo que sabe del texto. Si da una hipótesis, queda oculta hasta el final.
5. Revise las proposiciones codificadas y exporte el informe.

La página inicial de la aplicación ofrece además una conversación sobre sus documentos, que requiere un modelo configurado en los ajustes.

Para trabajar desde un asistente, sin navegador:

```bash
claude mcp add discourselens -- uv run --project /ruta/a/discourselens discourselens-mcp --language es
```

## Guías

- [El método](docs/METODO.es.md): teoría, etapas, controles, estadística, revisión, límites y cómo describirlo en un artículo.
- [Revisión bibliográfica](docs/research/REVISION.es.md): las investigaciones que justifican el diseño.
- [Conectar un asistente (MCP)](docs/MCP.es.md): claude.ai, Claude Desktop, Claude Code, ChatGPT y otros.
- [Guía de la conversación](docs/CONVERSATION_GUIDE.es.md) y [gasto estimado](docs/SPENDING.es.md).

En inglés: [despliegue web](docs/WEB_DEPLOYMENT.md), [modelos y privacidad](docs/MODELS_AND_PRIVACY.md), [ejemplos del motor](docs/EXAMPLES.md), [línea de órdenes](docs/CLI_REFERENCE.md), [SDK de Python](docs/PYTHON_SDK.md) y [licencias](docs/LICENSING.md).

## Privacidad

El laboratorio y las estadísticas funcionan en su equipo. Cuando un asistente se conecta, o cuando ejecuta un estudio con un modelo configurado, el texto que lee llega a ese proveedor. No envíe materiales que no pueda compartir.

## Autoría

Damir E. Blazevic Limone (limonebcn@gmail.com). Hecho con la ayuda de Claude, de Anthropic. Para citar el programa, use [CITATION.cff](CITATION.cff).

## Licencia

DiscourseLens se distribuye con la licencia GNU Affero General Public License, versión 3.0 únicamente. Los analizadores lingüísticos tienen licencias propias. Vea [LICENSING.md](docs/LICENSING.md).
