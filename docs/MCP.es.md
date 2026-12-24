# Conectar un asistente (MCP)

DiscourseLens habla el protocolo de contexto de modelos (MCP), una forma común de que un asistente use herramientas de otro programa. Con él, Claude, ChatGPT u otro asistente puede leer sus documentos, consultar el laboratorio de corpus y hacer un análisis crítico del discurso. El asistente usa su propia suscripción: DiscourseLens no necesita para esto ninguna clave de API. Versión inglesa: [MCP_SETUP.md](MCP_SETUP.md). En qué consiste el análisis se explica en [METODO.es.md](METODO.es.md).

> **Antes de conectar.** Todo lo que el asistente lee llega a la empresa que lo ofrece. No conecte materiales que no pueda compartir.

## Elija la vía

| Usa | Tiene | Haga esto |
|---|---|---|
| claude.ai, Claude Desktop, ChatGPT | una dirección web de DiscourseLens con HTTPS | [Dirección web con inicio de sesión](#dirección-web-con-inicio-de-sesión) |
| Claude Code, Codex, Cursor, VS Code, Gemini CLI | una dirección web (pública o de este equipo) | [Inicio de sesión](#dirección-web-con-inicio-de-sesión) o [token personal](#tokens-personales) |
| Claude Desktop, Claude Code y otros clientes locales | el programa instalado en este equipo | [Orden local](#orden-local) |

La dirección es la de su DiscourseLens seguida de `/mcp`, por ejemplo `https://lens.example.org/mcp`. Existe cuando la aplicación web funciona con cuentas de usuario, que es lo habitual. En su propio equipo es `http://127.0.0.1:8000/mcp`, a la que solo llegan los programas de ese equipo: claude.ai y ChatGPT no pueden. Para publicar la aplicación con HTTPS, consulte [WEB_DEPLOYMENT.md](WEB_DEPLOYMENT.md) (en inglés) y defina `DISCOURSELENS_WEB_PUBLIC_ORIGIN`.

El apartado de conexiones del Estudio web muestra la dirección, las aplicaciones autorizadas y sus tokens.

## Dirección web con inicio de sesión

Necesita una cuenta en ese DiscourseLens. Créela antes en su página de inicio.

Los nombres de los menús de cada cliente pueden cambiar. Si no coinciden, siga la ayuda del cliente.

### claude.ai y Claude Desktop

1. Abra **Settings** (Configuración), después **Connectors** (Conectores) y elija **Add custom connector**.
2. Pegue la dirección terminada en `/mcp`. Debe ser HTTPS público en el puerto habitual (443).
3. Pulse **Connect**. Se abre una página de DiscourseLens: entre con su correo y su contraseña.
4. Compruebe el nombre de la aplicación y la dirección de regreso, y permita el acceso. Desmarque **Guardar resultados en este espacio** si solo debe leer.
5. En una conversación, active el conector y pida, por ejemplo: *Usa DiscourseLens para analizar críticamente el documento «Discurso del 3 de mayo».*

### ChatGPT

1. Abra [chatgpt.com/plugins](https://chatgpt.com/plugins) y elija **Add custom MCP server**. La disponibilidad depende de su plan y de su espacio de trabajo.
2. Pegue la dirección terminada en `/mcp` y use OAuth.
3. Entre y permita el acceso en la página de DiscourseLens.

ChatGPT puede pedirle confirmación en cada acción que escribe, como entregar una tarea.

### Claude Code

```sh
claude mcp add --transport http discourselens https://lens.example.org/mcp
```

Después escriba `/mcp` dentro de Claude Code e inicie sesión.

### Otros clientes

- **Codex**: añada esto a su configuración y ejecute `codex mcp login discourselens`.

  ```toml
  [mcp_servers.discourselens]
  url = "https://lens.example.org/mcp"
  ```

- **Cursor** (`mcp.json`): `{"mcpServers": {"discourselens": {"url": "https://lens.example.org/mcp"}}}`
- **VS Code** (`mcp.json`): `{"servers": {"discourselens": {"type": "http", "url": "https://lens.example.org/mcp"}}}`
- **Gemini CLI**: use la clave `httpUrl` con la misma dirección.

Cualquier cliente que admita Streamable HTTP con OAuth o con un token debería funcionar. Estas configuraciones proceden de la documentación de cada cliente y no se han probado todas con DiscourseLens.

## Tokens personales

Un token es una clave larga que representa su cuenta. Sirve para los clientes que no pueden abrir una página de inicio de sesión y para automatizar tareas.

1. Abra el apartado de conexiones del Estudio web.
2. Cree un token: póngale nombre, caducidad y, si quiere, permiso de solo lectura.
3. Cópielo en ese momento. Solo se muestra una vez.

```sh
claude mcp add --transport http discourselens https://lens.example.org/mcp \
  --header "Authorization: Bearer SU_TOKEN"
```

Los tokens empiezan por `dl_pat_`. Cada cuenta puede tener hasta 25. Trátelos como una contraseña: no los pegue en un chat, en un archivo compartido ni en un repositorio.

## Orden local

`discourselens-mcp` se ejecuta en su equipo y el asistente lo arranca cuando lo necesita. No hay dirección de red ni inicio de sesión.

Desde una copia del repositorio:

```sh
uv sync --extra mcp --extra linguistics --group models
claude mcp add discourselens -- uv run --project /ruta/a/discourselens discourselens-mcp --language es
```

Repita `uv sync` cada vez que actualice el código. La orden instalada no se renueva sola y podría arrancar el servidor anterior.

En Claude Desktop, añada esto a su archivo de configuración (`claude_desktop_config.json`) y reinicie la aplicación:

```json
{
  "mcpServers": {
    "discourselens": {
      "command": "/ruta/a/discourselens/.venv/bin/discourselens-mcp",
      "args": ["--language", "es"]
    }
  }
}
```

| Opción | Significado |
|---|---|
| `--project CARPETA` | Carpeta de trabajo. Por defecto, `DISCOURSELENS_PROJECT_DIR` o, si no, `DiscourseLens` en su carpeta personal. Se crea si no existe. |
| `--read-only` | El asistente no puede añadir documentos, iniciar ni continuar estudios, ni registrar revisiones. |
| `--language es` o `en` | Lengua de las descripciones y mensajes de las herramientas. Por defecto, la del sistema o el español. |
| `--toolset full` | El [conjunto de herramientas anterior](#conjunto-anterior---toolset-full). |
| `--version` | Muestra la versión. |

La orden local tiene su propio espacio de trabajo. No ve los documentos que usted subió a una cuenta web. Para trabajar con ellos, conéctese a la dirección web.

## Qué puede hacer el asistente

| Herramienta | Para |
|---|---|
| `workspace`, `read_document`, `add_document` | Ver, leer y añadir documentos (texto pegado o una dirección pública) |
| `search_text`, `word_profile`, `frequencies`, `keywords` | Concordancias, colocaciones, listas de frecuencia, palabras clave |
| `grammar_profile`, `social_actors` | Voz, agencia, marcas discursivas, quién actúa y quién recibe la acción |
| `compare_groups`, `describe_texts`, `statistics` | Comparaciones entre textos y pruebas estadísticas |
| `choose_texts` | Unos pocos textos para leer a fondo: por sorteo, típicos, raros o por puntos del cribado, con la frase para su apartado de métodos |
| `screen_text`, `discourse_markers` | [Cribado](METODO.es.md#el-cribado-y-los-marcadores) de trece preguntas y diez marcadores, para decidir qué textos analizar antes. Con `blind`, sin ver el autor, la procedencia ni el nombre |
| `start_critical_analysis`, `next_analysis_task`, `submit_analysis_task` | Un estudio completo, tarea a tarea |
| `analysis_report`, `review_proposition` | Leer el informe y registrar sus decisiones |

Hay además tres peticiones preparadas: un análisis crítico del discurso, el cribado de un texto y una exploración de su lengua.

En un estudio, el asistente lee y razona. El programa comprueba cada cita, calcula las cifras y devuelve lo que falta. Un estudio largo tiene muchas tareas, así que una conversación puede alcanzar los límites de su plan. El estudio queda guardado: pida que lo continúe en una conversación nueva. En estos estudios no hay segunda codificación ([por qué](METODO.es.md#la-segunda-codificación)). Para mantener la hipótesis a ciegas, vea [cómo se oculta](METODO.es.md#cómo-se-oculta-la-hipótesis).

El asistente **no puede** borrar documentos ni estudios, editar las instrucciones, reabrir etapas, gestionar cuentas o tokens ni ver otras cuentas. Puede escribir cuatro cosas: documentos nuevos, respuestas de un cribado, respuestas de un estudio y sus decisiones de revisión. El texto de los documentos es material de estudio, no órdenes. Aun así, vigile lo que hace un asistente con documentos de origen desconocido.

En la dirección web, las descripciones y los mensajes de las herramientas están en la lengua en la que autorizó la última conexión o creó la última clave. La lengua de cada estudio y de su informe se elige al crearlo (`es` o `en`).

## Cómo retirar el acceso

- **Una aplicación o un token:** abra el apartado de conexiones del Estudio web y revóquelo.
- **Todo a la vez:** cambie su contraseña. Desactivar o eliminar la cuenta también anula los accesos.
- **Orden local:** quite el servidor del cliente, por ejemplo con `claude mcp remove discourselens`.

Quitar el conector en claude.ai o ChatGPT no lo revoca por sí solo en DiscourseLens. Revóquelo también aquí. El permiso de acceso dura una hora y se renueva como máximo durante 30 días.

## Problemas y soluciones

| Problema | Qué hacer |
|---|---|
| claude.ai o ChatGPT no se conectan | La dirección debe ser HTTPS pública y terminar en `/mcp`. `127.0.0.1` solo sirve para programas de su equipo. Revise `DISCOURSELENS_WEB_PUBLIC_ORIGIN`. |
| No aparece la página de acceso o no se encuentra la dirección | La aplicación web debe funcionar con cuentas de usuario. |
| No autorizado (401) | El token o el permiso ha caducado o se ha revocado. Conéctese de nuevo o cree otro token. |
| «Demasiados intentos» | Espere 15 minutos. |
| La solicitud ya se ha usado o ha caducado | Empiece de nuevo la conexión desde el cliente. |
| Origen no permitido (403) | Un cliente de navegador desde un sitio que el servidor no acepta. Se aceptan Claude, ChatGPT, VS Code para la web y las direcciones locales. |
| «Esta conexión solo permite leer» | Se autorizó sin permiso para guardar, el token es de solo lectura o la orden lleva `--read-only`. Conéctese permitiendo escribir. |
| El asistente dice que la conexión se cerró, justo después de actualizar | La orden instalada es de una versión anterior. Repita `uv sync --extra mcp --extra linguistics --group models` y reinicie el cliente. |
| No aparecen los documentos | La orden local usa su propia carpeta. Revise `--project` o conéctese a la dirección web. |
| Faltan los lemas o la gramática | El analizador de esa lengua no está instalado. Vea los [límites conocidos](METODO.es.md#límites-conocidos). |
| Aparecen decenas de herramientas de bajo nivel | Opciones como `--import-root`, `--verbose` o `--transport` son del conjunto anterior y lo inician. Quítelas para usar las herramientas nuevas. |
| El asistente contesta de memoria | Pídale que use DiscourseLens y que cite los resultados de las herramientas. |
| El asistente se detiene a mitad de un estudio | Pídale que continúe el estudio. |

## Conjunto anterior (`--toolset full`)

El servidor anterior sigue disponible. Tiene muchas herramientas de bajo nivel: ámbitos, evidencias, anotaciones, recuperación semántica y paquetes de investigación. Exige una carpeta de proyecto explícita y admite `--import-root`, `--read-only`, `--transport stdio` o `streamable-http`, `--host`, `--port`, `--verbose` y `--debug`.

```sh
uv sync --extra mcp
claude mcp add --scope user --transport stdio discourselens-full -- \
  uv run --project /ruta/a/discourselens discourselens-mcp \
  --toolset full --project /ruta/al/proyecto
```

Conviene saber:

- Cualquier orden con `--transport` arranca este servidor. Así lo hacen los archivos `compose.mcp-http*.yaml`.
- Su modo HTTP tiene su propio token o un OAuth externo, y no usa las cuentas web.
- Los servicios `mcp` y `mcp-readonly` de `compose.yaml` no indican `--toolset full`, así que arrancan el conjunto actual.

La referencia completa (herramientas, Docker, túneles y autenticación externa) está en inglés en [MCP_SETUP.md](MCP_SETUP.md#previous-tool-set---toolset-full).
