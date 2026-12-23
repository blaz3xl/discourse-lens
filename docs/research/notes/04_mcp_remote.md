# Remote MCP server: one HTTPS URL + OAuth + per-user data (state of 22 December 2026)

## 0. Method and limits
- No Web of Science or Scopus subscription. This is a protocol/engineering topic: sources are official specifications, vendor docs, SDK source and a few public bug reports. No academic database was needed. The RFCs' DOIs were checked in Crossref (title, authors, year).
- Web pages have no DOI. Each was fetched on 2026-12-22 and is listed by URL in §12. GitHub issue reports are community evidence, marked **[community]**.
- **Nothing was executed against a server.** SDK behaviour comes from reading the source on the `main` branch [PY-SRC]; the §11 design is untested.
- "Judgement" marks my recommendation, not a documented requirement.

## 1. Versions
| Item | State | Source |
|---|---|---|
| Latest MCP spec | 2026-07-28: stateless, no `initialize`, no `Mcp-Session-Id`, `server/discover` mandatory, `Mcp-Method`/`Mcp-Name` headers, DCR deprecated in favour of CIMD | [SPEC-CHG] |
| Claude | Follows authorization specs 2025-03-26 / 06-18 / 11-25 [A-BUILD]; speaks 2026-07-28 if `server/discover` answers quickly, and some connections still use `initialize`, so serve both eras [A-ELIC] | |
| ChatGPT/Codex auth | Documented against 2025-11-25 authorization spec, plus 2026-07-28 `iss` rules | [O-AUTH] |
| Python SDK | 2.4.1 (2026-12-21); 1.x maintenance line is 1.30.1 | [PY-REL] |
| This repository (read-only look) | `uv.lock` has mcp 2.2.0; `mcp_auth.py` is a resource server for an **external** OIDC issuer; `mcp_server.py` runs `json_response=True, stateless_http=True`, no explicit `transport_security`, about three dozen `@server.tool()` | local files |

## 2. What each client needs

| Client | URL entry | Client registration | Redirect URI(s) | Limits |
|---|---|---|---|---|
| claude.ai / Desktop / mobile / Cowork | Add custom connector; public internet, **port 443** [A-ADD] | CIMD if AS metadata has `client_id_metadata_document_supported:true` **and** `"none"` in auth methods, else DCR; or manual client ID [A-AUTH] | `https://claude.ai/api/mcp/auth_callback` [A-AUTH][CIMD-CL] | tool call 240 s; result ~150,000 chars [A-BUILD]; discovery/register/token 10 s, refresh 30 s [A-AUTH] |
| Claude Code | `claude mcp add --transport http <name> <url>`, then `/mcp` [CC] | own CIMD `https://claude.ai/oauth/claude-code-client-metadata`; DCR; `--client-id`, `--callback-port` [CC][A-AUTH] | `http://localhost/callback`, `http://127.0.0.1/callback`, **any port** [A-AUTH][CIMD-CC] | 25,000 tokens (`MAX_MCP_OUTPUT_TOKENS`), >50,000 chars saved to file; per-tool override `_meta["anthropic/maxResultSizeChars"]`; full tool name ≤128; description/instructions cut at 4,096 chars (16,384 via tool search) [CC] |
| ChatGPT | chatgpt.com/plugins → Add custom MCP server; URL with `/mcp`; SSE or streamable HTTP [O-DEV][O-CONN] | static client, else CIMD (`none` or `private_key_jwt`), else DCR [O-AUTH][O-DEV] | with RFC 9207 `iss`: `https://chatgpt.com/connector_platform_oauth_redirect` (CIMD `https://chatgpt.com/oauth/client.json`); without: `https://chatgpt.com/connector/oauth/{callback_id}` (CIMD `.../oauth/{callback_id}/client.json`) [O-AUTH][CIMD-OA] | No official timeout, tool-name or result limit found. ~60 s tool timeout is forum hearsay: **UNVERIFIED** [O-FORUM] |
| Codex (CLI/IDE/desktop) | `[mcp_servers.x] url=...`; `codex mcp login x` [CODEX] | CIMD, DCR, pre-registered | `http://127.0.0.1/callback[/{id}]`, variable port [CODEX] | `startup_timeout_sec` 10, `tool_timeout_sec` 60 [CODEX] |
| Cursor | `mcp.json` `{"url":...}`; current docs page is branded "Grok Build" [CURSOR] | DCR (public client) or static `auth.CLIENT_ID` | `https://www.cursor.com/agents/mcp/oauth/callback`, `http://localhost:8787/callback` [CURSOR]. Older custom-scheme callbacks: **UNVERIFIED** | not found |
| VS Code | `mcp.json` [VSC] | configured ID → saved → CIMD `https://vscode.dev/oauth/client-metadata.json` → DCR [VSC-EXT] | `http://127.0.0.1:33418/`, `https://vscode.dev/redirect` [VSC-EXT][CIMD-VS] | 128 tools per request (local agent) [VSC-TOOLS] |
| Gemini CLI | `httpUrl` (not `url`, which means SSE) [GEM] | DCR / manual; OAuth auto on 401 | `http://localhost:<random>/oauth/callback` [GEM] | tool 10 min; names cut at 63 chars, exposed as `mcp_{server}_{tool}` [GEM]. Since 2026-06-18 only for enterprise licences [GEM-README] |
| Antigravity (successor for consumer Gemini users) | "Server URL" / `serverUrl` [AGY] | DCR, CIMD, or own client | own client: `https://antigravity.google/oauth-callback` | 180 s per tool call, 300 s connect [AGY] |

**Redirect policy (judgement):** exact match for every HTTPS URI; loopback (`127.0.0.1`, `[::1]`, `localhost`) match ignoring the port [A-AUTH][RFC8252]; reject other `http:` [SPEC-SEC]; show the redirect host on the consent screen [SPEC-SEC][A-AUTH].

## 3. Endpoints (host `H = https://node.example.ts.net`, MCP at `H/mcp`)

| Method + path | Purpose | Required by |
|---|---|---|
| POST `/mcp` | the only MCP endpoint; 2026-only servers answer GET/DELETE with 405 | [SPEC-HTTP] |
| GET `/.well-known/oauth-protected-resource/mcp` and root alias | RFC 9728; clients try header URL, then path form, then root | [SPEC-DISC][A-AUTH] |
| GET `/.well-known/oauth-authorization-server` | RFC 8414 (issuer without path) | [SPEC-DISC] |
| POST `/register` | DCR (JSON) | [RFC7591][A-AUTH] |
| GET `/authorize` | code + PKCE | [SPEC-AUTH] |
| POST `/token` | form-encoded; code and refresh grants | [A-AUTH] |
| POST `/revoke` | RFC 7009; optional in MCP | [RFC7009][PY-SRC] |

### 3.1 401 challenge
```http
POST /mcp HTTP/1.1                      (no Authorization)
HTTP/1.1 401 Unauthorized
WWW-Authenticate: Bearer resource_metadata="H/.well-known/oauth-protected-resource/mcp", scope="mcp:read"
```
Must be a real 401: Claude ignores the header on 200 [A-AUTH]. Insufficient scope: 403 with `error="insufficient_scope", scope="all needed scopes", resource_metadata=...` [SPEC-AUTH]. ChatGPT per-tool linking additionally needs `securitySchemes` and an error result with `_meta["mcp/www_authenticate"]` [O-AUTH][O-PL]; only relevant for mixed anonymous/authenticated servers.

### 3.2 Protected resource metadata
```json
{"resource":"H/mcp","authorization_servers":["H"],"scopes_supported":["mcp:read"],"bearer_methods_supported":["header"]}
```
`resource` must equal the URL the user typed, path included [A-AUTH]. Claude uses only the first `authorization_servers` entry [A-AUTH]. Do not list `offline_access` here [SPEC-AUTH].

### 3.3 Authorization server metadata
```json
{"issuer":"H","authorization_endpoint":"H/authorize","token_endpoint":"H/token",
 "registration_endpoint":"H/register","revocation_endpoint":"H/revoke",
 "scopes_supported":["mcp:read"],"response_types_supported":["code"],
 "grant_types_supported":["authorization_code","refresh_token"],
 "token_endpoint_auth_methods_supported":["none","client_secret_post","client_secret_basic"],
 "code_challenge_methods_supported":["S256"],
 "client_id_metadata_document_supported":true,
 "authorization_response_iss_parameter_supported":true}
```
- `issuer` must be byte-identical to the PRM entry and to every `iss` (no trailing-slash drift) [SPEC-DISC][O-AUTH].
- No `code_challenge_methods_supported` → clients must refuse [SPEC-SEC][O-AUTH].
- Set the `iss` flag only if **every** authorization response, errors included, carries `iss` [O-AUTH][SPEC-AUTH].

### 3.4 Dynamic registration
```http
POST /register   Content-Type: application/json
{"client_name":"Claude","redirect_uris":["https://claude.ai/api/mcp/auth_callback"],
 "grant_types":["authorization_code","refresh_token"],"response_types":["code"],
 "token_endpoint_auth_method":"none","application_type":"web"}

201 {"client_id":"b1c...","client_id_issued_at":1798000000,"redirect_uris":[...],"token_endpoint_auth_method":"none", ...}
400 {"error":"invalid_client_metadata","error_description":"..."}
```
Claude registers anew on each fresh connection [A-AUTH]; ChatGPT once per connection and then reuses it, so never expire or purge clients in use [O-AUTH]. Rate-limit and garbage-collect only unused ones (judgement).

**CIMD:** when `client_id` is an HTTPS URL, fetch it; require `client_id` == URL and `client_id, client_name, redirect_uris`; honour cache headers [SPEC-REG]. Guard against SSRF [SPEC-SEC]: HTTPS only, resolve and block private addresses, no redirects, size cap, timeout of a few seconds, optionally a host allowlist (judgement for the specifics).

### 3.5 Authorize
```http
GET /authorize?response_type=code&client_id=...&redirect_uri=...&state=...
    &code_challenge=<BASE64URL(SHA256(verifier))>&code_challenge_method=S256
    &scope=mcp%3Aread&resource=https%3A%2F%2Fnode.example.ts.net%2Fmcp
302 Location: <redirect_uri>?code=...&state=...&iss=https%3A%2F%2Fnode.example.ts.net
```
Authorization code flow [RFC6749]; PKCE [RFC7636]; `iss` [RFC9207]; metadata shapes [RFC8414][RFC9728]; bearer errors [RFC6750]. Unknown client or bad redirect URI: show an error, never redirect [PY-SRC][SPEC-SEC]. Validate `resource` (else `invalid_target`) [RFC8707].

### 3.6 Token, refresh, revoke
```http
POST /token   Content-Type: application/x-www-form-urlencoded
grant_type=authorization_code&code=...&redirect_uri=...&client_id=...&code_verifier=...&resource=H%2Fmcp

200 Cache-Control: no-store
{"access_token":"...","token_type":"Bearer","expires_in":3600,"refresh_token":"...","scope":"mcp:read"}

POST /token
grant_type=refresh_token&refresh_token=...&client_id=...&resource=H%2Fmcp
200 {new access_token, NEW refresh_token}      400 {"error":"invalid_grant"}

POST /revoke
token=...&token_type_hint=refresh_token&client_id=...      -> 200 even if unknown
```
- Rotate refresh tokens for public clients [SPEC-SEC]; return the new one in the response that invalidates the old; dead token → `invalid_grant`, not a custom code [A-AUTH].
- Claude refreshes on 401 and up to 5 min before expiry [A-AUTH].
- Clients may not assume a refresh token [SPEC-AUTH]; issue one anyway. Claude asks for `offline_access` only if you advertise it [A-LAZY], so do not (judgement: it avoids scope rejections).
- Judgement: code TTL ≤60 s and single-use; access 1 h; refresh 30 d sliding; reuse of a rotated token revokes the family, with a few seconds' grace for retries.
- `resource` is sent on both authorize and token requests [SPEC-AUTH]; bind it to the token and check it on every MCP call [SPEC-SEC]. Never accept tokens in the query string [SPEC-AUTH].

## 4. Transport behaviour
- 2026-07-28 request: headers `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` (tool calls), `Accept: application/json, text/event-stream`; `_meta` carries version and capabilities; header/body mismatch = 400 `-32020`; unsupported version = 400 `-32022` [SPEC-HTTP][SPEC-VER].
- `Origin` present and invalid → 403 [SPEC-HTTP]. Over-strict Origin checks also break Claude [A-TEST]; log rejections.
- Answer with JSON or SSE; if SSE, send `X-Accel-Buffering: no` [SPEC-HTTP].
- `tools/list` must not vary per connection; it may vary by the credential's scopes; keep order deterministic; results carry `ttlMs`, `cacheScope` [SPEC-TOOLS][SPEC-CHG]. State across calls = explicit handles, re-authorized every call [SPEC-TOOLS].

## 5. Python SDK 2.x
### 5.1 API
- `from mcp.server import MCPServer` (1.x: `mcp.server.fastmcp.FastMCP`) [PY-MIG].
- `mcp.streamable_http_app(streamable_http_path="/mcp", json_response=, stateless_http=, transport_security=, max_request_body_size=, host=)` returns Starlette [PY-SRC].
- Resource server: `token_verifier=` + `auth=AuthSettings(issuer_url, resource_server_url, required_scopes, validate_token_resource=True)`. `TokenVerifier.verify_token() -> AccessToken|None` must fill `resource` and `subject`; handlers read `get_access_token()` [PY-AUTH][PY-SRC].
- AS: `OAuthAuthorizationServerProvider` methods: `get_client, register_client, authorize` (returns redirect URL), `load_authorization_code, exchange_authorization_code, load_refresh_token, exchange_refresh_token, load_access_token, revoke_token` [PY-SRC].
- `create_auth_routes(provider, issuer_url, client_registration_options=, revocation_options=)` returns Starlette routes: AS metadata, `/authorize, /token, /register, /revoke`. Registration and revocation are **off by default** [PY-SRC].
- Passing `auth_server_provider=` to `MCPServer` still works, but the docs tell new servers not to use it [PY-AUTH]. Calling `create_auth_routes` yourself keeps AS and RS separate (§11).

### 5.2 Gaps found in the source (verify by test) [PY-SRC]
| # | Behaviour | Consequence / fix |
|---|---|---|
| G1 | Default `host=127.0.0.1` enables a localhost-only Host/Origin allowlist | behind a real hostname every request is **421** (or 403 Origin); set `transport_security` [PY-DEPLOY]. Passing a non-local `host` instead silently **disables** protection |
| G2 | A mounted sub-app's lifespan never runs | enter `mcp.session_manager.run()` in FastAPI lifespan, else "Task group is not initialized" [PY-ASGI] |
| G3 | `validate_redirect_uri` is exact-match | CIMD loopback clients fail on the port; override it in your client subclass |
| G4 | No CIMD fetching; metadata omits the CIMD and `iss` flags | implement in `get_client`; serve your own metadata route **before** the SDK's |
| G5 | No `iss` on the handler's error redirects | add it (wrapper on `/authorize`), or do not advertise the flag |
| G6 | `/authorize` and `/token` do not validate `resource` | provider must reject foreign resources in `authorize()` and copy it to tokens |
| G7 | Client with `scope=None` may request no scope (`invalid_scope`) | set `default_scopes`, and set `scope` on CIMD clients |
| G8 | CIMD docs may name `private_key_jwt` as preference (ChatGPT does [CIMD-OA]) | on the loaded record force `token_endpoint_auth_method="none"`; advertise `none` |
| G9 | DCR accepts any redirect URI syntax | enforce §2 policy in `register_client` (raise `RegistrationError`) |
| G10 | Rotation and reuse detection are not provided | do them in `load_/exchange_refresh_token` |
| G11 | Only the path-suffixed PRM route is created | add a root alias |

### 5.3 1.x versus 2.x
| Topic | 1.x | 2.x |
|---|---|---|
| Class | `FastMCP` | `MCPServer` [PY-MIG] |
| `stateless_http, json_response, host, transport_security` | constructor | `run()`/app factory [PY-MIG][PY-V1] |
| Protocol | handshake era only (≤2025-11-25) [PY-MIG] | both eras on one app, routed by header; no switch [PY-LEG] |
| Stateless | `stateless_http` | modern requests are always sessionless; flag affects legacy only [PY-DEPLOY] |
| AS metadata auth methods | secret methods only, **no `none`** (breaks Claude CIMD selection) | includes `none` [PY-V1][PY-SRC] |
| `/token` client-auth failure | `unauthorized_client` | `invalid_client` [PY-MIG] |
| Path-less metadata URLs | gained a trailing slash | preserved when parsed from strings [PY-MIG] |
| Types | camelCase attributes | snake_case [PY-MIG] |
| Sync tools | on the event loop | worker thread [PY-MIG] |
| `MCPError` raised in tool | `isError` result | JSON-RPC error; raise `ToolError` for model-visible errors [PY-MIG][PY-ERR] |
| Request body | — | 4 MiB, else 413 [PY-MIG] |

Also 2.x: other exceptions give the model only a generic failure [PY-ERR]; legacy stateful sessions are per process (sticky routing) and expire after 30 idle minutes [PY-LEG]. Upgrade note: 2.4.x drops Python 3.10 [PY-REL].

## 6. Tool design
- **Few, workflow-level tools**, not one per API endpoint; consolidate chained steps; search instead of list-everything [ANTH-ENG]. No official optimum count; judgement: 8–15 remote, well below the current three dozen. VS Code caps a request at 128 across all servers [VSC-TOOLS].
- **Naming:** unambiguous, namespaced by service/resource; prefix vs suffix matters, so evaluate [ANTH-ENG]. ≤64 chars [A-REV]; ASCII `A-Za-z0-9_-.` [SPEC-TOOLS]; judgement: avoid dots, keep ≤40 so client prefixes fit Gemini's 63.
- **Parameters:** explicit names (`document_id`, not `id`, except `fetch`), enums, constraints [ANTH-ENG][PY-TOOLS]. Top-level property names 1–64 chars and valid JSON Schema 2020-12, or Claude Code drops the tool [CC].
- **Descriptions:** write as for a new colleague [ANTH-ENG]; "Use this when…" [O-DEV]; key words first [CC]; server `instructions` self-contained in the first 512 chars [O-DEV]. No instructions that steer Claude's behaviour or other tools [A-REV].
- **Responses:** high-signal fields, readable identifiers, `response_format: concise|detailed`, pagination/filter/truncation with defaults and a hint on how to narrow [ANTH-ENG]. Judgement: ≤20k tokens (≈60–80k chars) so it fits every client.
- **Structured output:** declare `outputSchema`; also put serialized JSON in a text block [SPEC-TOOLS]; SDK derives the schema from the return annotation [PY-SO].
- **Errors:** `isError: true` with what was wrong and what to do next; protocol errors only for malformed requests [SPEC-TOOLS][ANTH-ENG]. In the SDK raise `ToolError` [PY-ERR].
- **Annotations:** every tool `title` plus `readOnlyHint` or `destructiveHint` [A-REV]; OpenAI public review wants `readOnlyHint, openWorldHint, destructiveHint` accurate [O-REV]; ChatGPT treats tools without `readOnlyHint` as writes [O-DEV]. Private-workspace data: `openWorldHint:false` [O-REV]. Hints are not security [SPEC-TOOLS][PY-TOOLS].
- **Separate read and write tools** [A-REV][O-PLAN].
- **ChatGPT company knowledge / deep research** (not needed for ordinary custom servers [O-DEV]): read-only [O-MCP]
  - `search(query: str) -> {"results":[{"id","title","url"}]}`
  - `fetch(id: str) -> {"id","title","text","url","metadata"?}`
  - same object in `structuredContent` and as JSON string in `content`; citations only when `url` is non-empty; URLs absolute and user-openable [O-MCP][O-PL].
- **Evaluate** with realistic multi-step tasks and iterate on descriptions [ANTH-ENG].

## 7. Tailscale Funnel as public HTTPS
| Fact | Source |
|---|---|
| Beta; public ports only 443, 8443, 10000; `*.ts.net` names; TLS terminates on your machine; non-configurable bandwidth limits | [TS-F] |
| Proxies only to `http://127.0.0.1` targets | [TS-CLI] |
| Forwards the original `Host`; sets `X-Forwarded-Host/Proto/For`; a non-root mount **strips** the mount prefix | [TS-SRC] |
| claude.ai needs the server reachable on **443** | [A-ADD] |
| claude.ai rejects hostnames resolving to private or CGNAT (100.64/10) addresses; IPv4 only | [A-TS] |

Consequences:
1. Use 443. Reports of 8443/10000 failing match the documented rule [TS-ISS] **[community]**.
2. Serve the whole app at `/`; do not `--set-path /mcp` (it would break `/.well-known/*` and the path) [TS-SRC].
3. Allowlist the exact public host (`node.tailnet.ts.net`) [TS-SRC][PY-DEPLOY]. In Docker, set uvicorn `--forwarded-allow-ips` to the proxy peer (bridge gateway) [PY-DEPLOY].
4. A tailnet device resolves the name to a private tailnet address (judgement from MagicDNS behaviour, **UNVERIFIED** here): test from outside the tailnet.
5. Streaming: no official Tailscale statement on SSE found. `json_response=True` avoids depending on it.
6. **[community]** Several claude.ai connectors behind Funnel failed with no request reaching the server, including some on 443; those issues are closed without a root cause visible in what I read (bodies only, not comment threads) [TS-ISS]. Treat Funnel as workable but keep a fallback (reverse proxy or another tunnel on a own domain) until tested with each client.
7. IP allowlisting: Funnel hides the source at TCP level; use `X-Forwarded-For` only from the trusted local proxy. Anthropic egress: `160.79.104.0/21`, `153.61.208.0/20` [A-IP]; OpenAI publishes `chatgpt-connectors.json` and offers mTLS [O-IP][O-AUTH]. Desktop/CLI clients connect from user machines, so an allowlist would block them.

## 8. "Connector fails to connect": causes in likely order
1. Non-public DNS / not on 443 / WAF or bot rule blocking egress (403/429 not from your app) [A-TS][A-ADD].
2. 421/403 from SDK Host/Origin allowlist [PY-DEPLOY].
3. No 401 + `resource_metadata`, or well-known paths 404 [A-TS].
4. `resource` ≠ entered URL; issuer mismatch; trailing slash [A-AUTH][SPEC-DISC].
5. Redirect (`/mcp`→`/mcp/`, http downgrade, other host drops `Authorization`) [A-TS][PY-DEPLOY].
6. No DCR and no CIMD; redirect URI rejected (loopback port) [A-AUTH].
7. PKCE not advertised [SPEC-SEC].
8. `/token` parses only JSON; slow (>10 s) [A-AUTH].
9. Audience check fails on canonicalization [A-TS].
10. `invalid_scope` (G7); existing ChatGPT link after clients were purged: `invalid_client` [O-TS].
11. Lifespan not started → 500 [PY-ASGI].
Claude shows an `ofid_` reference for sign-in/connect failures [A-TS].

## 9. Testing
```bash
H=https://node.example.ts.net      # run from OUTSIDE the tailnet
dig +short node.example.ts.net     # public IPv4 only
curl -i -X POST $H/mcp -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' -d '{}'
curl -i $H/.well-known/oauth-protected-resource/mcp
curl -i $H/.well-known/oauth-protected-resource
curl -i $H/.well-known/oauth-authorization-server
curl -sI $H/mcp                    # no 3xx
curl -i -X POST $H/register -H 'Content-Type: application/json' -d '{"redirect_uris":["http://127.0.0.1/callback"],"token_endpoint_auth_method":"none","grant_types":["authorization_code","refresh_token"],"response_types":["code"]}'

# modern discovery with a token
curl -i -X POST $H/mcp -H "Authorization: Bearer $T" -H 'Content-Type: application/json' \
 -H 'Accept: application/json, text/event-stream' -H 'MCP-Protocol-Version: 2026-07-28' -H 'Mcp-Method: server/discover' \
 -d '{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}'
# legacy handshake
curl -i -X POST $H/mcp -H "Authorization: Bearer $T" -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
 -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'

npx @modelcontextprotocol/inspector                       # web UI, runs the OAuth flow
npx @modelcontextprotocol/inspector --cli $H/mcp --transport http --method tools/list
```
[A-TS][A-TEST][INSP][SPEC-DISCOVER]. Then add it in claude.ai, `claude mcp add`, ChatGPT and one loopback client; Inspector passing does not prove the hosted apps will connect [TS-ISS] **[community]**.

## 10. Compliance checklist (testable)
Each item restates a requirement or recommendation sourced in §2–§8; thresholds without a source there are judgement.

**Network/transport**
1. Public DNS returns only global IPv4.
2. HTTPS on 443, valid certificate.
3. `POST /mcp` never 3xx.
4. Real Host accepted; forged Host → 421.
5. Forged `Origin` → 403; no Origin accepted.
6. `server/discover` answers in <1–2 s listing 2026-07-28.
7. Legacy `initialize` (2025-11-25) works on the same URL.
8. Works with any worker/restart (no in-memory session or tokens).

**Discovery**
9. No/invalid/expired token → 401 with `resource_metadata`.
10. PRM at path and root forms; `resource` == entered URL.
11. AS metadata: exact issuer; same string in PRM.
12. `S256` advertised; `plain` and missing challenge rejected.
13. `none` auth method + CIMD flag advertised.
14. `iss` on success and error redirects, or flag off.

**Registration/authorize**
15. DCR returns 201 for Claude, Cursor, loopback payloads; disallowed URI → 400.
16. CIMD works for the Claude, Claude Code, ChatGPT and VS Code documents; private-IP URL refused.
17. Loopback redirect matches on any port; HTTPS URIs exact.
18. Consent shows client name and redirect host, requires a logged-in user and CSRF token.
19. Unknown client/redirect → error page, no redirect.
20. Foreign `resource` → `invalid_target`.

**Tokens**
21. `/token` accepts form encoding, `no-store`, <10 s.
22. Code single-use, short TTL, wrong verifier → `invalid_grant`.
23. Refresh rotates; old token → `invalid_grant`.
24. Revoke kills access and refresh; password change/account deletion revokes all.
25. Tokens stored hashed; never logged; never in URLs.
26. Token for another audience → 401.

**Data/tools**
27. User A cannot read user B's object by guessing any ID or handle.
28. Every tool: title, annotations, ≤64-char name, output schema.
29. Worst-case result under 25k tokens, with pagination hint.
30. Bad arguments → `isError` with a fix; no traceback; slowest tool <60 s.
31. `/register`, `/token`, login and tool calls rate-limited [SPEC-TOOLS].
32. End-to-end connect tested in claude.ai, mobile, Claude Code, ChatGPT, Codex, Cursor or VS Code.

## 11. Minimal reference design (FastAPI + local password accounts as AS)
Same origin, one process: `issuer = H`, `resource = H/mcp`. Opaque random tokens, SHA-256 in the database (no JWT/JWKS needed since AS and RS share storage; judgement). The session cookie is used **only** on the consent page; `/mcp` accepts only Bearer.

Tables: `oauth_clients(id, metadata_json, source dcr|cimd, secret, created, last_used)`; `oauth_txn(id, client_id, params, expires)`; `oauth_codes(hash, client_id, user_id, redirect_uri, challenge, resource, scopes, expires, used)`; `oauth_tokens(hash, kind, family, client_id, user_id, resource, scopes, expires, rotated_at, revoked_at)`; "Connected apps" page listing and revoking grants.

```python
BASE, HOST = "https://node.example.ts.net", "node.example.ts.net"

class Client(OAuthClientInformationFull):              # G3
    def validate_redirect_uri(self, uri): ...           # exact for https; loopback ignores port

class Provider:                                        # OAuthAuthorizationServerProvider
    async def get_client(self, cid): ...               # DB, or SSRF-safe CIMD fetch; G7, G8
    async def register_client(self, info): ...         # redirect policy; G9
    async def authorize(self, client, p):              # G6
        if p.resource not in (None, BASE + "/mcp"): raise AuthorizeError("invalid_target")
        return f"{BASE}/oauth/consent?txn={store_txn(client, p)}"
    # load/exchange code, load/exchange refresh (rotate + reuse detection), load_access_token, revoke_token
    # load_access_token -> AccessToken(..., subject=str(user_id), resource=BASE + "/mcp", claims={"iss": BASE})

auth = AuthSettings(issuer_url=BASE, resource_server_url=BASE + "/mcp",
                    required_scopes=["mcp:read"], validate_token_resource=True)
mcp = MCPServer("name", auth=auth, token_verifier=ProviderTokenVerifier(provider))
mcp_app = mcp.streamable_http_app(json_response=True, stateless_http=True,
    transport_security=TransportSecuritySettings(allowed_hosts=[HOST],
        allowed_origins=[BASE, "https://claude.ai", "https://chatgpt.com"]))   # G1; adjust from logs

@asynccontextmanager
async def lifespan(app):                               # G2
    async with mcp.session_manager.run():
        yield

app = FastAPI(lifespan=lifespan)
# 1) own AS metadata route (§3.3, G4) and PRM root alias (G11)
# 2) app.router.routes += create_auth_routes(provider, auth.issuer_url,
#        client_registration_options=ClientRegistrationOptions(enabled=True,
#            valid_scopes=["mcp:read"], default_scopes=["mcp:read"]),
#        revocation_options=RevocationOptions(enabled=True))
# 3) wrapper adding iss to /authorize error redirects (G5)
# 4) GET/POST /oauth/consent
# 5) LAST:
app.mount("/", mcp_app)
```
Built from [PY-ASGI][PY-SRC][PY-AUTH]; untested. `auth.issuer_url` is passed (not a new `AnyHttpUrl(BASE)`) to avoid an added slash [PY-MIG]. In-handler identity: `get_access_token().subject` → that user's projects; never take a user id from tool arguments [SPEC-TOOLS].

Consent rules (judgement unless cited): no session → log in, then return to a same-origin `next` only; session cookie must be `SameSite=Lax` (a `Strict` cookie is not sent when the browser arrives from claude.ai); CSRF token on POST; no silent auto-approve for dynamically registered or CIMD clients; extra warning for loopback-only clients [SPEC-SEC]; deny → `error=access_denied&state&iss`. Open self-registration plus a public URL means anyone can create an account and connect: decide whether that is intended.

Build order: (1) Host allowlist + 401 + PRM; (2) DCR + PKCE + consent (covers every client in §2); (3) rotation/revocation; (4) CIMD; (5) tool pruning, then `search`/`fetch` if ChatGPT company knowledge is wanted.

## 12. Sources (accessed 2026-12-22)
**MCP specification** (all paths under https://modelcontextprotocol.io/specification/2026-07-28/)
- [SPEC-CHG] changelog · [SPEC-AUTH] basic/authorization · [SPEC-DISC] basic/authorization/authorization-server-discovery · [SPEC-REG] basic/authorization/client-registration · [SPEC-SEC] basic/authorization/security-considerations · [SPEC-HTTP] basic/transports/streamable-http · [SPEC-VER] basic/versioning · [SPEC-DISCOVER] server/discover · [SPEC-TOOLS] server/tools
- [INSP] https://modelcontextprotocol.io/docs/tools/inspector

**Python SDK** (base `https://github.com/modelcontextprotocol/python-sdk/blob/main/`)
- [PY-SRC] src/mcp/server/auth/ (provider.py, routes.py, settings.py, handlers/, middleware/), server/transport_security.py, server/lowlevel/server.py, server/mcpserver/server.py, shared/auth.py
- [PY-AUTH] docs/run/authorization.md · [PY-ASGI] docs/run/asgi.md · [PY-DEPLOY] docs/run/deploy.md · [PY-LEG] docs/run/legacy-clients.md · [PY-MIG] docs/migration.md · [PY-ERR] docs/servers/handling-errors.md · [PY-TOOLS] docs/servers/tools.md · [PY-SO] docs/servers/structured-output.md
- [PY-V1] https://github.com/modelcontextprotocol/python-sdk/tree/v1.x (fastmcp/server.py, auth/routes.py) · [PY-REL] https://github.com/modelcontextprotocol/python-sdk/releases

**Anthropic**
- [A-AUTH] https://claude.com/docs/connectors/building/authentication · [A-BUILD] https://claude.com/docs/connectors/building/index · [A-TS] https://claude.com/docs/connectors/building/troubleshooting · [A-TEST] https://claude.com/docs/connectors/building/testing · [A-LAZY] https://claude.com/docs/connectors/building/lazy-authentication · [A-ELIC] https://claude.com/docs/connectors/building/elicitation · [A-REV] https://claude.com/docs/connectors/building/review-criteria · [A-ADD] https://claude.com/docs/connectors/custom/add-unlisted
- [CC] https://code.claude.com/docs/en/mcp
- [A-IP] https://platform.claude.com/docs/en/api/ip-addresses
- [ANTH-ENG] https://www.anthropic.com/engineering/writing-tools-for-agents (2025-09-11)
- [CIMD-CL] https://claude.ai/oauth/mcp-oauth-client-metadata · [CIMD-CC] https://claude.ai/oauth/claude-code-client-metadata

**OpenAI**
- [O-AUTH] https://developers.openai.com/plugins/build/auth · [O-PL] https://developers.openai.com/plugins/build/mcp-server · [O-CONN] https://developers.openai.com/plugins/deploy/connect-chatgpt · [O-TS] https://developers.openai.com/plugins/deploy/troubleshooting · [O-REV] https://developers.openai.com/plugins/deploy/app-review · [O-PLAN] https://developers.openai.com/plugins/plan/tools
- [O-MCP] https://developers.openai.com/api/docs/mcp · [O-DEV] https://developers.openai.com/api/docs/guides/developer-mode · [O-IP] https://developers.openai.com/api/docs/guides/ip-addresses
- [CODEX] https://learn.chatgpt.com/docs/extend/mcp · [CIMD-OA] https://chatgpt.com/oauth/client.json
- [O-FORUM] **UNVERIFIED** https://community.openai.com/t/handling-long-running-tasks-in-chatgpt-apps/1369488 (third-party developer's forum post recommending polling for 60 s+ operations; not an official limit)

**Other clients**
- [CURSOR] https://cursor.com/docs/mcp · [VSC] https://github.com/microsoft/vscode-docs/blob/main/docs/agent-customization/mcp-servers.md · [VSC-EXT] https://code.visualstudio.com/api/extension-guides/ai/mcp · [VSC-TOOLS] https://code.visualstudio.com/docs/agents/agent-tools · [CIMD-VS] https://vscode.dev/oauth/client-metadata.json
- [GEM] https://github.com/google-gemini/gemini-cli/blob/main/docs/tools/mcp-server.md · [GEM-README] https://github.com/google-gemini/gemini-cli/blob/main/README.md · [AGY] https://antigravity.google/docs/mcp

**Tailscale**
- [TS-F] https://tailscale.com/docs/features/tailscale-funnel (page says validated 2026-01-20) · [TS-CLI] https://tailscale.com/docs/reference/tailscale-cli/funnel · [TS-SRC] https://github.com/tailscale/tailscale/blob/main/ipn/ipnlocal/serve.go
- [TS-ISS] **[community]** https://github.com/anthropics/claude-ai-mcp/issues/ 864, 865, 953, 1129, 1146

**RFCs** (DOI verified in Crossref)
- [RFC6749] OAuth 2.0, Hardt ed., 2012, https://doi.org/10.17487/RFC6749
- [RFC6750] Jones & Hardt, 2012, https://doi.org/10.17487/RFC6750
- [RFC7009] Token Revocation, 2013, https://doi.org/10.17487/RFC7009
- [RFC7591] Dynamic Client Registration, 2015, https://doi.org/10.17487/RFC7591
- [RFC7636] PKCE, 2015, https://doi.org/10.17487/RFC7636
- [RFC8252] OAuth for Native Apps, 2017, https://doi.org/10.17487/RFC8252
- [RFC8414] AS Metadata, 2018, https://doi.org/10.17487/RFC8414
- [RFC8707] Resource Indicators, 2020, https://doi.org/10.17487/RFC8707
- [RFC9207] Issuer Identification, 2022, https://doi.org/10.17487/RFC9207
- [RFC9728] Protected Resource Metadata, 2025, https://doi.org/10.17487/RFC9728
