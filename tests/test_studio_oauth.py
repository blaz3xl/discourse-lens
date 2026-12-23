import asyncio
import base64
import hashlib
import json
import re
import secrets
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import Response
from mcp.server import MCPServer

from discourselens.locales import catalog, languages
from discourselens.studio import mcp_http, oauth
from discourselens.web import create_app

ORIGIN = "https://research.example.test"
SECOND_ORIGIN = "https://second.example.test"
CLAUDE_CALLBACK = "https://claude.ai/api/mcp/auth_callback"
PASSWORD = "una contraseña larga"
VERIFIER = "v" * 64
CHALLENGE = (
    base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).decode().rstrip("=")
)


def _fake_server(
    project_root: Callable[[], Path], *, read_only: Callable[[], bool], language: str, **options
):
    """A fixed tool set, so these tests do not depend on the research tools."""
    server = MCPServer("test", **options)

    @server.tool()
    def spoken() -> dict[str, object]:
        return {"language": language}

    @server.tool()
    def whereami() -> dict[str, object]:
        return {"workspace": project_root().name, "read_only": read_only()}

    @server.tool()
    async def whereami_after_a_pause() -> dict[str, object]:
        await asyncio.sleep(0.05)
        return {"workspace": project_root().name, "read_only": read_only()}

    return server


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setenv("DISCOURSELENS_WEB_AUTH_MODE", "password")
    monkeypatch.setenv("DISCOURSELENS_WEB_SESSION_SECRET", secrets.token_urlsafe(40))
    monkeypatch.setenv("DISCOURSELENS_WEB_PUBLIC_ORIGIN", f"{ORIGIN},{SECOND_ORIGIN}")
    monkeypatch.delenv("DISCOURSELENS_WEB_COOKIE_SECURE", raising=False)
    monkeypatch.delenv("DISCOURSELENS_WEB_ALLOW_REGISTRATION", raising=False)
    monkeypatch.setattr(mcp_http, "build_server", _fake_server)
    return create_app(tmp_path / "project")


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as test_client:
        for name in ("ana", "berta"):
            app.state.account_store.create_user(
                email=f"{name}@example.test", name=name.title(), password=PASSWORD
            )
        yield test_client


def _user(app: FastAPI, name: str) -> dict[str, str]:
    return app.state.account_store.authenticate(f"{name}@example.test", PASSWORD, "test").user


def _advance(app: FastAPI, seconds: float) -> None:
    app.state.remote_access.store.clock = lambda: time.time() + seconds


def _register(client: TestClient, **changes: object) -> Response:
    metadata = {
        "client_name": "Claude",
        "redirect_uris": [CLAUDE_CALLBACK],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    return client.post("/register", json=metadata | changes)


def _authorize(client: TestClient, client_id: str, **changes: str | None) -> Response:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": CLAUDE_CALLBACK,
        "state": "opaque state",
        "code_challenge": CHALLENGE,
        "code_challenge_method": "S256",
        "resource": f"{ORIGIN}/mcp",
    } | changes
    return client.get(
        "/authorize", params={name: value for name, value in params.items() if value is not None}
    )


def _hidden(page: str) -> dict[str, str]:
    return dict(re.findall(r'<input type="hidden" name="(\w+)" value="([^"]*)">', page))


def _submit(client: TestClient, page: str, action: str, **fields: str) -> Response:
    address = re.search(r'<form method="post" action="([^"]+)">', page)
    assert address, page
    return client.post(
        address[1],
        data=_hidden(page) | {"action": action} | fields,
        headers={"Origin": str(client.base_url).rstrip("/")},
    )


def _consent(client: TestClient, authorization: Response, name: str = "ana") -> str:
    """Follow the authorization to the consent page, signing in when asked."""
    assert authorization.status_code == 302, authorization.text
    location = authorization.headers["location"]
    assert location.startswith("/oauth/consent?")
    page = client.get(location).text
    if 'value="login"' in page:
        login = _submit(client, page, "login", email=f"{name}@example.test", password=PASSWORD)
        assert login.status_code == 303, login.text
        page = client.get(login.headers["location"]).text
    return page


def _answer(page: Response) -> dict[str, str]:
    """Read the parameters the browser takes back to the client."""
    match = re.search(r'http-equiv="refresh" content="0;url=([^"]+)"', page.text)
    assert match, page.text
    location = match[1].replace("&amp;", "&")
    return {name: values[0] for name, values in parse_qs(urlsplit(location).query).items()}


def _code(client: TestClient, client_id: str, name: str = "ana", *, write: bool = True) -> str:
    page = _consent(client, _authorize(client, client_id), name)
    fields = {"write": "on"} if write else {}
    return _answer(_submit(client, page, "allow", **fields))["code"]


def _exchange(client: TestClient, client_id: str, code: str, **changes: str) -> Response:
    form = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "code_verifier": VERIFIER,
        "redirect_uri": CLAUDE_CALLBACK,
        "resource": f"{ORIGIN}/mcp",
    }
    return client.post("/token", data=form | changes)


def _refresh(client: TestClient, client_id: str, token: str, **changes: str) -> Response:
    form = {"grant_type": "refresh_token", "client_id": client_id, "refresh_token": token}
    return client.post("/token", data=form | changes)


def _connect(client: TestClient, name: str = "ana", *, write: bool = True) -> tuple[str, dict]:
    client_id = _register(client).json()["client_id"]
    response = _exchange(client, client_id, _code(client, client_id, name, write=write))
    assert response.status_code == 200, response.text
    return client_id, response.json()


def _call(
    client: TestClient, token: str | None, tool: str = "whereami", path: str = "/mcp", **headers: str
) -> Response:
    return client.post(
        path,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": {}},
        },
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-11-25",
            **({"Authorization": f"Bearer {token}"} if token else {}),
            **headers,
        },
    )


def _result(response: Response) -> dict:
    assert response.status_code == 200, response.text
    text = response.text
    if response.headers["content-type"].startswith("text/event-stream"):
        text = next(line[6:] for line in text.splitlines() if line.startswith("data: {"))
    return json.loads(text)["result"]


def _tool(client: TestClient, token: str, tool: str = "whereami") -> dict:
    return _result(_call(client, token, tool))["structuredContent"]


# Discovery


def test_metadata_describes_each_configured_origin_as_its_own_issuer(client: TestClient):
    for origin in (ORIGIN, SECOND_ORIGIN, "http://127.0.0.1:8000", "http://localhost:9123"):
        host = {"Host": urlsplit(origin).netloc}
        for path in ("", "/mcp"):
            resource = client.get(f"/.well-known/oauth-protected-resource{path}", headers=host)
            assert resource.json()["resource"] == f"{origin}/mcp"
            assert resource.json()["authorization_servers"] == [origin]
            server = client.get(
                f"/.well-known/oauth-authorization-server{path}", headers=host
            ).json()
            assert server["issuer"] == origin
            assert server["token_endpoint"] == f"{origin}/token"
    assert server["code_challenge_methods_supported"] == ["S256"]
    assert "none" in server["token_endpoint_auth_methods_supported"]
    assert server["client_id_metadata_document_supported"] is True
    assert server["authorization_response_iss_parameter_supported"] is True


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/.well-known/oauth-protected-resource/mcp"),
        ("GET", "/.well-known/oauth-authorization-server"),
        ("GET", "/authorize"),
        ("GET", "/oauth/consent"),
        ("POST", "/oauth/consent"),
        ("POST", "/register"),
        ("POST", "/token"),
        ("POST", "/revoke"),
        ("POST", "/mcp"),
    ],
)
def test_unknown_hosts_are_misdirected(client: TestClient, method: str, path: str):
    for host in ("evil.example", "research.example.test.evil.example", "127.0.0.1.evil.example"):
        assert client.request(method, path, headers={"Host": host}).status_code == 421


def test_a_missing_or_unknown_token_gets_a_challenge_that_leads_to_the_metadata(
    client: TestClient,
):
    anonymous = _call(client, None)
    assert anonymous.status_code == 401
    challenge = anonymous.headers["www-authenticate"]
    assert f'resource_metadata="{ORIGIN}/.well-known/oauth-protected-resource/mcp"' in challenge
    assert 'scope="discourselens:read discourselens:write"' in challenge
    assert "error=" not in challenge
    rejected = _call(client, "dl_at_unknown")
    assert rejected.status_code == 401
    assert 'error="invalid_token"' in rejected.headers["www-authenticate"]


def test_the_final_slash_is_served_without_a_redirect(client: TestClient):
    _, tokens = _connect(client)
    anonymous = _call(client, None, path="/mcp/")
    assert anonymous.status_code == 401
    match = re.search(r'resource_metadata="([^"]+)"', anonymous.headers["www-authenticate"])
    assert match
    assert client.get(match[1]).json()["resource"] == f"{ORIGIN}/mcp/"
    assert _call(client, tokens["access_token"], path="/mcp/").status_code == 200


# Registration


@pytest.mark.parametrize(
    "redirect_uris",
    [
        [CLAUDE_CALLBACK],
        ["https://www.cursor.com/agents/mcp/oauth/callback", "http://localhost:8787/callback"],
        ["http://127.0.0.1:33418/", "https://vscode.dev/redirect"],
        ["http://[::1]:5000/callback"],
    ],
)
def test_known_clients_can_register(client: TestClient, redirect_uris: list[str]):
    response = _register(client, redirect_uris=redirect_uris)
    assert response.status_code == 201
    assert response.json()["redirect_uris"] == redirect_uris
    assert "client_secret" not in response.json()


@pytest.mark.parametrize(
    "uri",
    [
        "http://example.test/callback",
        "cursor://anysphere.cursor-mcp/oauth/callback",
        "javascript:alert(1)",
        "https://example.test/callback#fragment",
        "https://user:secret@example.test/callback",
        "http://localhost:1234@evil.example/callback",
        "http://localhost.evil.example/callback",
        "https://claude.ai\\@evil.example/",
        "https://claude.ai/\ncallback",
        7,
    ],
)
def test_other_redirect_uris_are_refused(client: TestClient, uri: object):
    response = _register(client, redirect_uris=[CLAUDE_CALLBACK, uri])
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_redirect_uri"


def test_registration_refuses_metadata_it_cannot_serve(client: TestClient):
    for change in (
        {"token_endpoint_auth_method": "private_key_jwt"},
        {"grant_types": ["client_credentials"]},
        {"response_types": ["token"]},
    ):
        response = _register(client, **change)
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_client_metadata"
    assert client.post("/register", content=b"[" * 2000).status_code == 400
    assert client.post("/register", content=b"x" * 70_000).status_code == 413


def test_registration_and_token_requests_are_rate_limited(client: TestClient):
    assert {_register(client).status_code for _ in range(20)} == {201}
    limited = _register(client)
    assert limited.status_code == 429
    assert "retry-after" in limited.headers
    assert {_refresh(client, "x", "y").status_code for _ in range(120)} == {401}
    assert _refresh(client, "x", "y").status_code == 429


def test_a_confidential_client_must_present_its_secret(client: TestClient):
    registration = _register(client, token_endpoint_auth_method="client_secret_post").json()
    client_id, secret = registration["client_id"], registration["client_secret"]
    code = _code(client, client_id)
    refused = _exchange(client, client_id, code)
    assert (refused.status_code, refused.json()["error"]) == (401, "invalid_client")
    assert _exchange(client, client_id, code, client_secret="wrong").status_code == 401
    assert _exchange(client, client_id, code, client_secret=secret).status_code == 200


# Authorization requests


def test_unknown_clients_and_redirects_get_a_page_and_never_a_redirect(client: TestClient):
    client_id = _register(client).json()["client_id"]
    for response in (
        _authorize(client, "unknown"),
        _authorize(client, "https://[/x"),
        _authorize(client, client_id, redirect_uri="https://evil.example/callback"),
        _authorize(client, client_id, redirect_uri=CLAUDE_CALLBACK + "/more"),
        _authorize(client, client_id, redirect_uri="http://127.0.0.1:9/callback"),
    ):
        assert response.status_code == 400
        assert "location" not in response.headers
        assert 'lang="es"' in response.text


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"code_challenge": None}, "invalid_request"),
        ({"code_challenge": "short"}, "invalid_request"),
        ({"code_challenge_method": "plain"}, "invalid_request"),
        ({"code_challenge_method": None}, "invalid_request"),
        ({"response_type": "token"}, "unsupported_response_type"),
        ({"scope": "admin"}, "invalid_scope"),
        ({"resource": "https://evil.example/mcp"}, "invalid_target"),
        ({"resource": f"{SECOND_ORIGIN}/mcp"}, "invalid_target"),
    ],
)
def test_invalid_requests_only_return_to_applications_of_this_computer(
    client: TestClient, changes: dict[str, str | None], error: str
):
    client_id = _register(client).json()["client_id"]
    refused = _authorize(client, client_id, **changes)
    assert refused.status_code == 400
    assert "location" not in refused.headers
    local = "http://127.0.0.1/callback"
    client_id = _register(client, redirect_uris=[local]).json()["client_id"]
    response = _authorize(client, client_id, **({"redirect_uri": local} | changes))
    assert response.status_code == 302
    location = response.headers["location"]
    assert location.startswith(local + "?")
    answer = parse_qs(urlsplit(location).query)
    assert answer["error"] == [error]
    assert answer["state"] == ["opaque state"]
    assert answer["iss"] == [ORIGIN]


def test_a_loopback_redirect_may_use_any_port_but_not_another_path(client: TestClient):
    client_id = _register(client, redirect_uris=["http://127.0.0.1/callback"]).json()["client_id"]
    accepted = _authorize(client, client_id, redirect_uri="http://127.0.0.1:49152/callback")
    page = _consent(client, accepted)
    assert "Una aplicación de este equipo (127.0.0.1)" in page
    for uri in (
        "http://127.0.0.1:49152/other",
        "http://localhost:49152/callback",
        "https://127.0.0.1:49152/callback",
    ):
        assert _authorize(client, client_id, redirect_uri=uri).status_code == 400


# Consent


def test_consent_names_the_client_the_destination_and_the_account(client: TestClient):
    registration = _register(client, client_name="<b>Claude</b>\u202e")
    authorization = _authorize(client, registration.json()["client_id"])
    login = client.get(authorization.headers["location"])
    assert "ana@example.test" not in login.text
    page = _consent(client, authorization)
    assert "¿Permitir el acceso de &lt;b&gt;Claude&lt;/b&gt;?" in page
    assert "claude.ai" in page
    assert "ana@example.test" in page
    assert "Permitir</button>" in page and "Cancelar</button>" in page
    headers = client.get(authorization.headers["location"]).headers
    assert headers["x-frame-options"] == "DENY"
    assert headers["cache-control"] == "no-store"
    assert "default-src 'none'" in headers["content-security-policy"]
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert "form-action 'self'" in headers["content-security-policy"]


def test_consent_requires_the_csrf_token_and_the_same_origin(client: TestClient):
    client_id = _register(client).json()["client_id"]
    page = _consent(client, _authorize(client, client_id))
    fields = _hidden(page) | {"action": "allow", "write": "on"}
    same_origin = {"Origin": ORIGIN}
    forged = client.post("/oauth/consent", data=fields | {"csrf": "0" * 64}, headers=same_origin)
    assert forged.status_code == 403
    for origin in ("https://evil.example", "null", SECOND_ORIGIN):
        response = client.post("/oauth/consent", data=fields, headers={"Origin": origin})
        assert response.status_code == 403
    assert client.post("/oauth/consent", data=fields).status_code == 403
    cookies = dict(client.cookies)
    client.cookies.clear()
    assert client.post("/oauth/consent", data=fields, headers=same_origin).status_code == 403
    client.cookies.update(cookies)
    assert client.post("/oauth/consent", data=fields, headers=same_origin).status_code == 200


def test_one_consent_gives_one_code(client: TestClient):
    client_id = _register(client).json()["client_id"]
    page = _consent(client, _authorize(client, client_id))
    first = _answer(_submit(client, page, "allow", write="on"))
    assert first["state"] == "opaque state"
    assert first["iss"] == ORIGIN
    assert _submit(client, page, "allow", write="on").status_code == 400


def test_cancelling_tells_the_client_and_ends_the_request(client: TestClient):
    client_id = _register(client).json()["client_id"]
    page = _consent(client, _authorize(client, client_id))
    answer = _answer(_submit(client, page, "deny"))
    assert answer == {"error": "access_denied", "state": "opaque state", "iss": ORIGIN}
    assert _submit(client, page, "allow").status_code == 400


def test_the_login_form_uses_the_account_rate_limit(client: TestClient):
    client_id = _register(client).json()["client_id"]
    page = client.get(_authorize(client, client_id).headers["location"]).text
    wrong = {"email": "ana@example.test", "password": "incorrecta"}
    statuses = [_submit(client, page, "login", **wrong).status_code for _ in range(5)]
    assert statuses == [401, 401, 401, 401, 429]
    right = _submit(client, page, "login", email="ana@example.test", password=PASSWORD)
    assert right.status_code == 429
    assert "Espera 15 minutos" in right.text


def test_consent_cannot_be_given_without_a_session(client: TestClient):
    client_id = _register(client).json()["client_id"]
    page = client.get(_authorize(client, client_id).headers["location"]).text
    response = _submit(client, page, "allow", write="on")
    assert 'value="login"' in response.text
    assert "http-equiv" not in response.text


# Languages


def test_every_language_has_the_same_connection_texts():
    assert {"es", "en"} <= set(languages())

    def shape(language: str) -> dict[str, set[str]]:
        texts = catalog(language, "connect")
        return {key: set(re.findall(r"\{(\w+)\}", text)) for key, text in texts.items()}

    for language in languages():
        assert shape(language) == shape("es")
        assert all(catalog(language, "connect").values())


@pytest.mark.parametrize("language", ["es", "en"])
def test_the_whole_consent_is_shown_in_one_language(client: TestClient, language: str):
    texts = catalog(language, "connect")
    client.headers["Accept-Language"] = {"es": "es-ES,es;q=0.9", "en": "fr-FR,en-GB;q=0.8"}[language]
    client_id = _register(client, client_name="").json()["client_id"]
    authorization = _authorize(client, client_id)
    login = client.get(authorization.headers["location"]).text
    failed = _submit(client, login, "login", email="ana@example.test", password="mal").text
    page = _consent(client, authorization)
    accepted = _submit(client, page, "allow", write="on").text
    expired = _submit(client, page, "allow").text
    for rendered, keys in (
        (login, ("login_heading", "login_email", "login_password", "register_link", "cancel")),
        (failed, ("login_failed",)),
        (page, ("permission_read", "permission_write", "consent_privacy", "allow", "cancel")),
        (accepted, ("done_allowed", "done_continue")),
        (expired, ("error_title", "error_expired", "error_next")),
    ):
        assert f'<html lang="{language}">' in rendered
        for key in keys:
            assert texts[key] in rendered
    assert texts["unnamed_client"] in page


def test_the_page_address_and_the_app_cookie_choose_the_language(client: TestClient):
    client_id = _register(client).json()["client_id"]
    address = _authorize(client, client_id).headers["location"]
    english = {"Accept-Language": "en"}
    assert '<html lang="es">' in client.get(address).text
    assert '<html lang="es">' in client.get(address, headers={"Accept-Language": "ja"}).text
    assert '<html lang="en">' in client.get(address, headers=english).text
    client.cookies.set("dl_lang", "es")
    page = client.get(address, headers=english).text
    assert '<html lang="es">' in page
    switch = re.search(r'<a href="([^"]+)" lang="en" hreflang="en">English</a>', page)
    assert switch
    switched = client.get(switch[1].replace("&amp;", "&")).text
    assert '<html lang="en">' in switched
    login = _submit(client, switched, "login", email="ana@example.test", password=PASSWORD)
    consent = client.get(login.headers["location"]).text
    assert "Allow access for Claude?" in consent
    assert '<html lang="en">' in _submit(client, consent, "deny").text


def test_the_assistant_gets_the_tools_in_the_language_of_the_person(client: TestClient):
    _, spanish = _connect(client)
    assert _tool(client, spanish["access_token"], "spoken") == {"language": "es"}
    client.cookies.set("dl_lang", "en")
    _, english = _connect(client, "ana")
    assert _tool(client, english["access_token"], "spoken") == {"language": "en"}
    created = client.post(
        "/api/connections/tokens?lang=es", json={"label": "Codex"}, headers={"Origin": ORIGIN}
    )
    assert _tool(client, created.json()["token"], "spoken") == {"language": "es"}


def test_connection_errors_follow_the_language_of_the_app(client: TestClient):
    _connect(client)
    for language in ("es", "en"):
        texts = catalog(language, "connect")
        client.cookies.set("dl_lang", language)
        missing = client.delete("/api/connections/apps/none", headers={"Origin": ORIGIN})
        assert missing.json()["detail"] == texts["app_missing"]
        invalid = client.post("/api/connections/tokens", json={}, headers={"Origin": ORIGIN})
        assert invalid.json()["detail"] == texts["token_label_invalid"]
        assert client.get("/api/connectors/status").json()["message"] == texts["status_public"]


# Codes


def test_a_code_needs_its_verifier_redirect_resource_and_client(client: TestClient):
    client_id = _register(client).json()["client_id"]
    other_client = _register(client).json()["client_id"]
    code = _code(client, client_id)
    for changes, error in (
        ({"code_verifier": "w" * 64}, "invalid_grant"),
        ({"redirect_uri": "https://claude.ai/other"}, "invalid_grant"),
        ({"resource": "https://evil.example/mcp"}, "invalid_target"),
    ):
        response = _exchange(client, client_id, code, **changes)
        assert (response.status_code, response.json()["error"]) == (400, error)
        assert response.headers["cache-control"] == "no-store"
    assert _exchange(client, other_client, code).json()["error"] == "invalid_grant"
    assert _exchange(client, client_id, code).status_code == 200


def test_a_replayed_code_revokes_the_tokens_it_produced(client: TestClient):
    client_id = _register(client).json()["client_id"]
    code = _code(client, client_id)
    tokens = _exchange(client, client_id, code).json()
    assert _call(client, tokens["access_token"]).status_code == 200
    replay = _exchange(client, client_id, code)
    assert (replay.status_code, replay.json()["error"]) == (400, "invalid_grant")
    assert _call(client, tokens["access_token"]).status_code == 401
    assert _refresh(client, client_id, tokens["refresh_token"]).status_code == 400


def test_a_code_expires_after_a_minute(app: FastAPI, client: TestClient):
    client_id = _register(client).json()["client_id"]
    code = _code(client, client_id)
    _advance(app, 61)
    assert _exchange(client, client_id, code).json()["error"] == "invalid_grant"


def test_the_token_endpoint_accepts_only_unambiguous_forms(client: TestClient):
    assert client.post("/token", json={"grant_type": "refresh_token"}).status_code == 400
    repeated = client.post(
        "/token",
        content="grant_type=refresh_token&client_id=a&client_id=b",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert repeated.json()["error"] == "invalid_request"
    client_id = _register(client).json()["client_id"]
    unsupported = client.post("/token", data={"grant_type": "password", "client_id": client_id})
    assert unsupported.json()["error"] == "unsupported_grant_type"


# Access and refresh tokens


def test_access_tokens_last_an_hour_and_refresh_tokens_slide(app: FastAPI, client: TestClient):
    client_id, tokens = _connect(client)
    assert tokens["expires_in"] == 3600
    _advance(app, 3601)
    assert _call(client, tokens["access_token"]).status_code == 401
    day = 24 * 60 * 60
    for moment in (25 * day, 50 * day):
        _advance(app, moment)
        response = _refresh(client, client_id, tokens["refresh_token"])
        assert response.status_code == 200, response.text
        assert response.json()["refresh_token"] != tokens["refresh_token"]
        tokens = response.json()
    assert _call(client, tokens["access_token"]).status_code == 200
    _advance(app, 81 * day)
    assert _refresh(client, client_id, tokens["refresh_token"]).status_code == 400


def test_a_refresh_can_be_retried_briefly_but_not_reused_later(app: FastAPI, client: TestClient):
    client_id, first = _connect(client)
    second = _refresh(client, client_id, first["refresh_token"]).json()
    _advance(app, 10)
    retried = _refresh(client, client_id, first["refresh_token"])
    assert retried.status_code == 200
    assert _call(client, second["access_token"]).status_code == 200
    _advance(app, 40)
    reused = _refresh(client, client_id, first["refresh_token"])
    assert (reused.status_code, reused.json()["error"]) == (400, "invalid_grant")
    for survivor in (second, retried.json()):
        assert _call(client, survivor["access_token"]).status_code == 401
        assert _refresh(client, client_id, survivor["refresh_token"]).status_code == 400


def test_the_retry_grace_ends_once_the_new_token_has_been_used(client: TestClient):
    client_id, first = _connect(client)
    second = _refresh(client, client_id, first["refresh_token"]).json()
    third = _refresh(client, client_id, second["refresh_token"]).json()
    assert _refresh(client, client_id, first["refresh_token"]).status_code == 400
    assert _call(client, third["access_token"]).status_code == 401


def test_refreshing_never_widens_the_grant(client: TestClient):
    client_id, tokens = _connect(client, write=False)
    assert tokens["scope"] == "discourselens:read"
    other_client = _register(client).json()["client_id"]
    assert _refresh(client, other_client, tokens["refresh_token"]).status_code == 400
    foreign = _refresh(
        client, client_id, tokens["refresh_token"], resource="https://evil.example/mcp"
    )
    assert foreign.json()["error"] == "invalid_target"
    wider = _refresh(
        client,
        client_id,
        tokens["refresh_token"],
        scope="discourselens:read discourselens:write",
        resource=f"{ORIGIN}/mcp",
    ).json()
    assert wider["scope"] == "discourselens:read"
    assert _tool(client, wider["access_token"])["read_only"] is True


def test_a_token_works_only_at_the_origin_it_was_issued_for(client: TestClient):
    _, tokens = _connect(client)
    assert _call(client, tokens["access_token"]).status_code == 200
    for host in ("second.example.test", "127.0.0.1:8000"):
        assert _call(client, tokens["access_token"], Host=host).status_code == 401


def test_revoking_either_token_ends_the_connection(client: TestClient):
    for kind in ("access_token", "refresh_token"):
        client_id, tokens = _connect(client)
        stranger = _register(client).json()["client_id"]
        for caller, status in ((stranger, 200), (client_id, 401)):
            revoked = client.post("/revoke", data={"client_id": caller, "token": tokens[kind]})
            assert revoked.status_code == 200
            assert _call(client, tokens["access_token"]).status_code == status
        assert _refresh(client, client_id, tokens["refresh_token"]).status_code == 400
        unknown = client.post("/revoke", data={"client_id": client_id, "token": "unknown"})
        assert unknown.status_code == 200


def test_secrets_are_stored_only_as_digests(app: FastAPI, client: TestClient):
    client_id = _register(client).json()["client_id"]
    code = _code(client, client_id)
    tokens = _exchange(client, client_id, code).json()
    personal = client.post(
        "/api/connections/tokens", json={"label": "Codex"}, headers={"Origin": ORIGIN}
    ).json()["token"]
    with closing(app.state.account_store.connection()) as db:
        stored = "\n".join(db.iterdump())
    assert hashlib.sha256(personal.encode()).hexdigest() in stored
    for secret in (code, tokens["access_token"], tokens["refresh_token"], personal):
        assert secret not in stored


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE web_users SET password_hash = 'changed' WHERE user_id = ?",
        "UPDATE web_users SET is_active = 0 WHERE user_id = ?",
        "DELETE FROM web_users WHERE user_id = ?",
    ],
)
def test_changing_the_password_or_removing_the_account_revokes_everything(
    app: FastAPI, client: TestClient, statement: str
):
    client_id, tokens = _connect(client)
    personal = client.post(
        "/api/connections/tokens", json={"label": "Codex"}, headers={"Origin": ORIGIN}
    ).json()["token"]
    pending_code = _code(client, client_id)
    client.cookies.clear()
    _, berta = _connect(client, "berta")
    ana = _user(app, "ana")["user_id"]
    with closing(app.state.account_store.connection()) as db:
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute(statement, (ana,))
        remaining = db.execute(
            "SELECT COUNT(*) FROM oauth_tokens t JOIN oauth_grants g USING (grant_id) "
            "WHERE g.user_id = ?",
            (ana,),
        ).fetchone()[0]
    assert remaining == 0
    assert _call(client, tokens["access_token"]).status_code == 401
    assert _call(client, personal).status_code == 401
    assert _refresh(client, client_id, tokens["refresh_token"]).status_code == 400
    assert _exchange(client, client_id, pending_code).status_code == 400
    assert _call(client, berta["access_token"]).status_code == 200


# The MCP endpoint


def test_two_accounts_reach_only_their_own_workspace(app: FastAPI, client: TestClient):
    _, ana = _connect(client, "ana")
    client.cookies.clear()
    _, berta = _connect(client, "berta")
    ana_workspace = _user(app, "ana")["workspace_id"]
    berta_workspace = _user(app, "berta")["workspace_id"]
    assert ana_workspace != berta_workspace
    assert _tool(client, ana["access_token"])["workspace"] == ana_workspace
    assert _tool(client, berta["access_token"])["workspace"] == berta_workspace
    connections = client.get("/api/connections").json()["apps"]
    assert len(connections) == 1
    client.cookies.clear()
    _connect(client, "ana")
    foreign = client.delete(
        f"/api/connections/apps/{connections[0]['id']}", headers={"Origin": ORIGIN}
    )
    assert foreign.status_code == 404
    assert _call(client, berta["access_token"]).status_code == 200


def test_simultaneous_calls_keep_their_own_identity(app: FastAPI, client: TestClient):
    from concurrent.futures import ThreadPoolExecutor

    tokens = {}
    for name in ("ana", "berta"):
        client.cookies.clear()
        tokens[name] = _connect(client, name)[1]["access_token"]
    names = ["ana", "berta"] * 6
    with ThreadPoolExecutor(len(names)) as pool:
        results = list(
            pool.map(lambda name: _tool(client, tokens[name], "whereami_after_a_pause"), names)
        )
    assert [result["workspace"] for result in results] == [
        _user(app, name)["workspace_id"] for name in names
    ]


def test_both_protocol_eras_are_served(client: TestClient):
    _, tokens = _connect(client)
    headers = {
        "Authorization": f"Bearer {tokens['access_token']}",
        "Accept": "application/json, text/event-stream",
    }
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    legacy = client.post("/mcp", json=initialize, headers=headers)
    assert _result(legacy)["protocolVersion"] == "2025-11-25"
    assert "mcp-session-id" not in legacy.headers
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    discover = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "server/discover",
        "params": {"_meta": meta},
    }
    modern = client.post(
        "/mcp",
        json=discover,
        headers=headers
        | {"MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "server/discover"},
    )
    assert "2026-07-28" in _result(modern)["supportedVersions"]


def test_event_streams_are_not_compressed(client: TestClient):
    _, tokens = _connect(client)
    response = _call(client, tokens["access_token"], **{"Accept-Encoding": "gzip"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "content-encoding" not in response.headers


def test_forged_hosts_and_origins_are_refused(client: TestClient):
    _, tokens = _connect(client)
    token = tokens["access_token"]
    assert _call(client, token, Host="evil.example").status_code == 421
    assert _call(client, token, Origin="https://evil.example").status_code == 403
    assert _call(client, token, Origin="null").status_code == 403
    for origin in (ORIGIN, "https://claude.ai", "https://chatgpt.com", "http://localhost:6274"):
        assert _call(client, token, Origin=origin).status_code == 200


def test_only_post_is_offered(client: TestClient):
    _, tokens = _connect(client)
    headers = {
        "Authorization": f"Bearer {tokens['access_token']}",
        "Accept": "text/event-stream",
    }
    for method in ("GET", "DELETE"):
        response = client.request(method, "/mcp", headers=headers)
        assert (response.status_code, response.headers["allow"]) == (405, "POST")


def test_cookies_and_bearer_tokens_are_not_interchangeable(client: TestClient):
    _, tokens = _connect(client)
    assert client.get("/api/frameworks").status_code == 200
    assert _call(client, None, Origin=ORIGIN).status_code == 401
    query = client.post(f"/mcp?access_token={tokens['access_token']}", json={})
    assert query.status_code == 401
    client.cookies.clear()
    bearer = {"Authorization": f"Bearer {tokens['access_token']}"}
    assert client.get("/api/frameworks", headers=bearer).status_code == 401


def test_connections_survive_a_restart(app: FastAPI, client: TestClient, tmp_path: Path):
    client_id, tokens = _connect(client)
    restarted = create_app(tmp_path / "project")
    with TestClient(restarted, base_url=ORIGIN) as second:
        workspace = _tool(second, tokens["access_token"])["workspace"]
        assert workspace == _user(app, "ana")["workspace_id"]
        assert _refresh(second, client_id, tokens["refresh_token"]).status_code == 200


def test_a_caller_who_never_opened_the_web_gets_a_new_workspace(app: FastAPI, client: TestClient):
    workspace = app.state.project_root / "tenants" / _user(app, "ana")["workspace_id"]
    assert not workspace.exists()
    _, tokens = _connect(client)
    _tool(client, tokens["access_token"])
    assert (workspace / ".discourselens" / "project.sqlite").exists()


# Client ID Metadata Documents


@pytest.mark.parametrize(
    "client_id",
    [
        "https://127.0.0.1/client.json",
        "https://10.0.0.8/client.json",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/client.json",
        "https://metadata.example/client.json",
        "https://user:secret@example.com/client.json",
        "https://example.com:8443/client.json",
        "https://example.com/",
        "https://example.com/a/../client.json",
    ],
)
def test_client_documents_are_never_fetched_from_private_addresses(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, client_id: str
):
    resolve = socket.getaddrinfo

    def private_answer(host, *args, **kwargs):
        return resolve("192.168.1.10" if host == "metadata.example" else host, *args, **kwargs)

    async def unexpected(*_args, **_kwargs):
        raise AssertionError("the server opened a connection")

    monkeypatch.setattr(socket, "getaddrinfo", private_answer)
    monkeypatch.setattr(oauth, "_connect_pinned", unexpected)
    response = _authorize(client, client_id)
    assert response.status_code == 400
    assert "location" not in response.headers


def _serve_document(monkeypatch: pytest.MonkeyPatch, document: object) -> list[str]:
    fetched: list[str] = []

    async def fetch(url: str) -> bytes:
        fetched.append(url)
        return json.dumps(document).encode()

    monkeypatch.setattr(oauth, "_fetch_document", fetch)
    return fetched


def test_a_client_document_connects_on_any_loopback_port(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    url = "https://claude.ai/oauth/claude-code-client-metadata"
    fetched = _serve_document(
        monkeypatch,
        {
            "client_id": url,
            "client_name": "Claude Code",
            "redirect_uris": ["http://localhost/callback", "http://127.0.0.1/callback"],
            "token_endpoint_auth_method": "private_key_jwt",
        },
    )
    redirect_uri = "http://localhost:51234/callback"
    page = _consent(client, _authorize(client, url, redirect_uri=redirect_uri))
    assert "Publicada en claude.ai" in page
    code = _answer(_submit(client, page, "allow", write="on"))["code"]
    tokens = _exchange(client, url, code, redirect_uri=redirect_uri)
    assert tokens.status_code == 200, tokens.text
    assert _call(client, tokens.json()["access_token"]).status_code == 200
    assert _refresh(client, url, tokens.json()["refresh_token"]).status_code == 200
    assert _authorize(client, url, redirect_uri=redirect_uri).status_code == 302
    assert fetched == [url]


@pytest.mark.parametrize(
    "change",
    [
        {"client_id": "https://claude.ai/oauth/other"},
        {"client_name": ""},
        {"redirect_uris": ["http://evil.example/callback"]},
        {"client_secret": "secret"},
    ],
)
def test_client_documents_must_describe_themselves(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
):
    url = "https://claude.ai/oauth/client"
    document = {"client_id": url, "client_name": "Claude", "redirect_uris": [CLAUDE_CALLBACK]}
    _serve_document(monkeypatch, document | change)
    assert _authorize(client, url).status_code == 400


# Connections API


def test_connections_list_and_revoke_an_application(client: TestClient):
    _, tokens = _connect(client, write=False)
    _tool(client, tokens["access_token"])
    listing = client.get("/api/connections").json()
    assert listing["mcp_urls"] == [f"{ORIGIN}/mcp", f"{SECOND_ORIGIN}/mcp"]
    (connection,) = listing["apps"]
    assert connection["name"] == "Claude"
    assert connection["redirect_host"] == "claude.ai"
    assert connection["scopes"] == ["discourselens:read"]
    assert connection["read_only"] is True
    assert connection["created_at"].endswith("+00:00")
    assert connection["last_used_at"] is not None
    path = f"/api/connections/apps/{connection['id']}"
    assert client.delete(path).status_code == 403
    assert client.delete(path, headers={"Origin": ORIGIN}).status_code == 204
    assert client.delete(path, headers={"Origin": ORIGIN}).status_code == 404
    assert _call(client, tokens["access_token"]).status_code == 401
    assert client.get("/api/connections").json()["apps"] == []


def test_personal_tokens_are_shown_once_and_can_expire_or_be_revoked(
    app: FastAPI, client: TestClient
):
    _connect(client)
    headers = {"Origin": ORIGIN}
    created = client.post(
        "/api/connections/tokens",
        json={"label": "  Codex   en casa ", "expires_in_days": 7},
        headers=headers,
    )
    assert created.status_code == 201
    assert created.headers["cache-control"] == "no-store"
    token = created.json()["token"]
    assert token.startswith("dl_pat_")
    assert created.json()["label"] == "Codex en casa"
    (listed,) = client.get("/api/connections").json()["tokens"]
    assert listed["last_used_at"] is None
    assert token not in json.dumps(listed)
    for host in ("research.example.test", "second.example.test", "localhost:8000"):
        result = _result(_call(client, token, Host=host))["structuredContent"]
        assert result == {"workspace": _user(app, "ana")["workspace_id"], "read_only": False}
    assert client.get("/api/connections").json()["tokens"][0]["last_used_at"] is not None
    _advance(app, 8 * 24 * 60 * 60)
    assert _call(client, token).status_code == 401

    read_only = client.post(
        "/api/connections/tokens", json={"label": "Lectura", "read_only": True}, headers=headers
    ).json()
    assert read_only["expires_at"] is None
    assert _tool(client, read_only["token"])["read_only"] is True
    path = f"/api/connections/tokens/{read_only['id']}"
    assert client.delete(path, headers=headers).status_code == 204
    assert _call(client, read_only["token"]).status_code == 401


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"label": "   "},
        {"label": "x" * 81},
        {"label": "a", "expires_in_days": 0},
        {"label": "a", "expires_in_days": True},
        {"label": "a", "read_only": "no"},
    ],
)
def test_personal_token_requests_are_validated(client: TestClient, payload: dict[str, object]):
    _connect(client)
    response = client.post("/api/connections/tokens", json=payload, headers={"Origin": ORIGIN})
    assert response.status_code == 422


def test_the_connection_api_requires_a_session(client: TestClient):
    assert client.get("/api/connections").status_code == 401
    assert client.post("/api/connections/tokens", json={"label": "a"}).status_code == 401


def test_connector_status_reports_the_built_in_endpoint(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("DISCOURSELENS_MCP_PUBLIC_URL", "https://other.example.test/mcp")
    _connect(client)
    status = client.get("/api/connectors/status").json()
    assert status["mcp_url"] == f"{ORIGIN}/mcp"
    assert status["connector_mode"] == "built-in-oauth"
    assert status["configuration_aligned"] is True
    assert status["tenant_routing_enabled"] is True


# Housekeeping and older deployments


def test_garbage_collection_keeps_clients_that_were_approved(app: FastAPI, client: TestClient):
    unused = _register(client).json()["client_id"]
    client_id, tokens = _connect(client)
    store = app.state.remote_access.store
    _advance(app, 2 * 24 * 60 * 60)
    store.collect_garbage(force=True)
    assert store.client(unused) is None
    assert _refresh(client, client_id, tokens["refresh_token"]).status_code == 200
    _advance(app, 60 * 24 * 60 * 60)
    store.collect_garbage(force=True)
    assert store.client(client_id) is not None
    with closing(app.state.account_store.connection()) as db:
        for table in ("oauth_requests", "oauth_codes", "oauth_tokens", "oauth_grants"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_token_mode_does_not_expose_the_built_in_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("DISCOURSELENS_WEB_AUTH_MODE", raising=False)
    with TestClient(create_app(tmp_path / "shared", "d" * 64)) as client:
        assert client.post("/mcp", json={}).status_code == 404
        assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404
        assert client.get("/authorize").status_code == 404
        headers = {"Authorization": f"Bearer {'d' * 64}"}
        assert client.get("/api/connections", headers=headers).status_code == 404
        assert client.get("/api/frameworks", headers=headers).status_code == 200
