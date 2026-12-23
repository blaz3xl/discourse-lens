"""Remote MCP endpoint of the web app: one URL, each account in its own workspace.

The web process serves /mcp itself. The caller is identified only by a bearer token
from the built-in authorization server or by a personal token, never by the browser
session, and the workspace is resolved from that token alone.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from mcp.server.auth.middleware.auth_context import AuthContextMiddleware, get_access_token
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.authentication import AuthCredentials
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from ..errors import ProjectError
from ..locales import DEFAULT_LANGUAGE, languages
from ..project import Project
from ..web_accounts import WebAccountStore
from .mcp_tools import build_server
from .oauth import (
    MAX_PERSONAL_TOKENS,
    READ_SCOPE,
    RESOURCE_PATH,
    SCOPES,
    SESSION_USER_KEY,
    WRITE_SCOPE,
    AuthorizationServer,
    OAuthStore,
    OriginPolicy,
    is_loopback_url,
    misdirected_request,
    page_texts,
    public_route,
    redirect_host,
)

_LOGGER = logging.getLogger(__name__)

_RESOURCE_METADATA_PATH = "/.well-known/oauth-protected-resource"
# Hosted clients that may call from a browser. A bearer token is needed anyway, so this
# list only keeps unrelated pages away; clients that send no Origin are not affected.
_CLIENT_ORIGINS = (
    "https://claude.ai",
    "https://claude.com",
    "https://chatgpt.com",
    "https://vscode.dev",
)
_LOOPBACK_ORIGINS = ("http://127.0.0.1", "http://localhost")


class WorkspaceToken(AccessToken):
    """A verified token together with the only workspace it can reach."""

    workspace: Path
    language: str = DEFAULT_LANGUAGE


def _caller() -> WorkspaceToken:
    token = get_access_token()
    if not isinstance(token, WorkspaceToken):
        raise ProjectError("this MCP request has no verified account")
    return token


def _caller_workspace() -> Path:
    return _caller().workspace


def _caller_is_read_only() -> bool:
    return WRITE_SCOPE not in _caller().scopes


class RemoteAccess:
    """Everything the web app needs to serve MCP: routes, lifespan and connection API."""

    def __init__(
        self,
        *,
        accounts: WebAccountStore,
        public_origins: tuple[str, ...],
        workspace_path: Callable[[str], Path],
        registration_enabled: bool,
    ) -> None:
        self.origins = OriginPolicy(public_origins)
        self.store = OAuthStore(accounts)
        self._workspace_path = workspace_path
        self._authorization = AuthorizationServer(
            accounts=accounts,
            store=self.store,
            origins=self.origins,
            registration_enabled=registration_enabled,
        )
        self._managers: dict[str, StreamableHTTPSessionManager] = {}
        self._prepared: set[Path] = set()
        self._prepare_lock = threading.Lock()

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Create the tables and keep the MCP session manager alive with the app.

        The server is built here because a session manager can run only once, while an
        app may start more than one lifespan.
        """
        await run_in_threadpool(self.store.initialize)
        await run_in_threadpool(self.store.collect_garbage, force=True)
        async with AsyncExitStack() as stack:
            for language in languages():
                # The SDK configures the root logger; WARNING keeps the web app's logs as they were.
                server = build_server(
                    _caller_workspace,
                    read_only=_caller_is_read_only,
                    language=language,
                    log_level="WARNING",
                )
                # Stateless: no session is kept, so a restart never disconnects a client.
                server.streamable_http_app(
                    stateless_http=True, transport_security=self._transport_security()
                )
                await stack.enter_async_context(server.session_manager.run())
                self._managers[language] = server.session_manager
            try:
                yield
            finally:
                self._managers = {}

    def _transport_security(self) -> TransportSecuritySettings:
        hosts = [urlsplit(origin).netloc for origin in self.origins.public]
        loopback_hosts = [urlsplit(origin).netloc for origin in _LOOPBACK_ORIGINS]
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                *hosts,
                *(f"{host}:443" for host in hosts),
                *loopback_hosts,
                *(f"{host}:*" for host in loopback_hosts),
            ],
            allowed_origins=[
                *self.origins.public,
                *_CLIENT_ORIGINS,
                *_LOOPBACK_ORIGINS,
                *(f"{origin}:*" for origin in _LOOPBACK_ORIGINS),
            ],
        )

    def routes(self) -> list[Route]:
        return [
            # Both spellings are routes of their own: a redirect would lose the POST body.
            Route(RESOURCE_PATH, self),
            Route(f"{RESOURCE_PATH}/", self),
            *(
                public_route(
                    _RESOURCE_METADATA_PATH + suffix, self._resource_metadata, ["GET"], self.origins
                )
                for suffix in ("", RESOURCE_PATH, f"{RESOURCE_PATH}/")
            ),
            *self._authorization.routes(),
        ]

    async def _resource_metadata(self, request: Request, issuer: str) -> Response:
        """Describe the resource exactly as the person typed it, final slash included."""
        slash = "/" if request.url.path.endswith("/") else ""
        return JSONResponse(
            {
                "resource": f"{issuer}{RESOURCE_PATH}{slash}",
                "authorization_servers": [issuer],
                "scopes_supported": list(SCOPES),
                "bearer_methods_supported": ["header"],
                "resource_name": "DiscourseLens",
            },
            headers={"Cache-Control": "no-store"},
        )

    # The protected endpoint

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        access = await self._authenticate(Request(scope, receive))
        if isinstance(access, Response):
            await access(scope, receive, send)
            return
        manager = self._managers.get(access.language) or self._managers.get(DEFAULT_LANGUAGE)
        assert manager is not None, "the app lifespan is not running"
        authenticated = dict(scope) | {
            "user": AuthenticatedUser(access),
            "auth": AuthCredentials(access.scopes),
        }
        await AuthContextMiddleware(manager.handle_request)(authenticated, receive, send)

    async def _authenticate(self, request: Request) -> WorkspaceToken | Response:
        """Return the caller's identity, or the response that refuses the request."""
        issuer = self.origins.issuer(request.headers)
        if issuer is None:
            return misdirected_request()
        origin = request.headers.get("origin")
        if origin and not self._origin_allowed(origin):
            _LOGGER.warning("MCP request refused: origin %r", origin)
            return PlainTextResponse("Origin not allowed", status_code=403)
        token = _bearer_token(request)
        resource = issuer + RESOURCE_PATH
        identity = (
            await run_in_threadpool(self.store.verify_bearer, token, resource) if token else None
        )
        if identity is None:
            return _unauthorized(issuer, request.url.path, token_sent=token is not None)
        if request.method != "POST":
            # Without sessions the server has nothing to push, and an idle stream would
            # only hold a connection open and delay a restart.
            return Response(status_code=405, headers={"Allow": "POST"})
        try:
            workspace = await run_in_threadpool(self._workspace, identity.workspace_id)
        except (ProjectError, OSError):
            _LOGGER.exception("The workspace of an MCP caller could not be opened")
            return JSONResponse({"error": "server_error"}, status_code=500)
        return WorkspaceToken(
            token="",
            client_id=identity.client_id,
            scopes=list(identity.scopes),
            expires_at=None if identity.expires_at is None else int(identity.expires_at),
            resource=resource,
            subject=identity.user_id,
            claims={"iss": issuer},
            workspace=workspace,
            language=identity.language or DEFAULT_LANGUAGE,
        )

    def _origin_allowed(self, origin: str) -> bool:
        return (
            origin in self.origins.public or origin in _CLIENT_ORIGINS or is_loopback_url(origin)
        )

    def _workspace(self, workspace_id: str) -> Path:
        """Resolve the caller's private directory, creating or migrating it once."""
        root = self._workspace_path(workspace_id)
        database = root / ".discourselens" / "project.sqlite"
        with self._prepare_lock:
            if root not in self._prepared or not database.exists():
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                project = Project.open(root) if database.exists() else Project.init(root)
                project.close()
                self._prepared.add(root)
        return root

    # What the web page shows

    def mcp_urls(self, request: Request) -> list[str]:
        """List the public addresses, or the local one when that is all there is."""
        issuers = list(self.origins.public)
        current = self.origins.issuer(request.headers)
        if current is not None and current not in issuers:
            issuers.append(current)
        return [issuer + RESOURCE_PATH for issuer in issuers]

    def connector_status(self, request: Request) -> dict[str, object]:
        urls = self.mcp_urls(request)
        url = urls[0] if urls else ""
        is_public = url.startswith("https://")
        texts = page_texts(request).plain
        return {
            "mcp_url": url,
            "connector_mode": "built-in-oauth",
            "endpoint_https": is_public,
            "mcp_oauth_configured": True,
            "resource_matches": bool(url),
            "tenant_routing_enabled": True,
            "access_model": texts["status_access_model"],
            "configuration_aligned": is_public,
            "required_scopes": [READ_SCOPE],
            "message": texts["status_public" if is_public else "status_local"],
        }

    def register_api(self, api: APIRouter) -> None:
        """Add the connection routes to the router that already requires a session."""

        @api.get("/connections")
        def connections(request: Request) -> dict[str, object]:
            user_id = request.session[SESSION_USER_KEY]
            unnamed = page_texts(request).plain["unnamed_client"]
            return {
                "mcp_urls": self.mcp_urls(request),
                "apps": [
                    {
                        "id": row["grant_id"],
                        "name": row["client_name"] or unnamed,
                        "redirect_host": redirect_host(row["redirect_uri"]),
                        "mcp_url": row["resource"],
                        **_common_fields(row),
                    }
                    for row in self.store.grants(user_id)
                ],
                "tokens": [
                    {"id": row["token_id"], "label": row["label"], **_common_fields(row)}
                    for row in self.store.personal_tokens(user_id)
                ],
            }

        @api.post("/connections/tokens", status_code=201)
        def create_token(
            request: Request, response: Response, payload: dict[str, Any]
        ) -> dict[str, object]:
            texts = page_texts(request).plain
            label = payload.get("label")
            label = " ".join(label.split()) if isinstance(label, str) else ""
            if not 1 <= len(label) <= 80 or not label.isprintable():
                raise HTTPException(422, texts["token_label_invalid"])
            days = payload.get("expires_in_days")
            if days is not None and (type(days) is not int or not 1 <= days <= 3650):
                raise HTTPException(422, texts["token_expiry_invalid"])
            read_only = payload.get("read_only", False)
            if not isinstance(read_only, bool):
                raise HTTPException(422, texts["token_read_only_invalid"])
            created = self.store.create_personal_token(
                request.session[SESSION_USER_KEY],
                label,
                (READ_SCOPE,) if read_only else SCOPES,
                None if days is None else days * 86_400,
            )
            if created is None:
                raise HTTPException(409, texts["token_limit"].format(limit=MAX_PERSONAL_TOKENS))
            token, row = created
            self.store.set_language(request.session[SESSION_USER_KEY], page_texts(request).language)
            response.headers["Cache-Control"] = "no-store"
            return {
                "id": row["token_id"],
                "label": row["label"],
                "token": token,
                **_common_fields(row),
            }

        @api.delete("/connections/tokens/{token_id}", status_code=204)
        def delete_token(request: Request, token_id: str) -> None:
            if not self.store.revoke_personal_token(request.session[SESSION_USER_KEY], token_id):
                raise HTTPException(404, page_texts(request).plain["token_missing"])

        @api.delete("/connections/apps/{app_id}", status_code=204)
        def delete_app(request: Request, app_id: str) -> None:
            if not self.store.revoke_grant(request.session[SESSION_USER_KEY], app_id):
                raise HTTPException(404, page_texts(request).plain["app_missing"])


def _bearer_token(request: Request) -> str | None:
    """Read the single Authorization header; a token anywhere else is ignored."""
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return None
    scheme, _, token = values[0].partition(" ")
    return token.strip() if scheme.casefold() == "bearer" and token.strip() else None


def _unauthorized(issuer: str, path: str, *, token_sent: bool) -> Response:
    suffix = f"{RESOURCE_PATH}/" if path.endswith("/") else RESOURCE_PATH
    challenge = (
        f'Bearer resource_metadata="{issuer}{_RESOURCE_METADATA_PATH}{suffix}", '
        f'scope="{" ".join(SCOPES)}"'
    )
    if token_sent:
        challenge += ', error="invalid_token", error_description="The token is not valid"'
    return JSONResponse(
        {"error": "invalid_token", "error_description": "Authentication required"},
        status_code=401,
        headers={"WWW-Authenticate": challenge, "Cache-Control": "no-store"},
    )


def _common_fields(row: sqlite3.Row) -> dict[str, object]:
    scopes = row["scopes"].split()
    return {
        "scopes": scopes,
        "read_only": WRITE_SCOPE not in scopes,
        "created_at": _moment(row["created_at"]),
        "last_used_at": _moment(row["last_used_at"]),
        "expires_at": _moment(row["expires_at"]),
    }


def _moment(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds")
