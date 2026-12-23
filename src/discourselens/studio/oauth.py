"""Built-in OAuth 2.1 authorization server for the remote MCP endpoint.

The local password accounts sign in here, so a client only needs the public URL and
no external identity provider takes part. Tokens are opaque; only their SHA-256
digests are stored, in the same database as the accounts they belong to.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import html
import json
import logging
import re
import secrets
import sqlite3
import ssl
import time
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

import h11
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Route

from ..errors import ProjectError
from ..locales import catalog, languages
from ..web_accounts import WebAccountStore
from ..web_context import _public_destination
from .language import request_language

_LOGGER = logging.getLogger(__name__)

READ_SCOPE = "discourselens:read"
WRITE_SCOPE = "discourselens:write"
SCOPES = (READ_SCOPE, WRITE_SCOPE)
RESOURCE_PATH = "/mcp"
CONSENT_PATH = "/oauth/consent"
SESSION_USER_KEY = "discourselens_user_id"
_SESSION_NONCE_KEY = "discourselens_consent_nonce"

PERSONAL_TOKEN_PREFIX = "dl_pat_"
REQUEST_TTL = 10 * 60
CODE_TTL = 60
ACCESS_TTL = 60 * 60
REFRESH_TTL = 30 * 24 * 60 * 60
REFRESH_GRACE = 30
MAX_PERSONAL_TOKENS = 25
_UNUSED_CLIENT_TTL = 24 * 60 * 60
_USED_CODE_RETENTION = 24 * 60 * 60
_EXPIRED_PERSONAL_TOKEN_RETENTION = 30 * 24 * 60 * 60
_LAST_USED_RESOLUTION = 60
_GARBAGE_INTERVAL = 60 * 60

_FORM_LIMIT = 64 * 1024
_DOCUMENT_LIMIT = 64 * 1024
_DOCUMENT_TIMEOUT = 6.0
_DOCUMENT_CACHE_SECONDS = 10 * 60
_DOCUMENT_CACHE_ENTRIES = 256

_CODE_CHALLENGE = re.compile(r"[A-Za-z0-9_-]{43}")
_CODE_VERIFIER = re.compile(r"[A-Za-z0-9._~-]{43,128}")
_LOOPBACK_HOST = re.compile(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?")
_LOOPBACK_REDIRECT = re.compile(
    r"http://(127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?((?:[/?][\x21-\x7e]*)?)"
)


class OAuthError(Exception):
    """An error that OAuth defines a code for; the description is safe to show."""

    def __init__(self, error: str, description: str, *, status: int = 400) -> None:
        super().__init__(description)
        self.error = error
        self.description = description
        self.status = status


@dataclass(frozen=True)
class OAuthClient:
    client_id: str
    source: str
    name: str
    redirect_uris: tuple[str, ...]
    auth_method: str = "none"
    secret_hash: str | None = None


@dataclass(frozen=True)
class AuthorizationRequest:
    client_id: str
    client_name: str
    client_source: str
    redirect_uri: str
    state: str | None
    code_challenge: str
    scopes: tuple[str, ...]
    resource: str
    issuer: str


@dataclass(frozen=True)
class IssuedTokens:
    access_token: str
    refresh_token: str
    scopes: tuple[str, ...]


@dataclass(frozen=True)
class BearerIdentity:
    """The account behind a verified token; nothing here comes from the request."""

    client_id: str
    user_id: str
    workspace_id: str
    scopes: tuple[str, ...]
    expires_at: float | None
    language: str | None = None


class OriginPolicy:
    """Decide which hosts this server answers for, and as which issuer.

    Every configured public origin is its own issuer, because people paste any of
    them. Loopback names keep whatever port the client used: a remapped container
    port is unknown here, and a rebinding attack cannot forge a loopback name.
    """

    def __init__(self, public_origins: Iterable[str]) -> None:
        self.public = tuple(
            dict.fromkeys(origin.casefold().removesuffix(":443") for origin in public_origins)
        )

    def issuer(self, headers: Headers) -> str | None:
        hosts = headers.getlist("host")
        if len(hosts) != 1:
            return None
        host = hosts[0].strip().casefold()
        if _LOOPBACK_HOST.fullmatch(host):
            return f"http://{host.removesuffix(':80')}"
        origin = f"https://{host.removesuffix(':443')}"
        return origin if origin in self.public else None


def digest(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _new_secret(prefix: str) -> str:
    return prefix + secrets.token_urlsafe(32)


def canonical_resource(value: str) -> str | None:
    """Normalize a resource indicator so case, default port and final slash do not matter."""
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.query or parts.fragment:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    default_port = 443 if parts.scheme == "https" else 80
    suffix = "" if port in {None, default_port} else f":{port}"
    return f"{parts.scheme}://{parts.hostname}{suffix}{parts.path.rstrip('/')}"


def is_allowed_redirect(uri: object) -> bool:
    """Accept HTTPS and loopback HTTP; other schemes can be claimed by any local app."""
    if not isinstance(uri, str) or not 1 <= len(uri) <= 2048 or not uri.isascii():
        return False
    if any(ord(character) <= 32 or ord(character) == 127 for character in uri):
        return False
    if "#" in uri or "\\" in uri:
        return False
    if _LOOPBACK_REDIRECT.fullmatch(uri):
        return True
    try:
        parts = urlsplit(uri)
        _ = parts.port
    except ValueError:
        return False
    return (
        uri.startswith("https://")
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
    )


def match_redirect(registered: Sequence[str], requested: str) -> bool:
    """Match exactly, except that a loopback redirect may use any port (RFC 8252)."""
    if not is_allowed_redirect(requested):
        return False
    if requested in registered:
        return True
    loopback = _LOOPBACK_REDIRECT.fullmatch(requested)
    if loopback is None:
        return False
    wanted = (loopback[1], loopback[2] or "/")
    return any(
        (candidate[1], candidate[2] or "/") == wanted
        for candidate in map(_LOOPBACK_REDIRECT.fullmatch, registered)
        if candidate is not None
    )


def _display_name(value: object) -> str:
    """Drop control and direction-changing characters that could disguise a client name."""
    if not isinstance(value, str):
        return ""
    visible = "".join(
        " " if character.isspace() else character
        for character in value
        if character.isspace() or not unicodedata.category(character).startswith("C")
    )
    return " ".join(visible.split())[:80]


def _granted_scopes(requested: str | None) -> tuple[str, ...]:
    """Ignore scopes this server does not know; reading is part of every grant."""
    if requested is None or not requested.split():
        return SCOPES
    known = [scope for scope in SCOPES if scope in requested.split()]
    if not known:
        raise OAuthError("invalid_scope", "None of the requested scopes is supported")
    return SCOPES if WRITE_SCOPE in known else (READ_SCOPE,)


class RateLimiter:
    """Sliding-window counters in memory: a restart forgives and never locks anyone out."""

    def __init__(self) -> None:
        self._events: dict[tuple[str, str], deque[float]] = {}

    def allow(self, bucket: str, key: str, *, limit: int, window: float) -> bool:
        now = time.monotonic()
        if len(self._events) > 10_000:
            self._events = {
                name: events for name, events in self._events.items() if events[-1] > now - 3600
            }
        events = self._events.setdefault((bucket, key), deque())
        while events and events[0] <= now - window:
            events.popleft()
        if len(events) >= limit:
            return False
        events.append(now)
        return True


class OAuthStore:
    """Persist clients, grants and token digests beside the local accounts.

    Revoking means deleting: a grant that no longer exists cannot be revived, and
    triggers extend that to password changes and removed accounts whichever code
    path performs them.
    """

    def __init__(self, accounts: WebAccountStore) -> None:
        self._accounts = accounts
        self.clock: Callable[[], float] = time.time
        self._next_garbage_collection = 0.0

    def initialize(self) -> None:
        revoke_everything = """
            DELETE FROM oauth_tokens WHERE grant_id IN
                (SELECT grant_id FROM oauth_grants WHERE user_id = OLD.user_id);
            DELETE FROM oauth_grants WHERE user_id = OLD.user_id;
            DELETE FROM oauth_codes WHERE user_id = OLD.user_id;
            DELETE FROM personal_tokens WHERE user_id = OLD.user_id;
        """
        with closing(self._accounts.connection()) as db:
            db.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS oauth_clients (
                    client_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL CHECK (source IN ('dcr', 'cimd')),
                    client_name TEXT NOT NULL,
                    redirect_uris TEXT NOT NULL,
                    auth_method TEXT NOT NULL,
                    secret_hash TEXT,
                    created_at REAL NOT NULL,
                    last_used_at REAL
                );
                CREATE TABLE IF NOT EXISTS oauth_requests (
                    request_hash TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    client_name TEXT NOT NULL,
                    client_source TEXT NOT NULL,
                    redirect_uri TEXT NOT NULL,
                    state TEXT,
                    code_challenge TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    issuer TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS oauth_codes (
                    code_hash TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    client_name TEXT NOT NULL,
                    user_id TEXT NOT NULL REFERENCES web_users(user_id) ON DELETE CASCADE,
                    redirect_uri TEXT NOT NULL,
                    code_challenge TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    grant_id TEXT
                );
                CREATE TABLE IF NOT EXISTS oauth_grants (
                    grant_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES web_users(user_id) ON DELETE CASCADE,
                    client_id TEXT NOT NULL,
                    client_name TEXT NOT NULL,
                    redirect_uri TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_used_at REAL
                );
                CREATE INDEX IF NOT EXISTS oauth_grants_user ON oauth_grants(user_id);
                CREATE TABLE IF NOT EXISTS oauth_tokens (
                    token_hash TEXT PRIMARY KEY,
                    grant_id TEXT NOT NULL REFERENCES oauth_grants(grant_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL CHECK (kind IN ('access', 'refresh')),
                    scopes TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    rotated_at REAL,
                    parent_hash TEXT
                );
                CREATE INDEX IF NOT EXISTS oauth_tokens_grant ON oauth_tokens(grant_id);
                CREATE INDEX IF NOT EXISTS oauth_tokens_parent ON oauth_tokens(parent_hash);
                CREATE TABLE IF NOT EXISTS personal_tokens (
                    token_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES web_users(user_id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    scopes TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    last_used_at REAL
                );
                CREATE INDEX IF NOT EXISTS personal_tokens_user ON personal_tokens(user_id);
                CREATE TABLE IF NOT EXISTS connection_languages (
                    user_id TEXT PRIMARY KEY REFERENCES web_users(user_id) ON DELETE CASCADE,
                    language TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS revoke_tokens_on_credential_change
                AFTER UPDATE OF password_hash, is_active ON web_users
                WHEN OLD.password_hash IS NOT NEW.password_hash OR NEW.is_active = 0
                BEGIN {revoke_everything} END;
                CREATE TRIGGER IF NOT EXISTS revoke_tokens_on_account_removal
                AFTER DELETE ON web_users
                BEGIN {revoke_everything} END;
                """
            )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(self._accounts.connection()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.rollback()
                raise
            db.commit()

    # Clients

    def add_client(self, client: OAuthClient) -> None:
        with self._transaction() as db:
            db.execute(
                """
                INSERT INTO oauth_clients
                    (client_id, source, client_name, redirect_uris, auth_method, secret_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    client.client_id,
                    client.source,
                    client.name,
                    json.dumps(client.redirect_uris),
                    client.auth_method,
                    client.secret_hash,
                    self.clock(),
                ),
            )

    def client(self, client_id: str) -> OAuthClient | None:
        with closing(self._accounts.connection()) as db:
            row = db.execute(
                "SELECT * FROM oauth_clients WHERE client_id = ?", (client_id,)
            ).fetchone()
        if row is None:
            return None
        return OAuthClient(
            client_id=row["client_id"],
            source=row["source"],
            name=row["client_name"],
            redirect_uris=tuple(json.loads(row["redirect_uris"])),
            auth_method=row["auth_method"],
            secret_hash=row["secret_hash"],
        )

    # Authorization requests and codes

    def add_request(self, request: AuthorizationRequest) -> str:
        """Remember a validated request while the person signs in and decides."""
        token = secrets.token_urlsafe(32)
        now = self.clock()
        with self._transaction() as db:
            db.execute("DELETE FROM oauth_requests WHERE expires_at <= ?", (now,))
            db.execute(
                "INSERT INTO oauth_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    digest(token),
                    request.client_id,
                    request.client_name,
                    request.client_source,
                    request.redirect_uri,
                    request.state,
                    request.code_challenge,
                    " ".join(request.scopes),
                    request.resource,
                    request.issuer,
                    now + REQUEST_TTL,
                ),
            )
        return token

    def pending_request(self, token: str) -> AuthorizationRequest | None:
        with closing(self._accounts.connection()) as db:
            row = db.execute(
                "SELECT * FROM oauth_requests WHERE request_hash = ? AND expires_at > ?",
                (digest(token), self.clock()),
            ).fetchone()
        return _request_from_row(row) if row else None

    def discard_request(self, token: str) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM oauth_requests WHERE request_hash = ?", (digest(token),))

    def approve_request(self, token: str, user_id: str, scopes: Sequence[str]) -> str | None:
        """Turn a pending request into one authorization code, at most once."""
        code = _new_secret("dl_ac_")
        now = self.clock()
        with self._transaction() as db:
            rows = db.execute(
                "DELETE FROM oauth_requests WHERE request_hash = ? AND expires_at > ? RETURNING *",
                (digest(token), now),
            ).fetchall()
            if not rows:
                return None
            request = _request_from_row(rows[0])
            db.execute(
                "INSERT INTO oauth_codes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    digest(code),
                    request.client_id,
                    request.client_name,
                    user_id,
                    request.redirect_uri,
                    request.code_challenge,
                    " ".join(scope for scope in request.scopes if scope in scopes),
                    request.resource,
                    now + CODE_TTL,
                ),
            )
            # A client described by its own document has no registration to rely on,
            # so /token recognizes it from this row without fetching the document again.
            db.execute(
                """
                INSERT INTO oauth_clients
                    (client_id, source, client_name, redirect_uris, auth_method, created_at, last_used_at)
                VALUES (?, ?, ?, ?, 'none', ?, ?)
                ON CONFLICT(client_id) DO UPDATE SET last_used_at = excluded.last_used_at
                """,
                (
                    request.client_id,
                    request.client_source,
                    request.client_name,
                    json.dumps([request.redirect_uri]),
                    now,
                    now,
                ),
            )
        return code

    # Tokens

    def redeem_code(
        self,
        client_id: str,
        code: str,
        *,
        verifier: str,
        redirect_uri: str | None,
        resource: str | None,
    ) -> IssuedTokens:
        """Exchange a code once; seeing it again revokes what it produced."""
        now = self.clock()
        issued: IssuedTokens | None = None
        with self._transaction() as db:
            row = db.execute(
                """
                SELECT c.* FROM oauth_codes c JOIN web_users u USING (user_id)
                WHERE c.code_hash = ? AND c.client_id = ? AND u.is_active = 1
                """,
                (digest(code), client_id),
            ).fetchone()
            if row is not None and row["grant_id"] is not None:
                db.execute("DELETE FROM oauth_grants WHERE grant_id = ?", (row["grant_id"],))
                _LOGGER.warning("An authorization code was replayed; its grant was revoked")
            elif row is not None and row["expires_at"] > now:
                challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
                if not _CODE_VERIFIER.fullmatch(verifier) or not hmac.compare_digest(
                    challenge.decode().rstrip("="), row["code_challenge"]
                ):
                    raise OAuthError("invalid_grant", "The code_verifier does not match")
                # OAuth 2.1 dropped redirect_uri from this request because PKCE replaces
                # it, so a missing value is accepted and a different one is not.
                if redirect_uri is not None and redirect_uri != row["redirect_uri"]:
                    raise OAuthError("invalid_grant", "The redirect_uri does not match")
                _require_resource(resource, row["resource"])
                grant_id = secrets.token_hex(16)
                db.execute(
                    "INSERT INTO oauth_grants VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        grant_id,
                        row["user_id"],
                        client_id,
                        row["client_name"],
                        row["redirect_uri"],
                        row["scopes"],
                        row["resource"],
                        now,
                    ),
                )
                db.execute(
                    "UPDATE oauth_codes SET grant_id = ? WHERE code_hash = ?",
                    (grant_id, row["code_hash"]),
                )
                scopes = tuple(row["scopes"].split())
                issued = self._issue(db, grant_id, scopes, scopes, now)
        if issued is None:
            raise OAuthError("invalid_grant", "The authorization code is not valid")
        return issued

    def rotate_refresh_token(
        self, client_id: str, refresh_token: str, *, scope: str | None, resource: str | None
    ) -> IssuedTokens:
        """Replace a refresh token; a late second use means theft and ends the grant."""
        now = self.clock()
        token_hash = digest(refresh_token)
        issued: IssuedTokens | None = None
        with self._transaction() as db:
            row = db.execute(
                """
                SELECT t.*, g.resource FROM oauth_tokens t
                JOIN oauth_grants g USING (grant_id) JOIN web_users u USING (user_id)
                WHERE t.token_hash = ? AND t.kind = 'refresh' AND t.expires_at > ?
                    AND g.client_id = ? AND u.is_active = 1
                """,
                (token_hash, now, client_id),
            ).fetchone()
            if row is not None and self._is_reused(db, row, now):
                db.execute("DELETE FROM oauth_grants WHERE grant_id = ?", (row["grant_id"],))
                _LOGGER.warning("A refresh token was reused; its grant was revoked")
            elif row is not None:
                _require_resource(resource, row["resource"])
                granted = tuple(row["scopes"].split())
                # Clients repeat the scopes they first asked for even when the person
                # granted fewer: narrow to the grant instead of breaking the connection.
                access = granted
                if scope and scope.split():
                    access = tuple(item for item in granted if item in scope.split())
                    if READ_SCOPE not in access:
                        raise OAuthError("invalid_scope", "The requested scope was not granted")
                db.execute(
                    "UPDATE oauth_tokens SET rotated_at = COALESCE(rotated_at, ?) WHERE token_hash = ?",
                    (now, token_hash),
                )
                issued = self._issue(db, row["grant_id"], access, granted, now, parent=token_hash)
        if issued is None:
            raise OAuthError("invalid_grant", "The refresh token is not valid")
        return issued

    @staticmethod
    def _is_reused(db: sqlite3.Connection, row: sqlite3.Row, now: float) -> bool:
        """Tell a retry after a lost response from the reuse of a stolen token."""
        if row["rotated_at"] is None:
            return False
        if now - row["rotated_at"] > REFRESH_GRACE:
            return True
        successor_used = db.execute(
            "SELECT 1 FROM oauth_tokens WHERE parent_hash = ? AND rotated_at IS NOT NULL",
            (row["token_hash"],),
        ).fetchone()
        return successor_used is not None

    @staticmethod
    def _issue(
        db: sqlite3.Connection,
        grant_id: str,
        access_scopes: Sequence[str],
        refresh_scopes: Sequence[str],
        now: float,
        parent: str | None = None,
    ) -> IssuedTokens:
        access, refresh = _new_secret("dl_at_"), _new_secret("dl_rt_")
        db.executemany(
            "INSERT INTO oauth_tokens VALUES (?, ?, ?, ?, ?, NULL, ?)",
            [
                (digest(access), grant_id, "access", " ".join(access_scopes), now + ACCESS_TTL, None),
                (
                    digest(refresh),
                    grant_id,
                    "refresh",
                    " ".join(refresh_scopes),
                    now + REFRESH_TTL,
                    parent,
                ),
            ],
        )
        return IssuedTokens(access, refresh, tuple(access_scopes))

    def set_language(self, user_id: str, language: str) -> None:
        """Remember the language in which this account last set up a connection."""
        with self._transaction() as db:
            db.execute("INSERT OR REPLACE INTO connection_languages VALUES (?, ?)", (user_id, language))

    def verify_bearer(self, token: str, resource: str) -> BearerIdentity | None:
        """Resolve a token to its account, only for the resource it was issued for."""
        now = self.clock()
        token_hash = digest(token)
        personal = token.startswith(PERSONAL_TOKEN_PREFIX)
        with closing(self._accounts.connection()) as db:
            if personal:
                row = db.execute(
                    """
                    SELECT t.token_id AS owner_id, 'personal-token' AS client_id, t.scopes,
                        t.expires_at, t.last_used_at, u.user_id, u.workspace_id
                    FROM personal_tokens t JOIN web_users u USING (user_id)
                    WHERE t.token_hash = ? AND (t.expires_at IS NULL OR t.expires_at > ?)
                        AND u.is_active = 1
                    """,
                    (token_hash, now),
                ).fetchone()
            else:
                row = db.execute(
                    """
                    SELECT g.grant_id AS owner_id, g.client_id, t.scopes, t.expires_at,
                        g.last_used_at, u.user_id, u.workspace_id
                    FROM oauth_tokens t JOIN oauth_grants g USING (grant_id)
                    JOIN web_users u USING (user_id)
                    WHERE t.token_hash = ? AND t.kind = 'access' AND t.expires_at > ?
                        AND g.resource = ? AND u.is_active = 1
                    """,
                    (token_hash, now, resource),
                ).fetchone()
            if row is None:
                return None
            if row["last_used_at"] is None or now - row["last_used_at"] >= _LAST_USED_RESOLUTION:
                db.execute(
                    "UPDATE personal_tokens SET last_used_at = ? WHERE token_id = ?"
                    if personal
                    else "UPDATE oauth_grants SET last_used_at = ? WHERE grant_id = ?",
                    (now, row["owner_id"]),
                )
            chosen = db.execute(
                "SELECT language FROM connection_languages WHERE user_id = ?", (row["user_id"],)
            ).fetchone()
        return BearerIdentity(
            client_id=row["client_id"],
            user_id=row["user_id"],
            workspace_id=row["workspace_id"],
            scopes=tuple(row["scopes"].split()),
            expires_at=row["expires_at"],
            language=chosen["language"] if chosen else None,
        )

    def revoke_token(self, client_id: str, token: str) -> None:
        """Revoke the whole grant behind either token, only for the client that holds it."""
        with self._transaction() as db:
            db.execute(
                """
                DELETE FROM oauth_grants WHERE client_id = ? AND grant_id =
                    (SELECT grant_id FROM oauth_tokens WHERE token_hash = ?)
                """,
                (client_id, digest(token)),
            )

    # What the account owner sees and controls

    def grants(self, user_id: str) -> list[sqlite3.Row]:
        with closing(self._accounts.connection()) as db:
            return db.execute(
                """
                SELECT g.*, MAX(t.expires_at) AS expires_at
                FROM oauth_grants g JOIN oauth_tokens t USING (grant_id)
                WHERE g.user_id = ? AND t.rotated_at IS NULL AND t.expires_at > ?
                GROUP BY g.grant_id ORDER BY g.created_at DESC
                """,
                (user_id, self.clock()),
            ).fetchall()

    def revoke_grant(self, user_id: str, grant_id: str) -> bool:
        with self._transaction() as db:
            cursor = db.execute(
                "DELETE FROM oauth_grants WHERE user_id = ? AND grant_id = ?", (user_id, grant_id)
            )
            return cursor.rowcount > 0

    def personal_tokens(self, user_id: str) -> list[sqlite3.Row]:
        with closing(self._accounts.connection()) as db:
            return db.execute(
                """
                SELECT token_id, label, scopes, created_at, expires_at, last_used_at
                FROM personal_tokens WHERE user_id = ? ORDER BY created_at DESC
                """,
                (user_id,),
            ).fetchall()

    def create_personal_token(
        self, user_id: str, label: str, scopes: Sequence[str], lifetime: float | None
    ) -> tuple[str, sqlite3.Row] | None:
        """Return the only copy of the token, or None when the account has too many."""
        token = _new_secret(PERSONAL_TOKEN_PREFIX)
        now = self.clock()
        with self._transaction() as db:
            count = db.execute(
                "SELECT COUNT(*) FROM personal_tokens WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            if count >= MAX_PERSONAL_TOKENS:
                return None
            token_id = secrets.token_hex(16)
            db.execute(
                "INSERT INTO personal_tokens VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    token_id,
                    user_id,
                    label,
                    digest(token),
                    " ".join(scopes),
                    now,
                    None if lifetime is None else now + lifetime,
                ),
            )
            row = db.execute(
                "SELECT * FROM personal_tokens WHERE token_id = ?", (token_id,)
            ).fetchone()
        return token, row

    def revoke_personal_token(self, user_id: str, token_id: str) -> bool:
        with self._transaction() as db:
            cursor = db.execute(
                "DELETE FROM personal_tokens WHERE user_id = ? AND token_id = ?", (user_id, token_id)
            )
            return cursor.rowcount > 0

    def collect_garbage(self, *, force: bool = False) -> None:
        """Drop expired rows and clients nobody ever approved, at most once an hour.

        Rotated refresh tokens stay until they expire, because reuse detection needs
        them. A client that was approved once is kept: some never register again.
        """
        now = self.clock()
        if not force and now < self._next_garbage_collection:
            return
        self._next_garbage_collection = now + _GARBAGE_INTERVAL
        with self._transaction() as db:
            db.execute("DELETE FROM oauth_requests WHERE expires_at <= ?", (now,))
            db.execute("DELETE FROM oauth_codes WHERE expires_at <= ?", (now - _USED_CODE_RETENTION,))
            db.execute("DELETE FROM oauth_tokens WHERE expires_at <= ?", (now,))
            db.execute(
                "DELETE FROM oauth_grants WHERE grant_id NOT IN (SELECT grant_id FROM oauth_tokens)"
            )
            db.execute(
                "DELETE FROM personal_tokens WHERE expires_at <= ?",
                (now - _EXPIRED_PERSONAL_TOKEN_RETENTION,),
            )
            db.execute(
                "DELETE FROM oauth_clients WHERE last_used_at IS NULL AND created_at <= ?",
                (now - _UNUSED_CLIENT_TTL,),
            )


def _request_from_row(row: sqlite3.Row) -> AuthorizationRequest:
    return AuthorizationRequest(
        client_id=row["client_id"],
        client_name=row["client_name"],
        client_source=row["client_source"],
        redirect_uri=row["redirect_uri"],
        state=row["state"],
        code_challenge=row["code_challenge"],
        scopes=tuple(row["scopes"].split()),
        resource=row["resource"],
        issuer=row["issuer"],
    )


def _require_resource(requested: str | None, bound: str) -> None:
    if requested is not None and canonical_resource(requested) != bound:
        raise OAuthError("invalid_target", "The resource does not match this grant")


class ClientDocuments:
    """Load Client ID Metadata Documents, where the client_id is an HTTPS URL."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, OAuthClient]] = {}

    async def client(self, url: str) -> OAuthClient:
        cached = self._cache.get(url)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        try:
            parts = urlsplit(url)
        except ValueError:
            raise OAuthError("invalid_client", "The client_id is not a valid document address") from None
        if (
            not url.isascii()
            or parts.path in {"", "/"}
            or parts.fragment
            or {".", ".."} & set(parts.path.split("/"))
        ):
            raise OAuthError("invalid_client", "The client_id is not a valid document address")
        try:
            async with asyncio.timeout(_DOCUMENT_TIMEOUT):
                body = await _fetch_document(url)
        except (OSError, TimeoutError, ValueError, h11.ProtocolError, ProjectError) as error:
            _LOGGER.warning("A client document could not be read: %s", type(error).__name__)
            raise OAuthError("invalid_client", "The client document could not be read") from None
        client = _client_from_document(url, body)
        if len(self._cache) >= _DOCUMENT_CACHE_ENTRIES:
            self._cache.pop(next(iter(self._cache)))
        self._cache[url] = (time.monotonic() + _DOCUMENT_CACHE_SECONDS, client)
        return client


def _client_from_document(url: str, body: bytes) -> OAuthClient:
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        document = None
    if not isinstance(document, dict) or document.get("client_id") != url:
        raise OAuthError("invalid_client", "The client document does not describe this client_id")
    name = _display_name(document.get("client_name"))
    uris = document.get("redirect_uris")
    allowed = tuple(uri for uri in uris if is_allowed_redirect(uri)) if isinstance(uris, list) else ()
    if not name or not allowed or "client_secret" in document:
        raise OAuthError("invalid_client", "The client document is incomplete")
    # A document may prefer private_key_jwt; only "none" is advertised here, and PKCE
    # already ties the code to whoever started the request.
    return OAuthClient(client_id=url, source="cimd", name=name, redirect_uris=allowed)


async def _fetch_document(url: str) -> bytes:
    """GET a small public document without redirects.

    The connection goes to the addresses that were checked, so a second DNS answer
    cannot point it at a private one. asyncio lets the caller's deadline cover the
    whole exchange, which per-read socket timeouts would not.
    """
    hostname, port, addresses = await asyncio.to_thread(_public_destination, url)
    reader, writer = await _connect_pinned(hostname, port, [str(row[4][0]) for row in addresses])
    try:
        parts = urlsplit(url)
        connection = h11.Connection(h11.CLIENT, max_incomplete_event_size=16 * 1024)
        request = h11.Request(
            method="GET",
            target=parts.path + (f"?{parts.query}" if parts.query else ""),
            headers=[
                ("Host", hostname),
                ("Accept", "application/json"),
                ("Accept-Encoding", "identity"),
                ("User-Agent", "mcp-authorization-server/1.0"),
                ("Connection", "close"),
            ],
        )
        writer.write((connection.send(request) or b"") + (connection.send(h11.EndOfMessage()) or b""))
        await writer.drain()
        body = bytearray()
        while True:
            event = connection.next_event()
            if event is h11.NEED_DATA:
                connection.receive_data(await reader.read(8192))
            elif isinstance(event, h11.Response):
                if event.status_code != 200:
                    raise OSError(f"client document answered HTTP {event.status_code}")
            elif isinstance(event, h11.Data):
                body += event.data
                if len(body) > _DOCUMENT_LIMIT:
                    raise OSError("client document is too large")
            elif isinstance(event, h11.EndOfMessage):
                return bytes(body)
            elif not isinstance(event, h11.InformationalResponse):
                raise OSError("client document connection ended early")
    finally:
        writer.close()


async def _connect_pinned(
    hostname: str, port: int, addresses: Sequence[str]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    context = ssl.create_default_context()
    failure: OSError | None = None
    for address in dict.fromkeys(addresses):
        try:
            return await asyncio.open_connection(
                address, port, ssl=context, server_hostname=hostname
            )
        except OSError as error:
            failure = error
    raise failure or OSError("client document host has no address")


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > _FORM_LIMIT:
            raise OAuthError("invalid_request", "The request body is too large", status=413)
    return bytes(body)


async def _read_form(request: Request) -> dict[str, str]:
    """Parse a form strictly: OAuth forbids repeated parameters."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().casefold()
    if content_type != "application/x-www-form-urlencoded":
        raise OAuthError("invalid_request", "Use application/x-www-form-urlencoded")
    try:
        pairs = parse_qsl(
            (await _read_body(request)).decode("utf-8"), keep_blank_values=True, max_num_fields=50
        )
    except ValueError:
        raise OAuthError("invalid_request", "The form is not valid") from None
    form = dict(pairs)
    if len(form) != len(pairs):
        raise OAuthError("invalid_request", "A parameter is repeated")
    return form


def _client_key(request: Request) -> str:
    return request.client.host if request.client else ""


def _oauth_error(error: OAuthError) -> JSONResponse:
    headers = {"Cache-Control": "no-store", "Pragma": "no-cache"}
    if error.status == 429:
        headers["Retry-After"] = "60"
    return JSONResponse(
        {"error": error.error, "error_description": error.description},
        status_code=error.status,
        headers=headers,
    )


def misdirected_request() -> Response:
    return PlainTextResponse("This server does not answer for that host", status_code=421)


_Handler = Callable[[Request, str], Awaitable[Response]]


def public_route(
    path: str, handler: _Handler, methods: list[str], origins: OriginPolicy
) -> Route:
    """Serve a cookie-free endpoint that browser-based clients may call from any origin."""
    return Route(
        path,
        _at_known_host(handler, origins),
        methods=[*methods, "OPTIONS"],
        middleware=[
            Middleware(
                CORSMiddleware, allow_origins=["*"], allow_methods=methods, allow_headers=["*"]
            )
        ],
    )


def _at_known_host(
    handler: _Handler, origins: OriginPolicy
) -> Callable[[Request], Awaitable[Response]]:
    async def endpoint(request: Request) -> Response:
        issuer = origins.issuer(request.headers)
        if issuer is None:
            return misdirected_request()
        return await handler(request, issuer)

    return endpoint


class AuthorizationServer:
    """HTTP endpoints of the authorization server, one issuer per accepted origin."""

    def __init__(
        self,
        *,
        accounts: WebAccountStore,
        store: OAuthStore,
        origins: OriginPolicy,
        registration_enabled: bool,
    ) -> None:
        self._accounts = accounts
        self._store = store
        self._origins = origins
        self._registration_enabled = registration_enabled
        self._limits = RateLimiter()
        self._documents = ClientDocuments()

    def routes(self) -> list[Route]:
        metadata = "/.well-known/oauth-authorization-server"
        return [
            public_route(metadata, self._metadata, ["GET"], self._origins),
            public_route(metadata + RESOURCE_PATH, self._metadata, ["GET"], self._origins),
            public_route("/register", self._register, ["POST"], self._origins),
            public_route("/token", self._token, ["POST"], self._origins),
            public_route("/revoke", self._revoke, ["POST"], self._origins),
            Route("/authorize", _at_known_host(self._authorize, self._origins), methods=["GET"]),
            Route(CONSENT_PATH, _at_known_host(self._show_consent, self._origins), methods=["GET"]),
            Route(CONSENT_PATH, _at_known_host(self._decide, self._origins), methods=["POST"]),
        ]

    async def _metadata(self, request: Request, issuer: str) -> Response:
        auth_methods = ["none", "client_secret_post", "client_secret_basic"]
        return JSONResponse(
            {
                "issuer": issuer,
                "authorization_endpoint": f"{issuer}/authorize",
                "token_endpoint": f"{issuer}/token",
                "registration_endpoint": f"{issuer}/register",
                "revocation_endpoint": f"{issuer}/revoke",
                "scopes_supported": list(SCOPES),
                "response_types_supported": ["code"],
                "response_modes_supported": ["query"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_methods_supported": auth_methods,
                "revocation_endpoint_auth_methods_supported": auth_methods,
                "code_challenge_methods_supported": ["S256"],
                "client_id_metadata_document_supported": True,
                "authorization_response_iss_parameter_supported": True,
            },
            headers={"Cache-Control": "no-store"},
        )

    def _limit(self, bucket: str, key: str, limit: int, window: float) -> None:
        if not self._limits.allow(bucket, key, limit=limit, window=window):
            raise OAuthError("temporarily_unavailable", "Too many requests", status=429)

    # Dynamic client registration

    async def _register(self, request: Request, issuer: str) -> Response:
        try:
            self._limit("register", _client_key(request), 20, 600)
            self._limit("register", "*", 200, 3600)
            try:
                metadata = json.loads(await _read_body(request))
            except (ValueError, RecursionError):
                metadata = None
            if not isinstance(metadata, dict):
                raise OAuthError("invalid_client_metadata", "Send a JSON object")
            client, secret = _registered_client(metadata)
            await run_in_threadpool(self._store.collect_garbage)
            await run_in_threadpool(self._store.add_client, client)
        except OAuthError as error:
            return _oauth_error(error)
        registration: dict[str, object] = {
            "client_id": client.client_id,
            "client_id_issued_at": int(self._store.clock()),
            "redirect_uris": list(client.redirect_uris),
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": client.auth_method,
            "scope": " ".join(SCOPES),
        }
        if client.name:
            registration["client_name"] = client.name
        if secret is not None:
            registration |= {"client_secret": secret, "client_secret_expires_at": 0}
        return JSONResponse(registration, status_code=201, headers={"Cache-Control": "no-store"})

    # Authorization request

    async def _client(self, client_id: str) -> OAuthClient | None:
        if client_id.startswith("https://") and len(client_id) <= 2048:
            self._limit("client-document", "*", 120, 60)
            return await self._documents.client(client_id)
        return await run_in_threadpool(self._store.client, client_id)

    async def _authorize(self, request: Request, issuer: str) -> Response:
        pairs = request.query_params.multi_items()
        params = dict(pairs)
        texts = page_texts(request)
        repeated = {name for name, _ in pairs if len(request.query_params.getlist(name)) > 1}
        try:
            self._limit("authorize", _client_key(request), 60, 600)
            client = await self._client(params.get("client_id", ""))
        except OAuthError as error:
            if error.status == 429:
                return _error_page(texts, "error_too_many", status=429)
            return _error_page(texts, "error_client_unverified")
        redirect_uri = params.get("redirect_uri")
        if client is None or {"client_id", "redirect_uri"} & repeated:
            return _error_page(texts, "error_client_unknown")
        if redirect_uri is None and len(client.redirect_uris) == 1:
            redirect_uri = client.redirect_uris[0]
        if redirect_uri is None or not match_redirect(client.redirect_uris, redirect_uri):
            return _error_page(texts, "error_redirect")

        state = params.get("state") if "state" not in repeated else None
        try:
            if repeated:
                error = "invalid_target" if repeated == {"resource"} else "invalid_request"
                raise OAuthError(error, "A parameter is repeated")
            pending = AuthorizationRequest(
                client_id=client.client_id,
                client_name=client.name,
                client_source=client.source,
                redirect_uri=redirect_uri,
                state=state,
                code_challenge=_validated_challenge(params),
                scopes=_granted_scopes(params.get("scope")),
                resource=issuer + RESOURCE_PATH,
                issuer=issuer,
            )
            resource = params.get("resource")
            if resource is not None and canonical_resource(resource) != pending.resource:
                raise OAuthError("invalid_target", "This server does not protect that resource")
        except OAuthError as error:
            if not _LOOPBACK_HOST.fullmatch(urlsplit(redirect_uri).netloc):
                # Anyone can register an address: sending people there before they have
                # signed in would make this server an open redirect (RFC 9700, 4.11.2).
                return _error_page(texts, "error_request")
            location = _authorization_response(
                redirect_uri, issuer, state, error=error.error, error_description=error.description
            )
            return RedirectResponse(location, status_code=302, headers={"Cache-Control": "no-store"})
        token = await run_in_threadpool(self._store.add_request, pending)
        return RedirectResponse(
            f"{CONSENT_PATH}?{urlencode({'request': token})}",
            status_code=302,
            headers={"Cache-Control": "no-store"},
        )

    # Consent

    async def _session_user(self, request: Request) -> dict[str, str] | None:
        user_id = request.session.get(SESSION_USER_KEY)
        if not isinstance(user_id, str):
            return None
        return await run_in_threadpool(self._accounts.get_user, user_id)

    async def _pending(self, token: str, issuer: str) -> AuthorizationRequest | None:
        pending = await run_in_threadpool(self._store.pending_request, token)
        return pending if pending is not None and pending.issuer == issuer else None

    async def _show_consent(self, request: Request, issuer: str) -> Response:
        token = request.query_params.get("request", "")
        pending = await self._pending(token, issuer)
        if pending is None:
            return _error_page(page_texts(request), "error_expired")
        return await self._consent_response(request, token, pending)

    async def _consent_response(
        self,
        request: Request,
        token: str,
        pending: AuthorizationRequest,
        *,
        login_error: str = "",
        email: str = "",
        status: int = 200,
    ) -> Response:
        user = await self._session_user(request)
        nonce = request.session.get(_SESSION_NONCE_KEY)
        if not isinstance(nonce, str):
            nonce = request.session[_SESSION_NONCE_KEY] = secrets.token_urlsafe(32)
        texts = page_texts(request)
        form = _form_start(texts, token, _csrf_token(nonce, token))
        switch = _language_switch(texts, token)
        if user is None:
            page = _login_page(texts, pending, form, login_error, email, self._registration_enabled)
        else:
            page = _consent_page(texts, pending, form, user)
        return _page(texts, *page, footer=switch, status=status)

    async def _decide(self, request: Request, issuer: str) -> Response:
        texts = page_texts(request)
        if request.headers.get("origin", "").casefold() != issuer:
            return _error_page(texts, "error_origin", status=403)
        try:
            form = await _read_form(request)
        except OAuthError as error:
            return _error_page(texts, "error_form", status=error.status)
        token = form.get("request", "")
        nonce = request.session.get(_SESSION_NONCE_KEY)
        if not isinstance(nonce, str) or not hmac.compare_digest(
            _csrf_token(nonce, token).encode(), form.get("csrf", "").encode()
        ):
            return _error_page(texts, "error_session", status=403)
        pending = await self._pending(token, issuer)
        if pending is None:
            return _error_page(texts, "error_expired")
        action = form.get("action")
        if action == "deny":
            await run_in_threadpool(self._store.discard_request, token)
            location = _authorization_response(
                pending.redirect_uri, issuer, pending.state, error="access_denied"
            )
            return _return_page(texts, "done_denied", pending, location)
        if action == "login":
            return await self._login(request, token, pending, form)
        user = await self._session_user(request)
        if user is None:
            return await self._consent_response(
                request, token, pending, login_error="login_session_ended"
            )
        if action != "allow":
            return _error_page(texts, "error_form")
        scopes = SCOPES if form.get("write") == "on" else (READ_SCOPE,)
        code = await run_in_threadpool(self._store.approve_request, token, user["user_id"], scopes)
        if code is None:
            return _error_page(texts, "error_expired")
        await run_in_threadpool(self._store.set_language, user["user_id"], texts.language)
        location = _authorization_response(pending.redirect_uri, issuer, pending.state, code=code)
        return _return_page(texts, "done_allowed", pending, location)

    async def _login(
        self, request: Request, token: str, pending: AuthorizationRequest, form: dict[str, str]
    ) -> Response:
        email, password = form.get("email", ""), form.get("password", "")
        client_key = _client_key(request)
        if not self._limits.allow("login", client_key, limit=30, window=600):
            return await self._consent_response(
                request, token, pending, login_error="login_blocked", email=email, status=429
            )
        result = await run_in_threadpool(self._accounts.authenticate, email, password, client_key)
        if result.user is None:
            return await self._consent_response(
                request,
                token,
                pending,
                login_error="login_blocked" if result.rate_limited else "login_failed",
                email=email,
                status=429 if result.rate_limited else 401,
            )
        request.session.clear()
        request.session[SESSION_USER_KEY] = result.user["user_id"]
        return RedirectResponse(
            _consent_address(page_texts(request).language, token),
            status_code=303,
            headers={"Cache-Control": "no-store"},
        )

    # Token and revocation endpoints

    async def _authenticated_client(self, request: Request, form: dict[str, str]) -> OAuthClient:
        client_id, secret = form.get("client_id", ""), form.get("client_secret")
        scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
        if scheme.casefold() == "basic":
            try:
                decoded = base64.b64decode(credentials.strip(), validate=True).decode("utf-8")
            except (binascii.Error, ValueError):
                decoded = ""
            basic_id, _, basic_secret = decoded.partition(":")
            if client_id and client_id != unquote(basic_id):
                raise OAuthError("invalid_client", "The client credentials disagree", status=401)
            client_id, secret = unquote(basic_id), unquote(basic_secret)
        client = await run_in_threadpool(self._store.client, client_id)
        if client is None:
            raise OAuthError("invalid_client", "The client is not registered", status=401)
        if client.secret_hash is not None and not hmac.compare_digest(
            client.secret_hash, digest(secret or "")
        ):
            raise OAuthError("invalid_client", "The client secret is not valid", status=401)
        return client

    async def _token(self, request: Request, issuer: str) -> Response:
        try:
            self._limit("token", _client_key(request), 120, 60)
            form = await _read_form(request)
            client = await self._authenticated_client(request, form)
            resource = form.get("resource")
            if resource is not None and canonical_resource(resource) != issuer + RESOURCE_PATH:
                raise OAuthError("invalid_target", "This server does not protect that resource")
            await run_in_threadpool(self._store.collect_garbage)
            grant_type = form.get("grant_type")
            if grant_type == "authorization_code":
                if "code" not in form or "code_verifier" not in form:
                    raise OAuthError("invalid_request", "Send code and code_verifier")
                issued = await run_in_threadpool(
                    self._store.redeem_code,
                    client.client_id,
                    form["code"],
                    verifier=form["code_verifier"],
                    redirect_uri=form.get("redirect_uri"),
                    resource=resource,
                )
            elif grant_type == "refresh_token":
                if "refresh_token" not in form:
                    raise OAuthError("invalid_request", "Send refresh_token")
                issued = await run_in_threadpool(
                    self._store.rotate_refresh_token,
                    client.client_id,
                    form["refresh_token"],
                    scope=form.get("scope"),
                    resource=resource,
                )
            else:
                raise OAuthError("unsupported_grant_type", "Use authorization_code or refresh_token")
        except OAuthError as error:
            return _oauth_error(error)
        return JSONResponse(
            {
                "access_token": issued.access_token,
                "token_type": "Bearer",
                "expires_in": ACCESS_TTL,
                "refresh_token": issued.refresh_token,
                "scope": " ".join(issued.scopes),
            },
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    async def _revoke(self, request: Request, issuer: str) -> Response:
        try:
            self._limit("revoke", _client_key(request), 120, 60)
            form = await _read_form(request)
            client = await self._authenticated_client(request, form)
            if "token" not in form:
                raise OAuthError("invalid_request", "Send token")
            await run_in_threadpool(self._store.revoke_token, client.client_id, form["token"])
        except OAuthError as error:
            return _oauth_error(error)
        return Response(status_code=200, headers={"Cache-Control": "no-store"})


def _registered_client(metadata: dict[str, object]) -> tuple[OAuthClient, str | None]:
    """Validate an RFC 7591 request; an unusable client is refused before it exists."""
    uris = metadata.get("redirect_uris")
    if not isinstance(uris, list) or not 1 <= len(uris) <= 10:
        raise OAuthError("invalid_redirect_uri", "Send between 1 and 10 redirect_uris")
    if not all(is_allowed_redirect(uri) for uri in uris):
        raise OAuthError("invalid_redirect_uri", "Use HTTPS or loopback HTTP redirect_uris")
    grant_types = metadata.get("grant_types") or ["authorization_code"]
    response_types = metadata.get("response_types") or ["code"]
    if not isinstance(grant_types, list) or "authorization_code" not in grant_types:
        raise OAuthError("invalid_client_metadata", "grant_types must include authorization_code")
    if not isinstance(response_types, list) or "code" not in response_types:
        raise OAuthError("invalid_client_metadata", "response_types must include code")
    auth_method = metadata.get("token_endpoint_auth_method") or "client_secret_basic"
    if auth_method not in {"none", "client_secret_post", "client_secret_basic"}:
        raise OAuthError("invalid_client_metadata", "Unsupported token_endpoint_auth_method")
    secret = None if auth_method == "none" else secrets.token_urlsafe(32)
    client = OAuthClient(
        client_id=secrets.token_hex(16),
        source="dcr",
        name=_display_name(metadata.get("client_name")),
        redirect_uris=tuple(str(uri) for uri in uris),
        auth_method=str(auth_method),
        secret_hash=None if secret is None else digest(secret),
    )
    return client, secret


def _validated_challenge(params: dict[str, str]) -> str:
    if params.get("response_type") != "code":
        raise OAuthError("unsupported_response_type", "Use response_type=code")
    if len(params.get("state", "")) > 4096:
        raise OAuthError("invalid_request", "The state is too long")
    challenge = params.get("code_challenge", "")
    if params.get("code_challenge_method") != "S256" or not _CODE_CHALLENGE.fullmatch(challenge):
        raise OAuthError("invalid_request", "PKCE with S256 is required")
    return challenge


def _authorization_response(
    redirect_uri: str, issuer: str, state: str | None, **values: str
) -> str:
    """Build the return address; the issuer goes in every answer, errors included."""
    query = values | ({"state": state} if state is not None else {}) | {"iss": issuer}
    return f"{redirect_uri}{'&' if '?' in redirect_uri else '?'}{urlencode(query)}"


def _csrf_token(nonce: str, request_token: str) -> str:
    return hmac.new(nonce.encode(), request_token.encode(), hashlib.sha256).hexdigest()


class PageTexts:
    """Texts of one language, escaped for HTML together with the values they include."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.plain: Mapping[str, str] = catalog(language, "connect")

    def __call__(self, key: str, **values: str) -> str:
        escaped = {name: html.escape(value) for name, value in values.items()}
        return html.escape(self.plain[key]).format(**escaped)

    def client(self, pending: AuthorizationRequest) -> str:
        return pending.client_name or self.plain["unnamed_client"]


def page_texts(request: Request) -> PageTexts:
    """Choose the language: the page address, the app's cookie, then the browser."""
    return PageTexts(request_language(request))


# Pages. They carry no scripts and no external assets.

_STYLE = """
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px 16px;
background:#f5f4ef;color:#1c2b23;font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{width:100%;max-width:31rem;padding:30px 28px;background:#fffefa;border:1px solid #dce2d8;
border-radius:14px}
.brand{display:flex;align-items:center;gap:10px;margin:0 0 22px;font-weight:700}
.mark{display:grid;place-items:center;width:32px;height:32px;border-radius:10px;
background:#176b4b;color:#fff}
h1{margin:0 0 10px;font:500 1.75rem/1.2 Georgia,"Times New Roman",serif;overflow-wrap:anywhere}
h2{margin:22px 0 8px;font-size:1rem}
p{margin:0 0 12px}
dl{margin:18px 0;padding:14px 16px;background:#f1f3ec;border-radius:10px}
dt{color:#55625b;font-size:.875rem}
dd{margin:0 0 10px;overflow-wrap:anywhere}
dd:last-child{margin-bottom:0}
ul{margin:0;padding:0;list-style:none}
li{display:flex;gap:10px;padding:10px 0;border-top:1px solid #dce2d8}
li input{flex:none;width:20px;height:20px;margin:2px 0 0;accent-color:#176b4b}
.always{flex:none;width:20px;color:#176b4b;font-weight:700;text-align:center}
.hint{display:block;color:#55625b;font-size:.875rem}
.field{display:block;margin:0 0 14px;font-weight:600}
.field input{display:block;width:100%;min-height:46px;margin-top:5px;padding:9px 12px;
border:1px solid #7d8a82;border-radius:8px;background:#fff;color:inherit;font:inherit}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px}
button,.button{flex:1 1 9rem;min-height:46px;padding:10px 18px;border:1px solid #176b4b;
border-radius:8px;background:#176b4b;color:#fff;font:inherit;font-weight:700;text-align:center;
text-decoration:none;cursor:pointer}
button:hover,.button:hover{background:#10593d}
button.secondary{background:#fffefa;color:#176b4b}
button.secondary:hover{background:#eef3ea}
a{color:#176b4b}
:focus-visible{outline:3px solid #dd704b;outline-offset:2px}
.after{margin-top:18px}
footer{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:22px;padding-top:14px;
border-top:1px solid #dce2d8;font-size:.875rem}
footer a,footer [aria-current]{padding:4px 0}
.notice{padding:12px 14px;border-left:4px solid #dd704b;background:#fbeee8}
"""
_STYLE_HASH = base64.b64encode(hashlib.sha256(_STYLE.encode("utf-8")).digest()).decode("ascii")


def _page(
    texts: PageTexts,
    title: str,
    body: str,
    *,
    footer: str = "",
    status: int = 200,
    forward_to: str | None = None,
) -> Response:
    """Render a page that cannot be framed, scripted or cached.

    The referrer policy is same-origin and not no-referrer: with the latter browsers
    send "Origin: null" on the form, and the origin check would refuse everyone.
    """
    refresh = (
        f'<meta http-equiv="refresh" content="0;url={html.escape(forward_to)}">' if forward_to else ""
    )
    return HTMLResponse(
        f"""<!doctype html>
<html lang="{texts.language}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">{refresh}
<title>{title} · DiscourseLens</title><style>{_STYLE}</style></head>
<body><main><p class="brand"><span class="mark" aria-hidden="true">D</span>DiscourseLens</p>
{body}{footer}</main></body></html>""",
        status_code=status,
        headers={
            "Content-Security-Policy": (
                f"default-src 'none'; style-src 'sha256-{_STYLE_HASH}'; form-action 'self'; "
                "base-uri 'none'; frame-ancestors 'none'"
            ),
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "same-origin",
            "Cache-Control": "no-store",
            "Content-Language": texts.language,
            "Vary": "Accept-Language, Cookie",
        },
    )


def _error_page(texts: PageTexts, reason: str, *, status: int = 400) -> Response:
    title = texts("error_title")
    return _page(
        texts,
        title,
        f"""<h1>{title}</h1><p class="notice" role="alert">{texts(reason)}</p>
<p>{texts("error_next")}</p>""",
        status=status,
    )


def _consent_address(language: str, request_token: str) -> str:
    return f"{CONSENT_PATH}?{urlencode({'request': request_token, 'lang': language})}"


def _form_start(texts: PageTexts, request_token: str, csrf: str) -> str:
    """Open the form; the address carries the language so every later page keeps it."""
    return (
        f'<form method="post" action="{CONSENT_PATH}?lang={texts.language}">'
        f'<input type="hidden" name="request" value="{html.escape(request_token)}">'
        f'<input type="hidden" name="csrf" value="{csrf}">'
    )


def _language_switch(texts: PageTexts, request_token: str) -> str:
    items = []
    for language in languages():
        name = html.escape(catalog(language, "connect")["language_name"])
        if language == texts.language:
            items.append(f'<span aria-current="true" lang="{language}">{name}</span>')
        else:
            address = html.escape(_consent_address(language, request_token))
            items.append(f'<a href="{address}" lang="{language}" hreflang="{language}">{name}</a>')
    label = texts("language_switch")
    return f'<footer><nav aria-label="{label}">{" · ".join(items)}</nav></footer>'


def _login_page(
    texts: PageTexts,
    pending: AuthorizationRequest,
    form: str,
    error: str,
    email: str,
    registration_enabled: bool,
) -> tuple[str, str]:
    alert = f'<p class="notice" role="alert">{texts(error)}</p>' if error else ""
    register = (
        f'<p class="hint after">{texts("register_question")} '
        f'<a href="/">{texts("register_link")}</a></p>'
        if registration_enabled
        else ""
    )
    return (
        texts("login_title"),
        f"""<h1>{texts("login_heading")}</h1>
<p>{texts("login_intro", client=texts.client(pending))}</p>{alert}
{form}
<label class="field">{texts("login_email")}<input type="email" name="email"
autocomplete="username" required maxlength="254" value="{html.escape(email[:254])}"></label>
<label class="field">{texts("login_password")}<input type="password" name="password"
autocomplete="current-password" required maxlength="1024"></label>
<div class="actions"><button name="action" value="login">{texts("login_submit")}</button>
<button class="secondary" name="action" value="deny" formnovalidate>{texts("cancel")}</button></div>
</form>{register}""",
    )


def redirect_host(uri: str) -> str:
    return urlsplit(uri).hostname or ""


def is_loopback_url(uri: str) -> bool:
    return _LOOPBACK_REDIRECT.fullmatch(uri) is not None


def _consent_page(
    texts: PageTexts, pending: AuthorizationRequest, form: str, user: dict[str, str]
) -> tuple[str, str]:
    host = redirect_host(pending.redirect_uri)
    if is_loopback_url(pending.redirect_uri):
        destination = texts("consent_return_local", host=host)
        warning = f'<p class="notice">{texts("consent_local_warning")}</p>'
    else:
        destination, warning = html.escape(host), ""
    identity = (
        texts("consent_identity_published", host=redirect_host(pending.client_id))
        if pending.client_source == "cimd"
        else texts("consent_identity_unverified")
    )
    write = (
        f"""<li><input type="checkbox" id="write" name="write" value="on" checked
aria-describedby="write-hint"><label for="write">{texts("permission_write")}
<span class="hint" id="write-hint">{texts("permission_write_hint")}</span></label></li>"""
        if WRITE_SCOPE in pending.scopes
        else ""
    )
    always = '<li><span class="always" aria-hidden="true">✓</span>'
    client = texts.client(pending)
    return (
        texts("consent_title", client=client),
        f"""<h1>{texts("consent_heading", client=client)}</h1>
<p>{texts("consent_intro")}</p>
<dl><dt>{texts("consent_account")}</dt>
<dd>{html.escape(user["name"])} ({html.escape(user["email"])})</dd>
<dt>{texts("consent_return")}</dt><dd><strong>{destination}</strong></dd>
<dt>{texts("consent_identity")}</dt><dd>{identity}</dd></dl>{warning}
{form}
<h2 id="permissions">{texts("consent_permissions")}</h2>
<ul aria-labelledby="permissions">{always}<span>{texts("permission_read")}</span></li>
{always}<span>{texts("permission_analyse")}</span></li>
{write}</ul>
<p class="hint">{texts("consent_privacy")}</p>
<div class="actions"><button name="action" value="allow">{texts("allow")}</button>
<button class="secondary" name="action" value="deny">{texts("cancel")}</button></div></form>""",
    )


def _return_page(
    texts: PageTexts, heading: str, pending: AuthorizationRequest, location: str
) -> Response:
    """Send the browser back to the client from a page instead of an HTTP redirect.

    Chromium applies form-action to every redirect that follows a form post, including
    the ones the client's own callback makes later. Navigating from a page keeps
    form-action at 'self' and does not depend on how the client's callback works.
    """
    title = texts(heading)
    return _page(
        texts,
        title,
        f"""<h1>{title}</h1>
<p role="status">{texts("done_returning", client=texts.client(pending))}</p>
<div class="actions"><a class="button" href="{html.escape(location)}">{texts("done_continue")}</a>
</div>""",
        forward_to=location,
    )
