import asyncio
import base64
import hmac
import json
import logging
import re
import secrets
import time
from urllib.parse import urlencode, urlsplit

from cryptography.fernet import Fernet, InvalidToken
from pydantic import AnyUrl

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

logger = logging.getLogger(__name__)
_FERNET_PREFIX = "gAAAAA"


class BrainapiMcpOAuthProvider(
    OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]
):
    def __init__(
        self,
        *,
        issuer_url: str,
        resource_server_url: str,
        valid_scopes: list[str],
        access_token_ttl_seconds: int,
        refresh_token_ttl_seconds: int | None,
        auth_code_ttl_seconds: int,
        redis_client=None,
        pat_verifier=None,
        default_scopes: list[str] | None = None,
        pat_scope_resolver=None,
        chatgpt_only: bool = False,
        credential_secret: str | None = None,
    ):
        self._issuer_url = issuer_url.rstrip("/")
        self._resource_server_url = resource_server_url.rstrip("/")
        self._valid_scopes = valid_scopes
        self._default_scopes = list(
            default_scopes if default_scopes is not None else valid_scopes
        )
        self._pat_scope_resolver = pat_scope_resolver
        self._access_token_ttl = access_token_ttl_seconds
        self._refresh_token_ttl = refresh_token_ttl_seconds
        self._auth_code_ttl = auth_code_ttl_seconds
        if pat_verifier is None:
            from src.services.mcp.utils import guard_brainpat

            pat_verifier = guard_brainpat
        self._pat_verifier = pat_verifier
        if redis_client is None:
            from src.lib.redis.client import _redis_client

            redis_client = _redis_client.client
        self._redis = redis_client
        self._chatgpt_only = chatgpt_only
        self._credential_cipher = None
        if credential_secret:
            purpose = f"brainapi-mcp-oauth-pat:{self._issuer_url}".encode()
            key = hmac.digest(credential_secret.encode(), purpose, "sha256")
            self._credential_cipher = Fernet(base64.urlsafe_b64encode(key))
        if chatgpt_only and self._credential_cipher is None:
            raise ValueError("Hosted MCP OAuth needs a credential encryption secret")
        if self._credential_cipher:
            self.purge_plaintext_pats()

    def _store_pat(self, key: str, pat: str, ttl: int | None) -> None:
        value = self._credential_cipher.encrypt(pat.encode()).decode() if self._credential_cipher else pat
        self._set_text(key, value, ttl)

    def _as_text(self, value: bytes | str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value

    def _decode_pat(self, value: bytes | str | None, *, key: str | None = None) -> str | None:
        text = self._as_text(value)
        if not text:
            return None
        if self._credential_cipher:
            try:
                return self._credential_cipher.decrypt(text).decode()
            except InvalidToken:
                if key:
                    self._drop_undecryptable_pat(key)
                return None
        return text

    def _load_pat(self, key: str) -> str | None:
        return self._decode_pat(self._get_text(key), key=key)

    def _active_pat(self, pat: str | None) -> str | None:
        # Redis proves this grant was issued, not that its primary key remains
        # active. The verifier checks the current brain registry without a cache.
        if pat and self._pat_verifier(pat):
            return pat
        return None

    def _drop_undecryptable_pat(self, key: str) -> None:
        token = key.rsplit(":", 1)[-1]
        if key.startswith(self._key("access_pat", "")):
            at = self._get_model(self._access_key(token), AccessToken)
            self._delete_access_token(token, at.client_id if at else None)
        elif key.startswith(self._key("refresh_pat", "")):
            self._redis.delete(key, self._refresh_key(token))
        elif key.startswith(self._key("code_pat", "")):
            self._redis.delete(key, self._auth_code_key(token))
        else:
            self._redis.delete(key)

    def _scan_keys(self, pattern: str):
        scan = getattr(self._redis, "scan", None)
        if not callable(scan):
            return
        cursor = 0
        while True:
            cursor, keys = scan(cursor, match=pattern, count=200)
            for key in keys:
                text = self._as_text(key)
                if text:
                    yield text
            if cursor in (0, "0", b"0"):
                break

    def purge_plaintext_pats(self) -> int:
        if self._credential_cipher is None:
            return 0
        removed = 0
        for kind, companion in (
            ("access_pat", "access"),
            ("refresh_pat", "refresh"),
            ("code_pat", "auth_code"),
        ):
            for key in self._scan_keys(self._key(kind, "*")):
                raw = self._get_text(key)
                if raw is None or raw.startswith(_FERNET_PREFIX):
                    continue
                token = key.rsplit(":", 1)[-1]
                if kind == "access_pat":
                    at = self._get_model(self._access_key(token), AccessToken)
                    self._delete_access_token(token, at.client_id if at else None)
                else:
                    self._redis.delete(key, self._key(companion, token))
                removed += 1
        if removed:
            logger.info("Removed %s leftover plaintext MCP PAT records", removed)
        return removed

    def _key(self, *parts: str) -> str:
        return "mcp:oauth:" + ":".join(parts)

    def _get_text(self, key: str) -> str | None:
        value = self._redis.get(key)
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value

    def _set_text(self, key: str, value: str, ttl: int | None = None) -> None:
        self._redis.set(key, value, **({"ex": ttl} if ttl else {}))

    def _set_model(self, key: str, value, ttl: int | None = None) -> None:
        if hasattr(value, "model_dump_json"):
            payload = value.model_dump_json()
        else:
            payload = json.dumps(value)
        self._set_text(key, payload, ttl)

    def _get_model(self, key: str, model_type):
        payload = self._get_text(key)
        if payload is None:
            return None
        if hasattr(model_type, "model_validate_json"):
            return model_type.model_validate_json(payload)
        return model_type(**json.loads(payload))

    def _client_key(self, client_id: str) -> str:
        return self._key("client", client_id)

    def _auth_code_key(self, code: str) -> str:
        return self._key("auth_code", code)

    def _code_pat_key(self, code: str) -> str:
        return self._key("code_pat", code)

    def _access_key(self, token: str) -> str:
        return self._key("access", token)

    def _access_pat_key(self, token: str) -> str:
        return self._key("access_pat", token)

    def _refresh_key(self, token: str) -> str:
        return self._key("refresh", token)

    def _refresh_pat_key(self, token: str) -> str:
        return self._key("refresh_pat", token)

    def _client_access_key(self, client_id: str) -> str:
        return self._key("client_access", client_id)

    def _remember_client_access_token(
        self, client_id: str, access_token: str, ttl: int
    ) -> None:
        key = self._client_access_key(client_id)
        self._redis.sadd(key, access_token)
        self._redis.expire(key, ttl)

    def _client_access_tokens(self, client_id: str) -> list[str]:
        values = self._redis.smembers(self._client_access_key(client_id))
        return [
            value.decode("utf-8") if isinstance(value, bytes) else value
            for value in values
        ]

    def _delete_access_token(self, token: str, client_id: str | None = None) -> None:
        self._redis.delete(self._access_key(token), self._access_pat_key(token))
        if client_id:
            self._redis.srem(self._client_access_key(client_id), token)

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self._get_model(self._client_key(client_id), OAuthClientInformationFull)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        cid = client_info.client_id
        if not cid:
            raise ValueError("client_id required")
        if self._chatgpt_only and (not client_info.redirect_uris or not all(
            self._is_chatgpt_callback(str(uri)) for uri in client_info.redirect_uris
        )):
            raise RegistrationError("invalid_redirect_uri", "Expected a ChatGPT OAuth callback")
        self._set_model(self._client_key(cid), client_info)

    @staticmethod
    def _is_chatgpt_callback(uri: str) -> bool:
        parsed = urlsplit(uri)
        return (
            parsed.scheme == "https"
            and parsed.netloc == "chatgpt.com"
            and not parsed.query
            and not parsed.fragment
            and (
                parsed.path == "/connector_platform_oauth_redirect"
                or re.fullmatch(r"/connector/oauth/[A-Za-z0-9_-]+", parsed.path) is not None
            )
        )

    def consent_request(self, request_id: str, *, consume: bool = False) -> dict | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", request_id):
            return None
        key = self._key("consent", request_id)
        value = self._redis.getdel(key) if consume else self._get_text(key)
        return json.loads(value) if value else None

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if self._chatgpt_only and not self._is_chatgpt_callback(str(params.redirect_uri)):
            raise AuthorizeError(error="invalid_request", error_description="Expected a ChatGPT OAuth callback")
        if params.resource and params.resource.rstrip("/") != self._resource_server_url:
            raise AuthorizeError(
                error="invalid_request",
                error_description="resource must match this MCP server URL",
            )
        scopes = params.scopes
        if scopes is None:
            scopes = list(self._default_scopes)
        for s in scopes:
            if s not in self._valid_scopes:
                raise AuthorizeError(error="invalid_scope", error_description=f"unknown scope: {s}")

        consent_base = f"{self._issuer_url}/mcp-oauth/consent"
        q = {
            "client_id": client.client_id or "",
            "redirect_uri": str(params.redirect_uri),
            "code_challenge": params.code_challenge,
            "redirect_uri_provided_explicitly": "1"
            if params.redirect_uri_provided_explicitly
            else "0",
            "scope": " ".join(scopes),
        }
        if params.resource:
            q["resource"] = params.resource
        if params.state:
            q["state"] = params.state
        request_id = secrets.token_urlsafe(32)
        self._set_model(self._key("consent", request_id), q, self._auth_code_ttl)
        return f"{consent_base}?{urlencode({'request_id': request_id})}"

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        return self._get_model(self._auth_code_key(authorization_code), AuthorizationCode)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        self._redis.delete(self._auth_code_key(authorization_code.code))
        code_pat_key = self._code_pat_key(authorization_code.code)
        brainpat = self._decode_pat(self._redis.getdel(code_pat_key), key=code_pat_key)
        if not await asyncio.to_thread(self._active_pat, brainpat):
            raise TokenError(error="invalid_grant", error_description="Inactive brain credentials")

        access = secrets.token_urlsafe(32)
        refresh = secrets.token_urlsafe(48)
        now = int(time.time())
        exp_access = now + self._access_token_ttl
        exp_refresh = now + self._refresh_token_ttl if self._refresh_token_ttl else None

        at = AccessToken(
            token=access,
            client_id=client.client_id or "",
            scopes=authorization_code.scopes,
            expires_at=exp_access,
            resource=self._resource_server_url,
        )
        access_ttl = max(1, exp_access - now)
        self._set_model(self._access_key(access), at, access_ttl)
        self._store_pat(self._access_pat_key(access), brainpat, access_ttl)
        self._remember_client_access_token(client.client_id or "", access, access_ttl)
        rt = RefreshToken(
            token=refresh,
            client_id=client.client_id or "",
            scopes=authorization_code.scopes,
            expires_at=exp_refresh,
        )
        refresh_ttl = max(1, exp_refresh - now) if exp_refresh else None
        self._set_model(self._refresh_key(refresh), rt, refresh_ttl)
        self._store_pat(self._refresh_pat_key(refresh), brainpat, refresh_ttl)
        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=self._access_token_ttl,
            refresh_token=refresh,
            scope=" ".join(authorization_code.scopes),
        )

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        rt = self._get_model(self._refresh_key(refresh_token), RefreshToken)
        if rt is None or rt.client_id != (client.client_id or ""):
            return None
        return rt

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        refresh_pat_key = self._refresh_pat_key(refresh_token.token)
        brainpat = self._decode_pat(self._redis.getdel(refresh_pat_key), key=refresh_pat_key)
        self._redis.delete(self._refresh_key(refresh_token.token))
        if not await asyncio.to_thread(self._active_pat, brainpat):
            raise TokenError(error="invalid_grant", error_description="Inactive brain credentials")

        client_id = client.client_id or ""
        for token in self._client_access_tokens(client_id):
            self._delete_access_token(token, client_id)
        self._redis.delete(self._client_access_key(client_id))

        access = secrets.token_urlsafe(32)
        new_refresh = secrets.token_urlsafe(48)
        now = int(time.time())
        exp_access = now + self._access_token_ttl
        exp_refresh = now + self._refresh_token_ttl if self._refresh_token_ttl else None

        at = AccessToken(
            token=access,
            client_id=client_id,
            scopes=scopes,
            expires_at=exp_access,
            resource=self._resource_server_url,
        )
        access_ttl = max(1, exp_access - now)
        self._set_model(self._access_key(access), at, access_ttl)
        self._store_pat(self._access_pat_key(access), brainpat, access_ttl)
        self._remember_client_access_token(client_id, access, access_ttl)
        rt = RefreshToken(
            token=new_refresh,
            client_id=client_id,
            scopes=scopes,
            expires_at=exp_refresh,
        )
        refresh_ttl = max(1, exp_refresh - now) if exp_refresh else None
        self._set_model(self._refresh_key(new_refresh), rt, refresh_ttl)
        self._store_pat(self._refresh_pat_key(new_refresh), brainpat, refresh_ttl)
        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=self._access_token_ttl,
            refresh_token=new_refresh,
            scope=" ".join(scopes),
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        at = self._get_model(self._access_key(token), AccessToken)
        if at is None:
            if await asyncio.to_thread(self._active_pat, token):
                scopes = list(self._default_scopes)
                if self._pat_scope_resolver is not None:
                    resolved = self._pat_scope_resolver(token)
                    if resolved is not None:
                        scopes = list(resolved)
                return AccessToken(
                    token=token,
                    client_id="brainpat",
                    scopes=scopes,
                    expires_at=None,
                    resource=self._resource_server_url,
                )
            return None
        if at.expires_at and at.expires_at < int(time.time()):
            self._delete_access_token(token, at.client_id)
            return None
        if at.resource != self._resource_server_url:
            return None
        if not await asyncio.to_thread(self.get_pat_for_access_token, token):
            self._delete_access_token(token, at.client_id)
            return None
        return at

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        if isinstance(token, AccessToken):
            self._delete_access_token(token.token, token.client_id)
        else:
            self._redis.delete(
                self._refresh_key(token.token),
                self._refresh_pat_key(token.token),
            )

    def get_pat_for_access_token(self, token: str) -> str | None:
        key = self._access_pat_key(token)
        return self._active_pat(self._load_pat(key))

    def introspect_bearer(self, token: str) -> dict:
        token = (token or "").strip()
        if not token:
            return {"active": False}
        at = self._get_model(self._access_key(token), AccessToken)
        if at is None:
            return {"active": False}
        if at.expires_at and at.expires_at < int(time.time()):
            self._delete_access_token(token, at.client_id)
            return {"active": False}
        if at.resource != self._resource_server_url:
            return {"active": False}
        pat = self.get_pat_for_access_token(token)
        if not pat:
            self._delete_access_token(token, at.client_id)
            return {"active": False}
        return {"active": True, "token_type": "oauth", "pat": pat}

    def issue_auth_code(
        self,
        *,
        client_id: str,
        redirect_uri: AnyUrl,
        redirect_uri_provided_explicitly: bool = True,
        code_challenge: str,
        scopes: list[str],
        resource: str | None,
        state: str | None,
        brainpat: str,
    ) -> str:
        code = secrets.token_urlsafe(48)
        ac = AuthorizationCode(
            code=code,
            scopes=scopes,
            expires_at=time.time() + self._auth_code_ttl,
            client_id=client_id,
            code_challenge=code_challenge,
            redirect_uri=redirect_uri,
            redirect_uri_provided_explicitly=redirect_uri_provided_explicitly,
            resource=resource,
        )
        self._set_model(self._auth_code_key(code), ac, self._auth_code_ttl)
        self._store_pat(self._code_pat_key(code), brainpat, self._auth_code_ttl)
        return code

    def redirect_after_consent(
        self,
        *,
        redirect_uri: str,
        code: str,
        state: str | None,
    ) -> str:
        params: dict[str, str] = {"code": code}
        if state:
            params["state"] = state
        return construct_redirect_uri(redirect_uri, **params)
