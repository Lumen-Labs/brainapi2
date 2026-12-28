import asyncio
import base64
import hashlib
import hmac
import os
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

from cryptography.fernet import Fernet
from pydantic import AnyHttpUrl, AnyUrl
from starlette.testclient import TestClient

os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("REDIS_PORT", "6379")

from mcp.server import FastMCP
from mcp.server.auth.provider import AuthorizationParams, TokenError
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from mcp.shared.auth import OAuthClientInformationFull

from src.services.mcp.oauth_provider import BrainapiMcpOAuthProvider
from src.utils.credential_cipher import CredentialError

CALLBACK = "https://mcp-client.example/oauth/callback"
ISSUER = "https://brainapi.example"
RESOURCE = "https://brainapi.example/mcp"


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.sets = {}
        self.expirations = {}

    def set(self, key, value, ex=None):
        self.values[key] = value
        if ex:
            self.expirations[key] = ex
        return True

    def get(self, key):
        return self.values.get(key)

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if key in self.values:
                removed += 1
                self.values.pop(key, None)
            if key in self.sets:
                removed += 1
                self.sets.pop(key, None)
            self.expirations.pop(key, None)
        return removed

    def hset(self, key, field, value):
        self.sets.setdefault(key, {})[field] = value

    def hgetall(self, key):
        return self.sets.get(key, {})

    def hdel(self, key, field):
        self.sets.get(key, {}).pop(field, None)

    def expire(self, key, seconds):
        self.expirations[key] = seconds
        return True

    def getdel(self, key):
        self.expirations.pop(key, None)
        return self.values.pop(key, None)

    def scan(self, cursor=0, match=None, count=100):
        import fnmatch

        keys = list(self.values)
        if match:
            keys = [key for key in keys if fnmatch.fnmatch(key, match)]
        return 0, keys


def make_provider(
    redis_client,
    pat_verifier=lambda pat: pat in {"brain-pat", "team-brain-pat", "private-brain-pat"},
    valid_scopes=None,
    default_scopes=None,
    pat_scope_resolver=None,
    chatgpt_only=False,
    credential_secret=None,
):
    return BrainapiMcpOAuthProvider(
        issuer_url="https://brainapi.example",
        resource_server_url="https://brainapi.example/mcp",
        valid_scopes=valid_scopes or ["brainapi"],
        default_scopes=default_scopes,
        access_token_ttl_seconds=3600,
        refresh_token_ttl_seconds=7200,
        auth_code_ttl_seconds=600,
        redis_client=redis_client,
        pat_verifier=pat_verifier,
        pat_scope_resolver=pat_scope_resolver,
        chatgpt_only=chatgpt_only,
        credential_secret=credential_secret,
    )


def _client_info(client_id="client-1"):
    return OAuthClientInformationFull(
        client_id=client_id,
        redirect_uris=[AnyUrl(CALLBACK)],
    )


def _mint_oauth_token(redis_client, credential_secret=None, brainpat="brain-pat"):
    provider = make_provider(redis_client, credential_secret=credential_secret)
    client = _client_info()
    asyncio.run(provider.register_client(client))
    code = provider.issue_auth_code(
        client_id=client.client_id,
        redirect_uri=AnyUrl(CALLBACK),
        code_challenge="challenge",
        scopes=["brainapi"],
        resource=RESOURCE,
        state=None,
        brainpat=brainpat,
    )
    auth_code = asyncio.run(provider.load_authorization_code(client, code))
    token = asyncio.run(provider.exchange_authorization_code(client, auth_code))
    return provider, client, token


def _mcp_http(provider):
    mcp = FastMCP(
        "brainapi-mcp-test",
        stateless_http=True,
        auth_server_provider=provider,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(ISSUER),
            resource_server_url=AnyHttpUrl(RESOURCE),
            client_registration_options=ClientRegistrationOptions(
                enabled=True,
                valid_scopes=["brainapi"],
                default_scopes=["brainapi"],
            ),
        ),
    )
    return TestClient(mcp.streamable_http_app())


def _post_mcp(http, access_token):
    return http.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
    )


class BrainapiMcpOAuthProviderRedisTests(unittest.TestCase):
    def test_encrypted_records_and_lookup_keys_do_not_disclose_credentials(self):
        redis = FakeRedis()
        provider = make_provider(redis)
        client = OAuthClientInformationFull(
            client_id="private-client-id",
            client_secret="private-client-secret",
            redirect_uris=[AnyUrl("https://example.com/callback")],
        )
        asyncio.run(provider.register_client(client))
        code = provider.issue_auth_code(
            client_id=client.client_id,
            redirect_uri=client.redirect_uris[0],
            code_challenge="private-challenge",
            scopes=["brainapi"],
            resource=None,
            state=None,
            brainpat="private-brain-pat",
        )
        stored = repr(vars(redis))
        self.assertEqual(asyncio.run(provider.get_client(client.client_id)), client)
        grant = asyncio.run(provider.load_authorization_code(client, code))
        token = asyncio.run(provider.exchange_authorization_code(client, grant))
        with self.assertRaises(TokenError):
            asyncio.run(provider.exchange_authorization_code(client, grant))
        stored += repr(vars(redis))
        for value in [
            client.client_id,
            client.client_secret,
            "private-challenge",
            "private-brain-pat",
            code,
            token.access_token,
            token.refresh_token,
        ]:
            self.assertNotIn(value, stored)
        for key in [*redis.sets, *redis.values]:
            self.assertTrue(key.startswith("mcp:secure-oauth:v2:"))
        access_key = provider._access_key(token.access_token)
        self.assertEqual(redis.expirations[access_key], 3600)
        self.assertEqual(
            redis.expirations[provider._refresh_key(token.refresh_token)], 7200
        )
        self.assertEqual(
            provider._client_access_tokens(client.client_id), [token.access_token]
        )
        access = asyncio.run(provider.load_access_token(token.access_token))
        asyncio.run(provider.revoke_token(access))
        self.assertEqual(provider._client_access_tokens(client.client_id), [])
        self.assertIsNone(provider.get_pat_for_access_token(token.access_token))

    def test_legacy_and_tampered_records_fail_closed(self):
        redis = FakeRedis()
        provider = make_provider(redis)
        redis.set("mcp:oauth:access_pat:old", "legacy-pat")
        self.assertIsNone(provider.get_pat_for_access_token("old"))
        source = provider._access_pat_key("first")
        destination = provider._access_pat_key("second")
        provider._set_text(source, "brain-pat")
        redis.set(destination, redis.get(source).encode())
        with self.assertRaises(CredentialError):
            provider.get_pat_for_access_token("second")
        redis.set(source, "legacy-pat")
        with self.assertRaises(CredentialError):
            provider.get_pat_for_access_token("first")
        with (
            patch.dict(os.environ, {"BRAIN_PAT_ENCRYPTION_KEY": ""}),
            self.assertRaises(CredentialError),
        ):
            make_provider(redis).get_pat_for_access_token("first")

    def test_authorization_code_exchange_survives_provider_recreation(self):
        redis_client = FakeRedis()
        issuer = make_provider(redis_client)
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
        )
        asyncio.run(issuer.register_client(client))

        code = issuer.issue_auth_code(
            client_id="client-1",
            redirect_uri=AnyUrl("https://claude.ai/api/mcp/auth_callback"),
            code_challenge="challenge",
            scopes=["brainapi"],
            resource="https://brainapi.example/mcp",
            state="state",
            brainpat="brain-pat",
        )

        recreated = make_provider(redis_client)
        loaded_client = asyncio.run(recreated.get_client("client-1"))
        loaded_code = asyncio.run(recreated.load_authorization_code(loaded_client, code))
        token = asyncio.run(recreated.exchange_authorization_code(loaded_client, loaded_code))

        self.assertEqual(recreated.get_pat_for_access_token(token.access_token), "brain-pat")
        self.assertIsNone(asyncio.run(recreated.load_authorization_code(loaded_client, code)))
        self.assertIsNotNone(asyncio.run(recreated.load_access_token(token.access_token)))

    def test_authorization_code_preserves_implicit_redirect_uri(self):
        redis_client = FakeRedis()
        provider = make_provider(redis_client)

        code = provider.issue_auth_code(
            client_id="client-1",
            redirect_uri=AnyUrl("https://claude.ai/api/mcp/auth_callback"),
            redirect_uri_provided_explicitly=False,
            code_challenge="challenge",
            scopes=["brainapi"],
            resource="https://brainapi.example/mcp",
            state="state",
            brainpat="brain-pat",
        )
        auth_code = asyncio.run(provider.load_authorization_code(None, code))

        self.assertFalse(auth_code.redirect_uri_provided_explicitly)

    def test_authorize_carries_redirect_uri_explicitness_to_consent(self):
        provider = make_provider(FakeRedis())
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
        )
        params = AuthorizationParams(
            state="state",
            scopes=["brainapi"],
            code_challenge="challenge",
            redirect_uri=AnyUrl("https://claude.ai/api/mcp/auth_callback"),
            redirect_uri_provided_explicitly=False,
            resource="https://brainapi.example/mcp",
        )

        url = asyncio.run(provider.authorize(client, params))
        query = parse_qs(urlparse(url).query)
        pending = provider.consent_request(query["request_id"][0])

        self.assertEqual(list(query), ["request_id"])
        self.assertEqual(pending["redirect_uri_provided_explicitly"], "0")

    def test_valid_pat_can_be_used_as_bearer_token(self):
        provider = make_provider(FakeRedis(), pat_verifier=lambda pat: pat == "brain-pat")

        access_token = asyncio.run(provider.load_access_token("brain-pat"))

        self.assertIsNotNone(access_token)
        self.assertEqual(access_token.token, "brain-pat")
        self.assertEqual(access_token.client_id, "brainpat")
        self.assertEqual(access_token.scopes, ["brainapi"])

    def test_raw_pat_does_not_receive_verification_scope_by_default(self):
        provider = make_provider(
            FakeRedis(),
            pat_verifier=lambda pat: pat == "brain-pat",
            valid_scopes=["brainapi", "verification"],
            default_scopes=["brainapi"],
        )
        access_token = asyncio.run(provider.load_access_token("brain-pat"))
        self.assertIsNotNone(access_token)
        self.assertEqual(access_token.scopes, ["brainapi"])
        self.assertNotIn("verification", access_token.scopes)

    def test_authorize_without_requested_scopes_uses_defaults(self):
        provider = make_provider(
            FakeRedis(),
            valid_scopes=["brainapi", "verification"],
            default_scopes=["brainapi"],
        )
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
        )
        params = AuthorizationParams(
            state="state",
            scopes=None,
            code_challenge="challenge",
            redirect_uri=AnyUrl("https://claude.ai/api/mcp/auth_callback"),
            redirect_uri_provided_explicitly=True,
            resource="https://brainapi.example/mcp",
        )
        url = asyncio.run(provider.authorize(client, params))
        query = parse_qs(urlparse(url).query)
        pending = provider.consent_request(query["request_id"][0])
        self.assertEqual(pending["scope"], "brainapi")

    def test_invalid_pat_is_not_accepted_as_bearer_token(self):
        provider = make_provider(FakeRedis(), pat_verifier=lambda _pat: False)

        self.assertIsNone(asyncio.run(provider.load_access_token("bad-pat")))

    def test_refresh_exchange_survives_provider_recreation_and_revokes_old_access_token(self):
        redis_client = FakeRedis()
        provider = make_provider(redis_client)
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
        )
        asyncio.run(provider.register_client(client))
        code = provider.issue_auth_code(
            client_id="client-1",
            redirect_uri=AnyUrl("https://claude.ai/api/mcp/auth_callback"),
            code_challenge="challenge",
            scopes=["brainapi"],
            resource="https://brainapi.example/mcp",
            state=None,
            brainpat="brain-pat",
        )
        auth_code = asyncio.run(provider.load_authorization_code(client, code))
        first_token = asyncio.run(provider.exchange_authorization_code(client, auth_code))

        recreated = make_provider(redis_client)
        refresh_token = asyncio.run(
            recreated.load_refresh_token(client, first_token.refresh_token)
        )
        second_token = asyncio.run(
            recreated.exchange_refresh_token(client, refresh_token, ["brainapi"])
        )

        self.assertIsNone(asyncio.run(recreated.load_access_token(first_token.access_token)))
        self.assertEqual(
            recreated.get_pat_for_access_token(second_token.access_token),
            "brain-pat",
        )

    def test_chatgpt_only_rejects_non_connector_redirect(self):
        from mcp.server.auth.provider import AuthorizeError, RegistrationError

        provider = make_provider(FakeRedis(), chatgpt_only=True, credential_secret="secret")
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://mcp-client.example/oauth/callback")],
        )
        with self.assertRaises(RegistrationError):
            asyncio.run(provider.register_client(client))
        hosted = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://chatgpt.com/connector_platform_oauth_redirect")],
        )
        asyncio.run(provider.register_client(hosted))
        params = AuthorizationParams(
            state="state",
            scopes=["brainapi"],
            code_challenge="challenge",
            redirect_uri=AnyUrl("https://mcp-client.example/oauth/callback"),
            redirect_uri_provided_explicitly=True,
            resource="https://brainapi.example/mcp",
        )
        with self.assertRaises(AuthorizeError):
            asyncio.run(provider.authorize(hosted, params))

    def test_chatgpt_only_requires_credential_secret(self):
        with self.assertRaises(ValueError):
            make_provider(FakeRedis(), chatgpt_only=True)

    def test_stored_pat_is_encrypted_when_secret_is_set(self):
        redis_client = FakeRedis()
        provider = make_provider(redis_client, credential_secret="secret")
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://mcp-client.example/oauth/callback")],
        )
        asyncio.run(provider.register_client(client))
        code = provider.issue_auth_code(
            client_id="client-1",
            redirect_uri=AnyUrl("https://mcp-client.example/oauth/callback"),
            code_challenge="challenge",
            scopes=["brainapi"],
            resource="https://brainapi.example/mcp",
            state=None,
            brainpat="brain-pat",
        )
        raw = redis_client.get(provider._code_pat_key(code))
        self.assertNotEqual(raw, "brain-pat")
        auth_code = asyncio.run(provider.load_authorization_code(client, code))
        token = asyncio.run(provider.exchange_authorization_code(client, auth_code))
        self.assertEqual(provider.get_pat_for_access_token(token.access_token), "brain-pat")
        stored_access = redis_client.get(provider._access_pat_key(token.access_token))
        self.assertNotEqual(stored_access, "brain-pat")

    def test_load_access_token_rejects_resource_mismatch(self):
        redis_client = FakeRedis()
        provider = make_provider(redis_client)
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://mcp-client.example/oauth/callback")],
        )
        asyncio.run(provider.register_client(client))
        code = provider.issue_auth_code(
            client_id="client-1",
            redirect_uri=AnyUrl("https://mcp-client.example/oauth/callback"),
            code_challenge="challenge",
            scopes=["brainapi"],
            resource="https://brainapi.example/mcp",
            state=None,
            brainpat="brain-pat",
        )
        auth_code = asyncio.run(provider.load_authorization_code(client, code))
        token = asyncio.run(provider.exchange_authorization_code(client, auth_code))
        provider._resource_server_url = "https://other.example/mcp"
        self.assertIsNone(asyncio.run(provider.load_access_token(token.access_token)))

    def test_consent_request_is_single_use(self):
        provider = make_provider(FakeRedis())
        client = OAuthClientInformationFull(
            client_id="client-1",
            redirect_uris=[AnyUrl("https://mcp-client.example/oauth/callback")],
        )
        params = AuthorizationParams(
            state="state",
            scopes=["brainapi"],
            code_challenge="challenge",
            redirect_uri=AnyUrl("https://mcp-client.example/oauth/callback"),
            redirect_uri_provided_explicitly=True,
            resource="https://brainapi.example/mcp",
        )
        url = asyncio.run(provider.authorize(client, params))
        request_id = parse_qs(urlparse(url).query)["request_id"][0]
        self.assertIsNotNone(provider.consent_request(request_id))
        consumed = provider.consent_request(request_id, consume=True)
        self.assertEqual(consumed["client_id"], "client-1")
        self.assertIsNone(provider.consent_request(request_id))
        self.assertIsNone(provider.consent_request("not-a-valid-id"))

    def test_fernet_key_is_hmac_sha256_of_secret_and_issuer(self):
        redis_client = FakeRedis()
        provider = make_provider(redis_client, credential_secret="secret")
        purpose = b"brainapi-mcp-oauth-pat:https://brainapi.example"
        key = hmac.digest(b"secret", purpose, "sha256")
        expected = Fernet(base64.urlsafe_b64encode(key))
        token = expected.encrypt(b"brain-pat")
        self.assertEqual(provider._credential_cipher.decrypt(token), b"brain-pat")

    def test_plaintext_pat_from_unencrypted_image_is_ignored_and_mcp_returns_401(self):
        redis_client = FakeRedis()
        _, client, token = _mint_oauth_token(FakeRedis())
        # Legacy plaintext records are never read from the old namespace.
        redis_client.set(f"mcp:oauth:access_pat:{token.access_token}", "brain-pat")
        redis_client.set(f"mcp:oauth:refresh_pat:{token.refresh_token}", "brain-pat")
        upgraded = make_provider(redis_client, credential_secret="secret")
        self.assertIsNone(asyncio.run(upgraded.load_access_token(token.access_token)))
        self.assertIsNone(upgraded.get_pat_for_access_token(token.access_token))
        self.assertIsNone(
            asyncio.run(upgraded.load_refresh_token(client, token.refresh_token))
        )
        with self.assertRaises(TokenError) as raised:
            asyncio.run(
                upgraded.exchange_refresh_token(
                    client,
                    type("RT", (), {"token": token.refresh_token, "client_id": client.client_id})(),
                    ["brainapi"],
                )
            )
        self.assertEqual(raised.exception.error, "invalid_grant")

        with _mcp_http(upgraded) as http:
            response = _post_mcp(http, token.access_token)
        self.assertEqual(response.status_code, 401)

    def test_decrypt_failure_deletes_plaintext_pat_without_startup_purge(self):
        redis_client = FakeRedis()
        provider, _client, token = _mint_oauth_token(redis_client)
        access_pat_key = provider._access_pat_key(token.access_token)
        self.assertEqual(provider._get_text(access_pat_key), "brain-pat")
        purpose = b"brainapi-mcp-oauth-pat:https://brainapi.example"
        key = hmac.digest(b"secret", purpose, "sha256")
        provider._credential_cipher = Fernet(base64.urlsafe_b64encode(key))

        self.assertIsNone(asyncio.run(provider.load_access_token(token.access_token)))
        self.assertIsNone(redis_client.get(access_pat_key))
        self.assertIsNone(redis_client.get(provider._access_key(token.access_token)))
        self.assertIsNone(provider.get_pat_for_access_token(token.access_token))

        with _mcp_http(provider) as http:
            response = _post_mcp(http, token.access_token)
        self.assertEqual(response.status_code, 401)

    def test_wrong_key_ciphertext_is_deleted_on_use(self):
        redis_client = FakeRedis()
        provider, _client, token = _mint_oauth_token(redis_client, credential_secret="secret-a")
        access_pat_key = provider._access_pat_key(token.access_token)
        stored = redis_client.get(access_pat_key)
        self.assertTrue(stored.startswith("v1:"))
        self.assertTrue(provider._get_text(access_pat_key).startswith("gAAAAA"))

        other = make_provider(redis_client, credential_secret="secret-b")
        self.assertEqual(redis_client.get(access_pat_key), stored)
        self.assertIsNone(asyncio.run(other.load_access_token(token.access_token)))
        self.assertIsNone(redis_client.get(access_pat_key))
        self.assertIsNone(redis_client.get(provider._access_key(token.access_token)))

        with _mcp_http(other) as http:
            response = _post_mcp(http, token.access_token)
        self.assertEqual(response.status_code, 401)

    def test_legacy_hosted_grants_survive_storage_migration_with_ttl(self):
        from scripts.migrate_brain_pats import _apply_redis, _plan_redis

        original, client, token = _mint_oauth_token(FakeRedis(), credential_secret="secret")
        legacy = {}
        for kind, identifier in [
            ("client", client.client_id),
            ("access", token.access_token),
            ("access_pat", token.access_token),
            ("refresh", token.refresh_token),
            ("refresh_pat", token.refresh_token),
        ]:
            legacy[f"mcp:oauth:{kind}:{identifier}"] = original._get_text(
                original._key(kind, identifier)
            ).encode()
        legacy[f"mcp:oauth:client_access:{client.client_id}"] = {token.access_token.encode()}

        redis = MagicMock()
        redis.scan_iter.side_effect = lambda match, count: [
            key.encode() for key in legacy if key.startswith(match[:-1])
        ]
        redis.smembers.side_effect = redis.get.side_effect = legacy.get
        redis.pttl.return_value = 42000
        redis.exists.return_value = False
        target = FakeRedis()
        pipeline = redis.pipeline.return_value.__enter__.return_value
        pipeline.set.side_effect = target.set
        pipeline.hset.side_effect = lambda key, mapping: target.sets.update({key: mapping})
        pipeline.delete.side_effect = legacy.pop
        with patch("scripts.migrate_brain_pats.time.time_ns", return_value=1000000000):
            plan = _plan_redis(redis, rekey=False)
        self.assertEqual(len(plan), 6)
        redis.pipeline.assert_not_called()
        _apply_redis(redis, plan)
        self.assertFalse(legacy)
        self.assertEqual(pipeline.pexpireat.call_count, 6)
        self.assertTrue(all(call.args[1] == 43000 for call in pipeline.pexpireat.call_args_list))
        migrated = make_provider(target, credential_secret="secret")
        self.assertEqual(asyncio.run(migrated.get_client(client.client_id)), client)
        self.assertEqual(migrated._client_access_tokens(client.client_id), [token.access_token])
        self.assertEqual(migrated.get_pat_for_access_token(token.access_token), "brain-pat")
        refresh = asyncio.run(migrated.load_refresh_token(client, token.refresh_token))
        fresh = asyncio.run(migrated.exchange_refresh_token(client, refresh, ["brainapi"]))
        self.assertEqual(migrated.get_pat_for_access_token(fresh.access_token), "brain-pat")
        self.assertIsNone(migrated.get_pat_for_access_token(token.access_token))

    def test_encrypted_pats_survive_plaintext_cleanup(self):
        redis_client = FakeRedis()
        provider, _client, token = _mint_oauth_token(redis_client, credential_secret="secret")
        access_pat_key = provider._access_pat_key(token.access_token)
        stored = redis_client.get(access_pat_key)
        self.assertTrue(stored.startswith("v1:"))
        self.assertTrue(provider._get_text(access_pat_key).startswith("gAAAAA"))

        recreated = make_provider(redis_client, credential_secret="secret")
        self.assertEqual(redis_client.get(access_pat_key), stored)
        self.assertIsNotNone(asyncio.run(recreated.load_access_token(token.access_token)))
        self.assertEqual(recreated.get_pat_for_access_token(token.access_token), "brain-pat")

    def test_rotated_pat_invalidates_delegated_grants_and_refresh(self):
        redis = FakeRedis()
        _, client, token = _mint_oauth_token(redis, credential_secret="secret")
        registry = {"brain-pat": ["brainapi"]}
        provider = make_provider(
            redis, credential_secret="secret", pat_scope_resolver=registry.get
        )
        self.assertTrue(provider.introspect_bearer(token.access_token)["active"])
        refresh = asyncio.run(provider.load_refresh_token(client, token.refresh_token))
        registry.clear()
        self.assertEqual(provider.introspect_bearer(token.access_token), {"active": False})
        self.assertIsNone(asyncio.run(provider.load_access_token(token.access_token)))
        with self.assertRaises(TokenError):
            asyncio.run(provider.exchange_refresh_token(client, refresh, ["brainapi"]))

    def test_refresh_cannot_escalate_granted_scopes(self):
        provider, client, token = _mint_oauth_token(FakeRedis(), credential_secret="secret")
        refresh = asyncio.run(provider.load_refresh_token(client, token.refresh_token))
        with self.assertRaises(TokenError):
            asyncio.run(provider.exchange_refresh_token(client, refresh, ["verification"]))

    def test_introspect_bearer_returns_mapped_pat_hash(self):
        redis_client = FakeRedis()
        provider, _client, token = _mint_oauth_token(
            redis_client, credential_secret="secret", brainpat="team-brain-pat"
        )
        self.assertEqual(
            provider.introspect_bearer(token.access_token),
            {"active": True, "pat_hash": hashlib.sha256(b"team-brain-pat").hexdigest()},
        )

    def test_introspect_bearer_ignores_raw_pats_and_unknown_tokens(self):
        provider, _client, token = _mint_oauth_token(FakeRedis(), credential_secret="secret")
        self.assertEqual(provider.introspect_bearer("brain-pat"), {"active": False})
        self.assertEqual(provider.introspect_bearer("not-a-token"), {"active": False})
        self.assertEqual(provider.introspect_bearer(""), {"active": False})
        self.assertEqual(provider.introspect_bearer(token.refresh_token), {"active": False})

    def test_introspect_bearer_inactive_when_encrypted_pat_missing(self):
        redis_client = FakeRedis()
        provider, _client, token = _mint_oauth_token(
            redis_client, credential_secret="secret"
        )
        redis_client.delete(provider._access_pat_key(token.access_token))
        self.assertEqual(provider.introspect_bearer(token.access_token), {"active": False})
        self.assertIsNone(redis_client.get(provider._access_key(token.access_token)))


def _import_mcp_app():
    import sys
    from unittest.mock import MagicMock, patch

    from starlette.applications import Starlette

    class _Passthrough:
        def __init__(self, app, **_kwargs):
            self.app = app

        async def __call__(self, scope, receive, send):
            await self.app(scope, receive, send)

    if "src.services.mcp.app" in sys.modules:
        import src.services.mcp.app as mcp_app

        return mcp_app

    main = MagicMock()
    main.oauth_provider = None
    main.mcp = MagicMock()
    main.mcp.streamable_http_app.return_value = Starlette()
    main.auth_principal_var = MagicMock()
    main.auth_scopes_var = MagicMock()
    main.auth_token_var = MagicMock()
    tracing_mw = MagicMock()
    tracing_mw.TraceMiddleware = _Passthrough
    loader_mod = MagicMock()
    loader = MagicMock()
    loader.load_all.return_value = {}
    loader.loaded_plugins = {}
    loader_mod.PluginLoader.return_value = loader
    paths_mod = MagicMock()
    paths_mod.plugin_search_dirs.return_value = ["/tmp"]
    stubs = {
        "src.services.mcp.main": main,
        "src.lib.tracing.middleware": tracing_mw,
        "src.lib.tracing.runtime": MagicMock(),
        "src.lib.disable_langchain_tracing": MagicMock(),
        "src.core.plugins.context": MagicMock(),
        "src.core.plugins.loader": loader_mod,
        "src.core.plugins.paths": paths_mod,
    }
    stubs = {name: mod for name, mod in stubs.items() if name not in sys.modules}
    with patch.dict(sys.modules, stubs):
        import src.services.mcp.app as mcp_app

        return mcp_app


class McpOAuthIntrospectRouteTests(unittest.TestCase):
    def setUp(self):
        self._env = {
            key: os.environ.get(key)
            for key in ("INTERNAL_INTROSPECT_SECRET", "BRAINAPI_KEY_AUTH_SECRET", "USAGE_CONTEXT_SECRET")
        }

    def tearDown(self):
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _client(self, provider, secret="introspect-secret" * 2):
        if secret is None:
            os.environ.pop("INTERNAL_INTROSPECT_SECRET", None)
            os.environ.pop("BRAINAPI_KEY_AUTH_SECRET", None)
            os.environ.pop("USAGE_CONTEXT_SECRET", None)
        else:
            os.environ["INTERNAL_INTROSPECT_SECRET"] = secret
        mcp_app = _import_mcp_app()
        mcp_app.oauth_provider = provider
        from starlette.applications import Starlette

        return TestClient(Starlette(routes=mcp_app._custom_routes)), mcp_app

    def _headers(self, token, secret="introspect-secret" * 2):
        headers = {"Authorization": f"Bearer {token}"}
        if secret is not None:
            headers["X-Internal-Introspect-Secret"] = secret
        return headers

    def test_app_route_returns_mapped_pat_hash(self):
        provider, _client, token = _mint_oauth_token(
            FakeRedis(), credential_secret="secret"
        )
        http, _app = self._client(provider)
        mapped = http.post(
            "/internal/mcp-oauth/introspect",
            headers=self._headers(token.access_token),
        )
        self.assertEqual(mapped.status_code, 200)
        self.assertEqual(mapped.headers.get("cache-control"), "no-store")
        self.assertEqual(
            mapped.json(),
            {"active": True, "pat_hash": hashlib.sha256(b"brain-pat").hexdigest()},
        )
        unknown = http.post(
            "/internal/mcp-oauth/introspect",
            headers=self._headers("not-oauth"),
        )
        self.assertEqual(unknown.status_code, 200)
        self.assertEqual(unknown.json(), {"active": False})
        get = http.get(
            "/internal/mcp-oauth/introspect",
            headers=self._headers(token.access_token),
        )
        self.assertEqual(get.status_code, 405)

    def test_app_route_uses_billing_fallback_and_rejects_duplicate_or_weak_secrets(self):
        provider, _, token = _mint_oauth_token(FakeRedis(), credential_secret="secret")
        http, _ = self._client(provider, secret=None)
        path = "/internal/mcp-oauth/introspect"
        os.environ["USAGE_CONTEXT_SECRET"] = "unused" * 7
        os.environ["BRAINAPI_KEY_AUTH_SECRET"] = "introspect-secret" * 2
        headers = self._headers(token.access_token)
        self.assertEqual(http.post(path, headers=headers).status_code, 200)
        duplicate = list(headers.items()) + [("X-Internal-Introspect-Secret", "second")]
        self.assertEqual(http.post(path, headers=duplicate).status_code, 401)
        os.environ["INTERNAL_INTROSPECT_SECRET"] = "short"
        weak = self._headers(token.access_token, secret="short")
        self.assertEqual(http.post(path, headers=weak).status_code, 401)
        self.assertEqual(http.post(path, headers=headers).status_code, 401)

    def test_app_route_missing_secret_is_401(self):
        provider, _client, token = _mint_oauth_token(
            FakeRedis(), credential_secret="secret"
        )
        http, _app = self._client(provider, secret=None)
        resp = http.post(
            "/internal/mcp-oauth/introspect",
            headers=self._headers(token.access_token, secret="anything"),
        )
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")

    def test_app_route_wrong_secret_is_401(self):
        provider, _client, token = _mint_oauth_token(
            FakeRedis(), credential_secret="secret"
        )
        http, _app = self._client(provider)
        resp = http.post(
            "/internal/mcp-oauth/introspect",
            headers=self._headers(token.access_token, secret="wrong-secret"),
        )
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.json(), {"error": "unauthorized"})
        missing = http.post(
            "/internal/mcp-oauth/introspect",
            headers={"Authorization": f"Bearer {token.access_token}"},
        )
        self.assertEqual(missing.status_code, 401)

    def test_app_route_non_ascii_secret_is_401(self):
        provider, _client, token = _mint_oauth_token(
            FakeRedis(), credential_secret="secret"
        )
        http, _app = self._client(provider)
        resp = http.post(
            "/internal/mcp-oauth/introspect",
            headers={
                "Authorization": f"Bearer {token.access_token}",
                "X-Internal-Introspect-Secret": "caf\xe9".encode("latin-1"),
            },
        )
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")
        self.assertEqual(resp.json(), {"error": "unauthorized"})


if __name__ == "__main__":
    unittest.main()
