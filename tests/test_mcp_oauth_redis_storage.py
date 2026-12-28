import asyncio
import base64
import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from pydantic import AnyUrl

os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("REDIS_PORT", "6379")

from mcp.server.auth.provider import AuthorizationParams, TokenError
from mcp.shared.auth import OAuthClientInformationFull

from src.services.mcp.oauth_provider import BrainapiMcpOAuthProvider
from src.utils.credential_cipher import CredentialError


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.hashes = {}
        self.expirations = {}

    def set(self, key, value, ex=None):
        self.values[key] = value
        if ex:
            self.expirations[key] = ex
        return True

    def get(self, key):
        return self.values.get(key)

    def getdel(self, key):
        value = self.get(key)
        self.delete(key)
        return value

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if key in self.values:
                removed += 1
                self.values.pop(key, None)
            if key in self.hashes:
                removed += 1
                self.hashes.pop(key, None)
            self.expirations.pop(key, None)
        return removed

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    def hgetall(self, key):
        return self.hashes.get(key, {})

    def hdel(self, key, field):
        self.hashes.get(key, {}).pop(field, None)

    def expire(self, key, seconds):
        self.expirations[key] = seconds
        return True


def make_provider(redis_client, pat_verifier=lambda _pat: False):
    return BrainapiMcpOAuthProvider(
        issuer_url="https://brainapi.example",
        resource_server_url="https://brainapi.example/mcp",
        valid_scopes=["brainapi"],
        access_token_ttl_seconds=3600,
        refresh_token_ttl_seconds=7200,
        auth_code_ttl_seconds=600,
        redis_client=redis_client,
        pat_verifier=pat_verifier,
    )


class BrainapiMcpOAuthProviderRedisTests(unittest.TestCase):
    def setUp(self):
        key = base64.b64encode(os.urandom(32)).decode()
        self.enterContext(patch.dict(os.environ, {"BRAIN_PAT_ENCRYPTION_KEY": key}))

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
        for key in [*redis.hashes, *redis.values]:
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

        self.assertEqual(query["redirect_uri_provided_explicitly"], ["0"])

    def test_valid_pat_can_be_used_as_bearer_token(self):
        provider = make_provider(FakeRedis(), pat_verifier=lambda pat: pat == "brain-pat")

        access_token = asyncio.run(provider.load_access_token("brain-pat"))

        self.assertIsNotNone(access_token)
        self.assertEqual(access_token.token, "brain-pat")
        self.assertEqual(access_token.client_id, "brainpat")
        self.assertEqual(access_token.scopes, ["brainapi"])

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

        with self.assertRaises(TokenError):
            asyncio.run(recreated.exchange_refresh_token(client, refresh_token, ["brainapi"]))
        self.assertIsNone(asyncio.run(recreated.load_access_token(first_token.access_token)))
        self.assertEqual(
            recreated.get_pat_for_access_token(second_token.access_token),
            "brain-pat",
        )


if __name__ == "__main__":
    unittest.main()
