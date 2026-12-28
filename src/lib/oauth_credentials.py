"""Authenticated Redis records for MCP grants and client registrations."""

from src.utils.credential_cipher import CredentialCipher

PREFIX = "mcp:secure-oauth:v2:"
LEGACY_PREFIX = "mcp:oauth:"
PAT_LINKS = {"access_pat": "access", "code_pat": "auth_code", "refresh_pat": "refresh"}
KINDS = {"consent", "client", "client_access", *PAT_LINKS, *PAT_LINKS.values()}


class OAuthStorage(CredentialCipher):
    def __init__(self):
        super().__init__("mcp-oauth-v2")

    def key(self, kind: str, identifier: str) -> str:
        # Redis names appear in diagnostics. Never use raw grant or client IDs.
        digest = self.fingerprint(f"{kind}:{identifier}")
        return f"{PREFIX}{kind}:{digest}"

    def access_member(self, key: str, token: str) -> tuple[str, str]:
        field = self.fingerprint(token)
        return field, self.seal(token, f"{key}:{field}")
