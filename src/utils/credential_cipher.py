"""Authenticated, purpose-separated storage for recoverable server credentials."""

import base64
import hashlib
import hmac
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


class CredentialError(RuntimeError):
    """Safe to report without revealing keys, credentials or ciphertext."""


class CredentialCipher:
    """Bind each encrypted value to an immutable record identity and purpose."""

    def __init__(self, purpose: str, *, key_env: str = "BRAIN_PAT_ENCRYPTION_KEY"):
        if not purpose:
            raise ValueError("A credential purpose is required")
        try:
            root = base64.b64decode(os.environ.get(key_env, ""), validate=True)
        except ValueError:
            root = b""
        if len(root) != 32:
            raise CredentialError(
                f"{key_env} must be 32 random bytes encoded in base64"
            )
        material = HKDF(
            algorithm=hashes.SHA256(),
            length=64,
            salt=None,
            info=b"brainapi:credentials:v1:" + purpose.encode(),
        ).derive(root)
        self._aes = AESGCM(material[:32])
        self._lookup_key = material[32:]

    def fingerprint(self, value: str) -> str:
        """A keyed index for exact lookups without querying for the credential."""
        return (
            "h1:"
            + hmac.new(self._lookup_key, value.encode(), hashlib.sha256).hexdigest()
        )

    def seal(self, plaintext: str, identity: str) -> str:
        if not identity or not plaintext:
            raise CredentialError("Credential and storage identity must be nonempty")
        nonce = os.urandom(12)
        sealed = self._aes.encrypt(nonce, plaintext.encode(), identity.encode())
        return "v1:" + base64.b64encode(nonce + sealed).decode("ascii")

    def open(self, ciphertext: str, identity: str) -> str:
        if identity and isinstance(ciphertext, str) and ciphertext.startswith("v1:"):
            try:
                payload = base64.b64decode(ciphertext[3:], validate=True)
                if len(payload) > 28:
                    return self._aes.decrypt(
                        payload[:12], payload[12:], identity.encode()
                    ).decode()
            except (InvalidTag, ValueError):
                pass
        raise CredentialError("Stored credential could not be authenticated")
