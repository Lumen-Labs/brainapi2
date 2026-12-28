"""PAT storage format shared by both registries and their offline migrator."""

import hmac
import json

from src.utils.credential_cipher import CredentialCipher, CredentialError

PURPOSE = "brain-registry-pat"


def _identity(brain_id: str, name: str) -> str:
    if (
        not isinstance(brain_id, str)
        or not brain_id
        or not isinstance(name, str)
        or not name
    ):
        raise CredentialError("Brain registry identity is invalid")
    return json.dumps([brain_id, name], separators=(",", ":"))


def protected_pat(
    cipher: CredentialCipher, brain_id: str, name: str, pat: str
) -> dict[str, str]:
    identity = _identity(brain_id, name)
    return {
        "pat_ciphertext": cipher.seal(pat, identity),
        "pat_digest": cipher.fingerprint(pat),
    }


def recover_pat(
    cipher: CredentialCipher, brain_id: str, name: str, document: dict, digest: str
) -> str:
    if "pat" in document or not isinstance(digest, str):
        raise CredentialError("Brain PAT storage migration required")
    pat = cipher.open(document.get("pat_ciphertext"), _identity(brain_id, name))
    if not hmac.compare_digest(cipher.fingerprint(pat).encode(), digest.encode()):
        raise CredentialError("Stored brain PAT index is invalid")
    return pat
