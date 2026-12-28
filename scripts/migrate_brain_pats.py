"""Offline registry migration. Run from the repository root with python -m scripts.migrate_brain_pats."""

import argparse
import json
import sys
import time

from src.lib.brain_credentials import PURPOSE, protected_pat, recover_pat
from src.lib.oauth_credentials import KINDS, LEGACY_PREFIX, PAT_LINKS, PREFIX, OAuthStorage
from src.utils.credential_cipher import CredentialCipher, CredentialError


def _plan(rows, *, postgres, cipher, previous):
    """Authenticate all existing records before writing anything."""
    changes = []
    names = set()
    fingerprints = set()
    for row in rows:
        name = row["name_key"]
        if postgres:
            brain_id, document, index = row["id"], row["document"], row["pat"]
            if document.get("id") != brain_id or document.get("name_key") != name:
                raise CredentialError("Brain registry identity mismatch")
        else:
            brain_id, document, index = str(row["_id"]), row, row.get("pat_digest")

        if "pat" in document:
            pat = document["pat"]
            if (
                not isinstance(pat, str)
                or not pat
                or "pat_ciphertext" in document
                or "pat_digest" in document
                or (postgres and index != pat)
            ):
                raise CredentialError("Inconsistent legacy PAT fields")
            rewrite = True
        else:
            try:
                pat = recover_pat(cipher, brain_id, name, document, index)
                rewrite = False
            except CredentialError:
                if previous is None:
                    raise
                pat = recover_pat(previous, brain_id, name, document, index)
                rewrite = True

        fingerprint = cipher.fingerprint(pat)
        if name in names or fingerprint in fingerprints:
            raise CredentialError("Duplicate brain name or PAT in registry")
        names.add(name)
        fingerprints.add(fingerprint)
        if rewrite:
            changes.append((row, protected_pat(cipher, brain_id, name, pat)))
    return changes


def migrate_postgres(conn, *, cipher, previous, apply):
    from psycopg2.extras import RealDictCursor

    with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        if apply:
            cur.execute("LOCK TABLE data_brains IN SHARE ROW EXCLUSIVE MODE")
        else:
            cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SELECT id, name_key, pat, document FROM data_brains")
        rows = cur.fetchall()
        changes = _plan(rows, postgres=True, cipher=cipher, previous=previous)
        if apply:
            for row, fields in changes:
                cur.execute(
                    """
                    UPDATE data_brains SET pat = %s,
                        document = jsonb_set(document - 'pat', '{pat_ciphertext}', to_jsonb(%s::text))
                    WHERE id = %s
                    """,
                    (fields["pat_digest"], fields["pat_ciphertext"], row["id"]),
                )
                if cur.rowcount != 1:
                    raise CredentialError("Registry changed during migration")
    return len(rows), len(changes)


def migrate_mongo(collection, *, cipher, previous, apply):
    rows = list(collection.find({}))
    changes = _plan(rows, postgres=False, cipher=cipher, previous=previous)
    if apply:
        for row, fields in changes:
            # Offline only. Compare the encrypted version or the pre-migration
            # field layout, never include the plaintext credential in a selector.
            expected = {"_id": row["_id"], "name_key": row["name_key"]}
            if "pat" in row:
                expected.update(
                    {
                        "pat": {"$exists": True},
                        "pat_digest": {"$exists": False},
                        "pat_ciphertext": {"$exists": False},
                    }
                )
            else:
                expected.update(
                    {
                        "pat": {"$exists": False},
                        "pat_digest": row["pat_digest"],
                        "pat_ciphertext": row["pat_ciphertext"],
                    }
                )
            result = collection.update_one(
                expected, {"$set": fields, "$unset": {"pat": ""}}
            )
            if result.matched_count != 1:
                raise CredentialError("Registry changed during migration")
        if rows:
            collection.create_index("pat_digest")
    return len(rows), len(changes)


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def credential_cache_keys(redis, *, rekey):
    patterns = ["system:brainpat:*", "system:brainpat-scopes:*"]
    # Only the previous provider's named collections belong to this migration.
    patterns.extend(f"{LEGACY_PREFIX}{kind}:*" for kind in sorted(KINDS))
    if rekey:
        patterns.extend(f"{PREFIX}{kind}:*" for kind in sorted(KINDS))
    for pattern in patterns:
        yield from map(_text, redis.scan_iter(match=pattern, count=500))


def _plan_redis(redis, *, rekey):
    """Validate all Redis input before writes. Absolute expiries never extend a grant."""
    storage = OAuthStorage()
    links = {model: pat for pat, model in PAT_LINKS.items()}
    plan = []
    # Move grant models before their PAT links. An interrupted migration can
    # then resume using the legacy PAT link to classify each remaining model.
    sources = set(credential_cache_keys(redis, rekey=rekey))
    pat_prefixes = tuple(f"{LEGACY_PREFIX}{kind}:" for kind in PAT_LINKS)
    for source in sorted(sources, key=lambda key: key.startswith(pat_prefixes)):
        if rekey or not source.startswith(LEGACY_PREFIX):
            plan.append((source, None, None, None))
            continue
        kind, identifier = source.removeprefix(LEGACY_PREFIX).split(":", 1)
        target = storage.key(kind, identifier)
        if redis.exists(target):
            raise CredentialError("Conflicting OAuth records exist in both namespaces")
        started = time.time_ns() // 1_000_000
        ttl = redis.pttl(source)
        if ttl == -2:
            continue
        expiry = None if ttl == -1 else started + ttl
        if kind == "client_access":
            payload = dict(
                storage.access_member(target, _text(token))
                for token in redis.smembers(source)
            )
        else:
            raw = _text(redis.get(source))
            # The previous provider bound each PAT to the issuer and system secret
            # with Fernet. Keep that envelope intact. Never revive plaintext grants.
            if kind in PAT_LINKS or kind in links:
                link = kind if kind in PAT_LINKS else links[kind]
                pat = _text(redis.get(f"{LEGACY_PREFIX}{link}:{identifier}"))
                if not pat or not pat.startswith("gAAAAA"):
                    plan.append((source, None, None, None))
                    continue
            payload = storage.seal(raw, target) if raw else None
        plan.append((source, target, payload, expiry))
    return plan


def _apply_redis(redis, plan):
    # A single atomic move per record also makes interrupted upgrades resumable.
    for source, target, payload, expiry in plan:
        with redis.pipeline(transaction=True) as pipe:
            if target and payload:
                if isinstance(payload, dict):
                    pipe.hset(target, mapping=payload)
                else:
                    pipe.set(target, payload)
                if expiry is not None:
                    pipe.pexpireat(target, expiry)
            pipe.delete(source)
            pipe.execute()


def run(*, apply, rekey):
    from src.config import config

    cipher = CredentialCipher(PURPOSE)
    previous = None
    if rekey:
        previous = CredentialCipher(
            PURPOSE, key_env="BRAIN_PAT_PREVIOUS_ENCRYPTION_KEY"
        )
        if previous.fingerprint("test") == cipher.fingerprint("test"):
            raise CredentialError("Previous and target encryption keys must differ")

    from src.lib.redis.client import _redis_client

    redis = _redis_client.client
    redis_plan = _plan_redis(redis, rekey=rekey)
    if config.data_db == "postgresql":
        from src.lib.postgresql._provisioning import borrow, get_system_pool

        config.postgresql.validate()
        with borrow(get_system_pool()) as conn:
            rows, changes = migrate_postgres(
                conn, cipher=cipher, previous=previous, apply=apply
            )
    elif config.data_db == "mongo":
        from src.lib.mongo.client import _mongo_client

        collection = _mongo_client.get_collection(
            "brains", config.mongo.system_database
        )
        rows, changes = migrate_mongo(
            collection, cipher=cipher, previous=previous, apply=apply
        )
    else:
        raise CredentialError("Unsupported DATA_DB")

    if apply:
        _apply_redis(redis, redis_plan)
        if next(credential_cache_keys(redis, rekey=rekey), None) is not None:
            raise CredentialError("Credential cache cleanup incomplete")

    return {
        "mode": "apply" if apply else "dry-run",
        "backend": config.data_db,
        "registry_rows": rows,
        "registry_changes": changes,
        "cache_entries_to_purge": len(redis_plan),
        "oauth_entries_to_preserve": sum(1 for _, _, payload, _ in redis_plan if payload),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Inspect only (default)")
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Write registry and clear old credential caches",
    )
    parser.add_argument(
        "--rekey",
        action="store_true",
        help="Also migrate from BRAIN_PAT_PREVIOUS_ENCRYPTION_KEY",
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(apply=args.apply, rekey=args.rekey)))
    except CredentialError as error:
        print(f"Migration stopped. {error}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001
        # Driver exceptions can carry URLs, queries or entire documents.
        print(
            "Migration stopped. Check storage configuration, access and records.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
