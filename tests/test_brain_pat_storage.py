"""Registry protection and offline migration tests. No configured stores are contacted."""

import base64
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts import migrate_brain_pats as migration
from src.lib.brain_credentials import PURPOSE, protected_pat, recover_pat
from src.lib.mongo.client import MongoClient
from src.lib.postgresql.data import PostgreSQLDataClient, _registered_brain
from src.utils.credential_cipher import CredentialCipher, CredentialError

PAT = "old-credential-never-log-this"
KEY = "BRAIN_PAT_ENCRYPTION_KEY"


def new_key():
    return base64.b64encode(os.urandom(32)).decode()


@pytest.fixture
def cipher(monkeypatch):
    monkeypatch.setenv(KEY, new_key())
    return CredentialCipher(PURPOSE)


@pytest.mark.parametrize("invalid", [None, "bad!", "c2hvcnQ="])
def test_no_default_or_invalid_storage_key(monkeypatch, invalid):
    if invalid is None:
        monkeypatch.delenv(KEY, raising=False)
    else:
        monkeypatch.setenv(KEY, invalid)
    with pytest.raises(CredentialError, match=KEY):
        CredentialCipher(PURPOSE)


def test_cipher_authenticates_context_and_rejects_tampering(cipher, monkeypatch):
    sealed = cipher.seal(PAT, "key")
    assert cipher.open(sealed, "key") == PAT
    assert PAT not in sealed
    assert sealed != cipher.seal(PAT, "key")
    other = CredentialCipher("another-purpose")
    assert cipher.fingerprint(PAT) != other.fingerprint(PAT)
    monkeypatch.setenv(KEY, new_key())
    for reader, value, identity in [
        (cipher, sealed, "wrong"),
        (other, sealed, "key"),
        (CredentialCipher(PURPOSE), sealed, "key"),
        (cipher, sealed[:-6] + "zzzzzz", "key"),
        (cipher, PAT, "key"),
    ]:
        with pytest.raises(CredentialError) as failure:
            reader.open(value, identity)
        assert PAT not in str(failure.value)


def test_registry_rejects_swaps_and_unprotected_fallback(cipher):
    fields = protected_pat(cipher, "id", "demo", PAT)
    digest = fields["pat_digest"]
    for brain_id, name, doc, index in [
        ("other", "demo", fields, digest),
        ("id", "other", fields, digest),
        ("id", "demo", fields, cipher.fingerprint("different")),
        ("id", "demo", {"pat": PAT}, digest),
        ("id", "demo", {**fields, "pat": PAT}, digest),
    ]:
        with pytest.raises(CredentialError):
            recover_pat(cipher, brain_id, name, doc, index)


def test_mongo_create_and_indexed_read_never_send_plaintext(cipher):
    client = MongoClient.__new__(MongoClient)
    collection = MagicMock()
    with patch.object(client, "get_collection", return_value=collection):
        brain = client.create_brain("example")
        saved = collection.insert_one.call_args.args[0]
        assert brain.pat not in repr(brain)
        assert "pat" not in saved
        collection.find_one.return_value = saved
        assert client.get_brain_by_pat(brain.pat) == brain
        collection.find_one.assert_called_once_with(
            {"pat_digest": cipher.fingerprint(brain.pat)}
        )
        collection.find.side_effect = [[saved], []]
        assert client.get_brains_list() == [brain]
        assert brain.pat not in repr(collection.mock_calls)


def test_mongo_migration_dry_run_apply_and_rekey(cipher, monkeypatch):
    row = {"_id": "id", "name_key": "demo", "pat": PAT, "pat_scopes": ["verification"]}
    collection = MagicMock()
    collection.find.return_value = [row]

    def update(match, changes):
        assert PAT not in repr((match, changes))
        row.update(changes["$set"])
        row.pop("pat", None)
        return SimpleNamespace(matched_count=1)

    collection.update_one.side_effect = update
    migrate = migration.migrate_mongo
    assert migrate(collection, cipher=cipher, previous=None, apply=False) == (1, 1)
    collection.update_one.assert_not_called()
    collection.create_index.assert_not_called()
    assert migrate(collection, cipher=cipher, previous=None, apply=True) == (1, 1)
    assert PAT not in repr(row)
    client = MongoClient.__new__(MongoClient)
    assert client._brain_from_mongo_doc(row).pat == PAT
    assert client._brain_from_mongo_doc(row).pat_scopes == ["verification"]
    assert migrate(collection, cipher=cipher, previous=None, apply=True) == (1, 0)
    monkeypatch.setenv(KEY, new_key())
    target = CredentialCipher(PURPOSE)
    with pytest.raises(CredentialError):
        migrate(collection, cipher=target, previous=None, apply=True)
    assert migrate(collection, cipher=target, previous=cipher, apply=True) == (1, 1)
    assert client._brain_from_mongo_doc(row).pat == PAT
    assert migrate(collection, cipher=target, previous=cipher, apply=True) == (1, 0)


def test_mongo_preflight_rejects_bad_data_before_any_updates(cipher):
    collection = MagicMock()
    collection.find.return_value = [
        {"_id": "one", "name_key": "demo", "pat": PAT},
        {"_id": "two", "name_key": "other", "pat": PAT},
    ]
    with pytest.raises(CredentialError):
        migration.migrate_mongo(collection, cipher=cipher, previous=None, apply=True)
    collection.update_one.assert_not_called()


def test_postgres_migration_protects_both_copies_and_validates_identity(cipher):
    document = {"name_key": "demo", "id": "id", "pat": PAT}
    row = {"id": "id", "name_key": "demo", "document": document, "pat": PAT}
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.rowcount = 1
    cur.fetchall.return_value = [row]
    migrate = migration.migrate_postgres
    assert migrate(conn, cipher=cipher, previous=None, apply=False) == (1, 1)
    assert "UPDATE" not in repr(cur.execute.call_args_list)
    assert migrate(conn, cipher=cipher, previous=None, apply=True) == (1, 1)
    sql, (index, ciphertext, brain_id) = cur.execute.call_args.args
    assert brain_id == row["id"] and "document - 'pat'" in sql
    assert PAT not in repr(cur.execute.call_args_list)
    del document["pat"]
    document["pat_ciphertext"] = ciphertext
    row["pat"] = index
    assert _registered_brain(row).pat == PAT
    assert migrate(conn, cipher=cipher, previous=None, apply=True) == (1, 0)
    document["name_key"] = "elsewhere"
    with pytest.raises(CredentialError):
        migrate(conn, cipher=cipher, previous=None, apply=True)


def test_postgres_create_and_lookup_use_fingerprint(cipher):
    client = PostgreSQLDataClient()
    with (
        patch.object(client, "_system_connection") as connection,
        patch.object(client, "_ensure_brain_schema"),
    ):
        cur = connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        brain = client.create_brain("demo")
        _, (_, _, index, encoded) = cur.execute.call_args.args
        assert index == cipher.fingerprint(brain.pat)
        assert brain.pat not in encoded
        cur.fetchone.return_value = None
        assert client.get_brain_by_pat(brain.pat) is None
        assert cur.execute.call_args.args[1] == (index,)


def test_cli_only_purges_old_credentials_on_apply(cipher, monkeypatch, capsys):
    from src.config import config
    from src.lib.mongo.client import _mongo_client
    from src.lib.redis.client import _redis_client

    monkeypatch.setattr(config, "data_db", "mongo")
    collection = MagicMock()
    collection.find.return_value = []
    redis = MagicMock()
    legacy = {b"system:brainpat:demo", b"mcp:oauth:refresh_pat:old"}
    keep = {b"system:brain:demo", b"mcp:secure-oauth:v2:client:new", b"mcp:oauth:unknown:safe"}
    remaining = legacy | keep
    redis.scan_iter.side_effect = lambda match, count: [
        key for key in remaining if key.startswith(match[:-1].encode())
    ]
    redis.exists.return_value = False
    redis.pttl.return_value = -1
    redis.get.return_value = b"old-plaintext"
    pipeline = redis.pipeline.return_value.__enter__.return_value
    pipeline.delete.side_effect = lambda source: remaining.remove(source.encode())
    monkeypatch.setattr(_redis_client, "client", redis)
    monkeypatch.setattr(_mongo_client, "get_collection", lambda *args: collection)
    assert migration.main([]) == 0
    redis.pipeline.assert_not_called()
    assert migration.main(["--apply"]) == 0
    assert remaining == keep
    redis.scan_iter.side_effect = RuntimeError(PAT)
    assert migration.main(["--apply"]) == 1
    captured = capsys.readouterr()
    assert PAT not in captured.err + captured.out
