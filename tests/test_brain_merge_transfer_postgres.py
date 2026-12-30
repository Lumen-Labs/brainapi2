"""Use the same opt-in, disposable pgvector and Redis fixtures as backup imports."""

import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from backup_test_helpers import dump_tables, new_brain_name, requires_postgres, seed_brain
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.core.backups import jobs
from src.core.backups.backup_creator import run_export
from src.core.backups.importer import run_import

pytestmark = requires_postgres


def test_staged_copy_merges_then_disappears_without_changing_originals(tmp_path, monkeypatch):
    from src.core.instances import data_adapter, embeddings_adapter, vector_store_adapter
    from src.services.api.app import app
    from src.services.api.controllers import backups

    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))
    monkeypatch.setenv("BRAINPAT_TOKEN", "test-merge-postgres")
    api = TestClient(app, headers={"BrainPAT": "test-merge-postgres"})
    left, right, result = [new_brain_name("merge") for _ in range(3)]
    seed_brain(left, seed=3)
    seed_brain(right, seed=7)
    original = dump_tables(left), dump_tables(right)
    export_id, import_id, operation_id = [uuid.uuid4().hex for _ in range(3)]
    temporary = "mrg" + import_id
    root = "/system/brains/merge"
    origin = f"{root}/transfers/{export_id}/export"
    target = f"{root}/transfers/{import_id}"

    def dispatch(kind, transfer_id):
        {"export": run_export, "import": run_import}[kind](transfer_id)

    def fake_embeddings(texts):
        # Exercise the actual vector writes without contacting a model provider.
        return [
            Vector(id=str(i), embeddings=[0.2] * EMBEDDING_STORES_SIZES["nodes"], metadata={})
            for i, _ in enumerate(texts)
        ]

    with patch.object(backups, "dispatch", dispatch):
        before = api.post(root + "/source", json={"brain_id": left})
        assert before.status_code == 200, before.text
        assert api.post(origin, params={"brain_id": left}).status_code == 200
        export = api.get("/system/exports/" + export_id).json()
        assert export["status"] == "completed", export["error"]
        report = export["result"]
        data = api.get(export["download_path"]).content
        assert len(data) == report["bytes"]
        upload = api.post(target + "/upload", params={"size": len(data)}).json()
        assert upload == {"id": temporary, "received": 0}
        sent = api.put("/system/imports/uploads/" + upload["id"], params={"offset": 0}, content=data)
        assert sent.json()["received"] == len(data)
        assert api.post(target + "/import", params={"sha256": report["sha256"]}).status_code == 200
        imported = api.get("/system/imports/" + import_id).json()
        assert imported["status"] == "completed", imported["error"]
        assert imported["result"]["snapshot"] == report["snapshot"]
        assert dump_tables(temporary) == original[0]
        assert api.delete(origin).json() == {"released": True}
        assert not (jobs.job_folder(export_id) / "archive.brain").exists()
    listed = api.get("/system/brains-list?include_pats=true").json()
    assert temporary not in {row["name_key"] for row in listed}
    sources = {"brain_a": temporary, "brain_b": right}
    preview = api.post(root + "/preview", json=sources)
    assert preview.status_code == 200, preview.text
    request = {
        **sources,
        "operation_id": operation_id,
        "output_brain_id": result,
        "revision": preview.json()["revision"],
    }
    with patch.object(embeddings_adapter, "embed_texts", fake_embeddings):
        merged = api.post(root + "/execute", json=request)
    assert merged.status_code == 200, merged.text
    assert merged.json()["output_brain_id"] == result
    assert merged.json()["passages_in"] == 6
    # Both archives use the same local ID for a triplet vector.
    assert len(vector_store_adapter.all_vectors("triplets", result, 10)) == 2
    for _ in range(2):
        assert api.delete(target + "/import").json() == {"released": True}
    assert data_adapter.get_brain(temporary) is None
    assert data_adapter.get_brain(result) is not None
    status = api.get(root + "/status/" + operation_id).json()
    assert status["status"] == "completed"
    assert status["result"] == merged.json()
    assert api.post(root + "/source", json={"brain_id": left}).json() == before.json()
    assert (dump_tables(left), dump_tables(right)) == original
