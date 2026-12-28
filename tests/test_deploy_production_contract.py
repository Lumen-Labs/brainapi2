from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from deploy.backup_restore import verify_backup
from scripts.check_release_readiness import _check_latency
from scripts.openai_ci_stub import _embedding
from scripts.production_smoke import _latency_summary


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"


@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_only_nginx_publishes_ports(profile):
    data = yaml.safe_load(
        (DEPLOY / f"docker-compose.{profile}.yaml").read_text(encoding="utf-8")
    )
    published = {
        service: config["ports"]
        for service, config in data["services"].items()
        if config.get("ports")
    }
    assert published == {"nginx": ["80:80", "443:443"]}
    assert "version" not in data


def _compose_env(profile: str) -> dict[str, str]:
    env = {
        **os.environ,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "BRAIN_PAT_ENCRYPTION_KEY": base64.b64encode(os.urandom(32)).decode(),
        "BRAINAPI_IMAGE": "brainapi:test",
        "BRAINAPI_ENV_FILE": str(DEPLOY / f"env.{profile}.example"),
        "REDIS_PASSWORD": "redis-secret",
    }
    if profile == "light":
        env["POSTGRES_PASSWORD"] = "postgres-secret"
    else:
        env.update(
            {
                "NEO4J_PASSWORD": "neo-secret",
                "MONGO_PASSWORD": "mongo-secret",
                "MINIO_ACCESS_KEY": "minio-access",
                "MINIO_SECRET_KEY": "minio-secret",
                "MILVUS_TOKEN": "root:milvus-secret",
                "MILVUS_ROOT_PASSWORD": "milvus-secret",
            }
        )
    return env


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")
@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_compose_profiles_render_with_escaped_healthchecks(profile):
    env = _compose_env(profile)
    result = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(DEPLOY / f"docker-compose.{profile}.yaml"),
            "config",
            "--format",
            "json",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    config = json.loads(result.stdout)
    storage_key = "BRAIN_PAT_ENCRYPTION_KEY"
    for service, settings in config["services"].items():
        value = settings.get("environment", {}).get(storage_key)
        if service in {"brainapi", "brainapi-worker", "brainapi-mcp"}:
            assert value == env[storage_key]
        else:
            assert value is None
    assert config["services"]["redis"]["healthcheck"]["test"][1].find(
        "REDIS_PASSWORD"
    ) >= 0
    assert set(config["services"]["nginx"]["ports"][0]) >= {"target", "published"}


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")
@pytest.mark.parametrize("required", ["REDIS_PASSWORD", "BRAIN_PAT_ENCRYPTION_KEY"])
def test_compose_rejects_missing_required_secret(required):
    env = _compose_env("light")
    env.pop(required)
    result = subprocess.run(
        ["docker", "compose", "-f", str(DEPLOY / "docker-compose.light.yaml"), "config", "-q"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert f"{required} is required" in result.stderr


@pytest.mark.parametrize("compose", [ROOT / "example-docker-compose.yaml", DEPLOY / "docker-compose.ci.yaml"])
def test_standalone_and_ci_share_one_required_storage_key(compose):
    services = yaml.safe_load(compose.read_text())["services"]
    name = "BRAIN_PAT_ENCRYPTION_KEY"
    for app in ("brainapi", "brainapi-worker", "brainapi-mcp"):
        assert services[app]["environment"][name] == f"${{{name}:?{name} is required}}"


def test_nginx_routes_console_api_and_mcp():
    config = (DEPLOY / "nginx" / "conf.d" / "brainapi.conf").read_text(
        encoding="utf-8"
    )
    assert "location /mcp" in config
    assert "location /" in config
    assert "brainapi_api" in config
    assert "brainapi_mcp" in config


def test_backup_manifest_verification_detects_tampering(tmp_path):
    artifact = tmp_path / "postgres.dump"
    artifact.write_bytes(b"consistent")
    manifest = {
        "format_version": 1,
        "profile": "light",
        "checksums": {
            artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    verify_backup(tmp_path, "light")
    artifact.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        verify_backup(tmp_path, "light")


def test_light_backup_includes_per_brain_postgres_databases():
    source = (DEPLOY / "backup_restore.py").read_text(encoding="utf-8")
    assert "postgres-brains.tar.gz" in source
    assert "brain_*.dump" in source


def test_heavy_neo4j_dump_runs_as_root_with_admin_entrypoint():
    source = (DEPLOY / "backup_restore.py").read_text(encoding="utf-8")
    assert '"--user"' in source
    assert '"0"' in source
    assert '"--entrypoint"' in source
    assert '"neo4j-admin"' in source
    assert "/data/databases" in source
    assert "mindepth" in source
    assert "CREATE DATABASE" in source
    assert '("system", "neo4j")' not in source
    assert '["up", "-d", "--wait", "neo4j"]' in source
    assert '["stop", "neo4j"]' in source


def test_recommendation_openapi_surface_is_preview():
    from src.services.api.app import app

    schema = app.openapi()
    assert schema["paths"]["/retrieve/recommend"]["get"]["x-stability"] == "preview"
    assert schema["paths"]["/retrieve/recommend"]["post"]["x-stability"] == "preview"


def test_production_smoke_percentiles_are_deterministic():
    assert _latency_summary([1, 2, 3, 4, 5]) == {
        "samples": 5,
        "p50_ms": 3,
        "p95_ms": 4.8,
        "p99_ms": 4.96,
    }


def test_product_state_artifact_never_persists_a_brain_token():
    source = (ROOT / "scripts" / "production_smoke.py").read_text(encoding="utf-8")
    state_block = source.split('state = {', 1)[1].split('}', 1)[0]
    assert '"brain_token"' not in state_block


def test_release_latency_gate_requires_both_profiles():
    result = {
        "context": {
            "p50_ms": 999,
            "p95_ms": 1200,
            "p99_ms": 1500,
            "online_llm_retrieval_loops": 0,
        },
        "search": {
            "p50_ms": 199,
            "p95_ms": 250,
            "p99_ms": 300,
            "excludes_embed_query": True,
        },
    }
    _check_latency({"light": result, "heavy": result})
    with pytest.raises(RuntimeError, match="missing the heavy"):
        _check_latency({"light": result})


def test_ci_embedding_stub_is_deterministic_and_normalized():
    first = _embedding("same input", dimensions=8)
    assert first == _embedding("same input", dimensions=8)
    assert first != _embedding("different input", dimensions=8)
    assert sum(value * value for value in first) == pytest.approx(1.0)


def test_release_workflow_enforces_artifact_gate_before_publish():
    workflow = (ROOT / ".github" / "workflows" / "release.yaml").read_text(
        encoding="utf-8"
    )
    assert "check_release_readiness.py gate-artifacts" in workflow
    assert "needs: [validate-tag, verify-required-checks]" in workflow
    assert 'python scripts/release_version.py "$GITHUB_REF_NAME"' in workflow
    assert "steps.tag.outputs.project_version" in workflow


def test_mcp_has_only_one_lifespan_definition():
    source = (ROOT / "src" / "services" / "mcp" / "app.py").read_text(
        encoding="utf-8"
    )
    assert source.count("async def _lifespan") == 1


def test_ci_profiles_enable_dense_search_without_online_llm():
    override = yaml.safe_load((DEPLOY / "docker-compose.ci.yaml").read_text())
    environment = override["x-ci-model-environment"]
    assert environment["SEARCH_ENABLED"] == "true"
    assert environment["SEARCH_USE_DENSE"] == "true"
    assert environment["SEARCH_USE_BM25"] == "false"
    assert environment["CONTEXT_PASSAGE_MODE"] == "dense"
