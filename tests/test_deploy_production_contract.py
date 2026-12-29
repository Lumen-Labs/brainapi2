from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from deploy.backup_restore import verify_backup
from scripts.check_release_readiness import _check_latency, evaluate
from scripts.openai_ci_stub import _embedding
from scripts.production_smoke import _latency_summary
from scripts.release_version import parse_release_tag, requires_product_claim_gates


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
        "BRAINAPI_IMAGE": "brainapi:test",
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "BRAIN_PAT_ENCRYPTION_KEY": base64.b64encode(os.urandom(32)).decode(),
        "BRAINAPI_ENV_FILE": str(DEPLOY / f"env.{profile}.example"),
        "REDIS_PASSWORD": "redis-secret",
    }
    if profile == "light":
        env["POSTGRES_PASSWORD"] = "postgres-secret"
    else:
        env.update(
            {
                "NEO4J_PASSWORD": "neo-secret",
                "NEO4J_ACCEPT_LICENSE_AGREEMENT": "yes",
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
    for service, spec in config["services"].items():
        value = spec.get("environment", {}).get("BRAIN_PAT_ENCRYPTION_KEY")
        if service.startswith("brainapi"):
            assert value == env["BRAIN_PAT_ENCRYPTION_KEY"]
        else:
            assert value is None
    assert config["services"]["redis"]["healthcheck"]["test"][1].find(
        "REDIS_PASSWORD"
    ) >= 0
    assert set(config["services"]["nginx"]["ports"][0]) >= {"target", "published"}


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")
def test_heavy_compose_rejects_missing_neo4j_licence():
    env = _compose_env("heavy")
    env.pop("NEO4J_ACCEPT_LICENSE_AGREEMENT")
    result = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(DEPLOY / "docker-compose.heavy.yaml"),
            "config",
            "-q",
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "NEO4J_ACCEPT_LICENSE_AGREEMENT is required" in result.stderr


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")
@pytest.mark.parametrize("secret", ["REDIS_PASSWORD", "BRAIN_PAT_ENCRYPTION_KEY"])
def test_compose_rejects_missing_required_secret(secret):
    env = _compose_env("light")
    env.pop(secret)
    result = subprocess.run(
        ["docker", "compose", "-f", str(DEPLOY / "docker-compose.light.yaml"), "config", "-q"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert f"{secret} is required" in result.stderr


def test_nginx_routes_console_api_and_mcp():
    config = (DEPLOY / "nginx" / "conf.d" / "brainapi.conf").read_text(
        encoding="utf-8"
    )
    assert "location /mcp" in config
    assert "location /" in config
    assert "brainapi_api" in config
    assert "brainapi_mcp" in config
    assert "resolver 127.0.0.11 valid=10s" in config
    assert "proxy_pass http://$brainapi_api" in config
    assert "proxy_pass http://$brainapi_mcp" in config
    assert "upstream " not in config
    assert "proxy_buffering off" in config
    assert "proxy_read_timeout 3600s" in config


def test_hosted_engine_nginx_sends_mcp_through_billing_proxy():
    config = (
        ROOT / "src" / "services" / "webserver" / "nginx" / "hosted-engine.conf"
    ).read_text(encoding="utf-8")
    mcp_block = config.split("location /mcp", 1)[1].split("location /", 1)[0]
    assert "proxy_pass http://host.docker.internal:8080;" in mcp_block
    assert "proxy_pass http://host.docker.internal:8001;" not in mcp_block
    assert "proxy_buffering off;" in mcp_block
    assert "proxy_request_buffering off;" in mcp_block
    assert "proxy_read_timeout 3600s;" in mcp_block
    assert "gzip off;" in mcp_block
    rest_block = config.split("location /", 1)[1]
    assert "proxy_pass http://host.docker.internal:8080;" in rest_block


def test_compose_project_names_match_backup_defaults():
    from deploy.backup_restore import DEFAULT_PROJECT_NAMES, default_project_name

    light = yaml.safe_load((DEPLOY / "docker-compose.light.yaml").read_text())
    heavy = yaml.safe_load((DEPLOY / "docker-compose.heavy.yaml").read_text())
    assert light["name"] == DEFAULT_PROJECT_NAMES["light"] == "brainapi"
    assert heavy["name"] == DEFAULT_PROJECT_NAMES["heavy"] == "brainapi-heavy"
    assert default_project_name("light") == "brainapi"
    assert default_project_name("heavy") == "brainapi-heavy"
    assert default_project_name("light", "brainapi-ci") == "brainapi-ci"


def test_write_stream_deletes_partial_dump(tmp_path):
    from deploy.backup_restore import _write_stream

    class FailingStack:
        dry_run = False

        def run(self, args, stdout=None, **kwargs):
            if stdout is not None:
                stdout.write(b"partial")
            raise subprocess.CalledProcessError(1, args)

    destination = tmp_path / "postgres.dump"
    with pytest.raises(subprocess.CalledProcessError):
        _write_stream(FailingStack(), ["exec", "pg_dump"], destination)
    assert not destination.exists()


def test_restart_stopped_services_raises_on_failure():
    from deploy.backup_restore import restart_stopped_services

    class FailingStack:
        dry_run = False

        def run(self, args, check=True, capture=False):
            return subprocess.CompletedProcess(
                args, 1, stdout="", stderr="no such service: embedding-stub"
            )

    with pytest.raises(RuntimeError, match="Failed to restart"):
        restart_stopped_services(FailingStack(), ["nginx", "brainapi"])


def test_restart_stopped_services_skips_empty_list():
    from deploy.backup_restore import restart_stopped_services

    class UnusedStack:
        dry_run = False

        def run(self, *args, **kwargs):
            raise AssertionError("start must not run when nothing was stopped")

    restart_stopped_services(UnusedStack(), [])


def test_backup_does_not_swallow_restart_failure(monkeypatch, tmp_path):
    from deploy.backup_restore import Stack, backup

    env_file = tmp_path / "light.env"
    env_file.write_text("BRAINAPI_IMAGE=brainapi:test\n", encoding="utf-8")
    stack = Stack("light", env_file, "brainapi", True)
    monkeypatch.setattr(
        "deploy.backup_restore._running_services", lambda _stack: ["nginx"]
    )
    monkeypatch.setattr(
        "deploy.backup_restore.restart_stopped_services",
        Mock(side_effect=RuntimeError("Failed to restart services after backup")),
    )
    with pytest.raises(RuntimeError, match="Failed to restart"):
        backup(stack, tmp_path / "backups")


def test_resolve_compose_overrides_detects_running_stack(monkeypatch):
    from deploy.backup_restore import (
        DEPLOY,
        resolve_compose_overrides,
    )

    light = (DEPLOY / "docker-compose.light.yaml").resolve()
    ci = (DEPLOY / "docker-compose.ci.yaml").resolve()
    monkeypatch.setattr(
        "deploy.backup_restore.inspect_running_compose_files",
        lambda project: [light, ci],
    )
    extras = resolve_compose_overrides("light", "brainapi", [])
    assert extras == [ci]


def test_resolve_compose_overrides_mismatch_raises(monkeypatch, tmp_path):
    from deploy.backup_restore import resolve_compose_overrides

    light = (DEPLOY / "docker-compose.light.yaml").resolve()
    ci = (DEPLOY / "docker-compose.ci.yaml").resolve()
    other = tmp_path / "other.yaml"
    other.write_text("name: other\n", encoding="utf-8")
    monkeypatch.setattr(
        "deploy.backup_restore.inspect_running_compose_files",
        lambda project: [light, ci],
    )
    with pytest.raises(RuntimeError, match="differ from"):
        resolve_compose_overrides("light", "brainapi", [other])


def test_parse_compose_config_files_label_splits_comma_paths():
    from deploy.backup_restore import parse_compose_config_files_label

    files = parse_compose_config_files_label(
        "/tmp/docker-compose.light.yaml,/tmp/docker-compose.ci.yaml\n"
    )
    assert [path.name for path in files] == [
        "docker-compose.light.yaml",
        "docker-compose.ci.yaml",
    ]


def test_write_stream_rejects_empty_dump(tmp_path):
    from deploy.backup_restore import _write_stream

    class EmptyStack:
        dry_run = False

        def run(self, args, stdout=None, **kwargs):
            return subprocess.CompletedProcess(args, 0)

    destination = tmp_path / "postgres.dump"
    with pytest.raises(RuntimeError, match="empty file"):
        _write_stream(EmptyStack(), ["exec", "pg_dump"], destination)
    assert not destination.exists()


def _assigned_env_value(text: str, key: str) -> str | None:
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == key:
            return value.strip().strip("'\"")
    return None


@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_selfhost_templates_default_to_local_ocr(profile):
    env = (DEPLOY / f"env.{profile}.example").read_text(encoding="utf-8")
    assert _assigned_env_value(env, "OCR_MODE") == "docling"
    assert _assigned_env_value(env, "DOCPARSER_ENDPOINT") == ""
    assert _assigned_env_value(env, "DOCPARSER_TOKEN") == ""
    timeout = _assigned_env_value(env, "DOCPARSER_TIMEOUT_SECONDS")
    assert timeout is not None
    assert float(timeout) < 60
    image = _assigned_env_value(env, "BRAINAPI_IMAGE")
    assert image is not None
    assert image.endswith("v2.23.2-5826a97b")
    assert ":v2.23.2\"" not in env.split("BRAINAPI_IMAGE", 1)[1].splitlines()[0]


@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_env_templates_grant_verification_and_shared_usage_secret(profile):
    env = (DEPLOY / f"env.{profile}.example").read_text(encoding="utf-8")
    assert 'BRAINPAT_SCOPES="brainapi verification"' in env
    assert "USAGE_CONTEXT_SECRET" in env
    assert "dashboard, this engine, and any proxy" in env
    guide = (ROOT / "docs" / "self-host.md").read_text(encoding="utf-8")
    assert "USAGE_CONTEXT_SECRET" in guide
    assert "dashboard, this engine, and any proxy" in guide


def test_heavy_requires_neo4j_licence_opt_in():
    source = (DEPLOY / "docker-compose.heavy.yaml").read_text(encoding="utf-8")
    assert "NEO4J_ACCEPT_LICENSE_AGREEMENT: \"yes\"" not in source
    assert "${NEO4J_ACCEPT_LICENSE_AGREEMENT:?NEO4J_ACCEPT_LICENSE_AGREEMENT is required}" in source
    env = (DEPLOY / "env.heavy.example").read_text(encoding="utf-8")
    assert 'NEO4J_ACCEPT_LICENSE_AGREEMENT=""' in env
    workflow = (ROOT / ".github" / "workflows" / "heavy-validation.yaml").read_text(
        encoding="utf-8"
    )
    assert "NEO4J_ACCEPT_LICENSE_AGREEMENT: yes" in workflow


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
    assert "create_database_if_not_exists_query" in source
    assert "show_database_status_query" in source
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
    assert '--tag "${{ needs.validate-tag.outputs.tag }}"' in workflow
    assert "needs: [validate-tag, verify-required-checks]" in workflow
    assert 'python scripts/release_version.py "${{ steps.resolve.outputs.tag }}"' in workflow
    assert "scripts/release_version.py --project-version" in workflow
    assert "workflow_dispatch:" in workflow
    assert "secrets.GHCR_TOKEN" in workflow


def _gate_artifacts(tmp_path: Path, *, missing_flow: bool = False) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    flows = {
        "authentication": True,
        "brain_creation": True,
        "plain_ingestion": True,
        "structured_ingestion": True,
        "task_completion": True,
        "context_retrieval": not missing_flow,
        "search": True,
        "console": True,
        "mcp": True,
    }
    smoke = {
        profile: {"flows": flows, "unexpected_5xx": 0} for profile in ("light", "heavy")
    }
    counts = {
        "brains": 1,
        "nodes": 2,
        "edges": 1,
        "chunks": 3,
        "vectors": 3,
        "observations": 0,
    }
    restore = {
        "before": counts,
        "after": counts,
        "retrieval_spot_checks": [{"match": True} for _ in range(10)],
    }
    latency = {
        profile: {
            "context": {
                "p50_ms": 5000,
                "p95_ms": 5500,
                "p99_ms": 5600,
                "online_llm_retrieval_loops": 0,
            },
            "search": {
                "p50_ms": 12,
                "p95_ms": 20,
                "p99_ms": 25,
                "excludes_embed_query": True,
            },
        }
        for profile in ("light", "heavy")
    }
    (tmp_path / "brainapi.spdx.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "smoke.json").write_text(json.dumps(smoke), encoding="utf-8")
    (tmp_path / "latency.json").write_text(json.dumps(latency), encoding="utf-8")
    (tmp_path / "restore-light.json").write_text(json.dumps(restore), encoding="utf-8")
    (tmp_path / "restore-heavy.json").write_text(json.dumps(restore), encoding="utf-8")
    (tmp_path / "security.json").write_text(
        json.dumps(
            {
                "high": 0,
                "critical": 0,
                "image_digest": "sha256:" + ("a" * 64),
                "archive_sha256": "b" * 64,
                "sbom": "brainapi.spdx.json",
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_dev_channel_skips_ledger_and_latency_claim_gates(tmp_path):
    artifacts = _gate_artifacts(tmp_path)
    assert parse_release_tag("v2.19.1-dev.0").channel == "dev"
    assert requires_product_claim_gates("v2.19.1-dev.0") is False
    evaluate(artifacts, tag="v2.19.1-dev.0")
    with pytest.raises(RuntimeError, match="LongMemEval"):
        evaluate(artifacts)
    with pytest.raises(RuntimeError, match="LongMemEval"):
        evaluate(artifacts, tag="v2.19.1-rc.1")
    with pytest.raises(RuntimeError, match="missing flows"):
        evaluate(_gate_artifacts(tmp_path / "broken", missing_flow=True), tag="v2.19.1-dev.0")


def test_mcp_has_only_one_lifespan_definition():
    source = (ROOT / "src" / "services" / "mcp" / "app.py").read_text(
        encoding="utf-8"
    )
    assert source.count("async def _lifespan") == 1


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")
@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_ci_smoke_only_exposes_local_http(profile):
    env = _compose_env(profile)
    env["BRAINPAT_TOKEN"] = "ci-system-token"
    config = subprocess.check_output(
        [
            "docker",
            "compose",
            "-f",
            str(DEPLOY / f"docker-compose.{profile}.yaml"),
            "-f",
            str(DEPLOY / "docker-compose.ci.yaml"),
            "config",
            "--format",
            "json",
        ],
        env=env,
    )
    (port,) = json.loads(config)["services"]["nginx"]["ports"]
    assert port["host_ip"] == "127.0.0.1"
    assert port["target"] == 80 and str(port["published"]) == "80"


def test_ci_profiles_enable_dense_search_without_online_llm():
    # BaseLoader reads the literal strings without interpreting Compose tags.
    override = yaml.load(
        (DEPLOY / "docker-compose.ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    environment = override["x-ci-model-environment"]
    assert "BRAIN_PAT_ENCRYPTION_KEY is required" in environment["BRAIN_PAT_ENCRYPTION_KEY"]
    assert environment["SEARCH_ENABLED"] == "true"
    assert environment["SEARCH_USE_DENSE"] == "true"
    assert environment["SEARCH_USE_BM25"] == "false"
    assert environment["CONTEXT_PASSAGE_MODE"] == "dense"
    assert "brainapi-conflict-worker" in override["services"]


@pytest.mark.parametrize("profile", ["light", "heavy"])
def test_compose_loads_image_plugins_and_runs_beat(profile):
    data = yaml.safe_load(
        (DEPLOY / f"docker-compose.{profile}.yaml").read_text(encoding="utf-8")
    )
    common = data["x-brainapi-common"]
    volume_targets = [item.split(":", 1)[1] for item in common["volumes"]]
    assert "/app/plugins" not in volume_targets
    assert "/app/custom-plugins" in volume_targets
    assert common["environment"]["PLUGINS_DIR"] == "/app/plugins"
    assert common["environment"]["PLUGINS_EXTRA_DIR"] == "/app/custom-plugins"
    assert (
        common["environment"]["CONFLICT_SCAN_DEDICATED_WORKER"]
        == "${CONFLICT_SCAN_DEDICATED_WORKER:-true}"
    )
    worker = data["services"]["brainapi-worker"]
    conflict = data["services"]["brainapi-conflict-worker"]
    worker_cmd = worker["command"]
    conflict_cmd = conflict["command"]
    assert "src.workers.run_worker" in worker_cmd
    assert "src.workers.run_worker" in conflict_cmd
    assert "-Q" not in worker_cmd
    assert worker["environment"]["CELERY_WORKER_ROLE"] == "ingest"
    assert conflict["environment"]["CELERY_WORKER_ROLE"] == "conflict_scan"
    assert "ports" not in conflict
    expected_concurrency = "--concurrency=1" if profile == "light" else "--concurrency=2"
    assert expected_concurrency in worker_cmd
    assert not any(str(item).startswith("--concurrency=") for item in conflict_cmd)
    beat = data["services"]["brainapi-beat"]
    assert "beat" in beat["command"]
    assert beat["command"].count("beat") == 1
    assert "tmpfs" in beat
    names = [name for name in data["services"] if name.endswith("-beat")]
    assert names == ["brainapi-beat"]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY plugins/ ./plugins/" in dockerfile
    assert "COPY --from=builder /app/plugins /app/plugins" in dockerfile
    assert "COPY LICENSE /app/LICENSE" in dockerfile
    assert 'VOLUME ["/app/custom-plugins"]' in dockerfile
    assert 'VOLUME ["/app/plugins"]' not in dockerfile
    entrypoint = (ROOT / "entrypoint.sh").read_text(encoding="utf-8")
    assert "PLUGINS_EXTRA_DIR" in entrypoint
    backup = (DEPLOY / "backup_restore.py").read_text(encoding="utf-8")
    assert "brainapi-beat" in backup
    assert "brainapi-conflict-worker" in backup
    guide = (ROOT / "docs" / "self-host.md").read_text(encoding="utf-8")
    for name in (
        "BRAINAPI_IMAGE",
        "BRAINAPI_ENV_FILE",
        "REDIS_PASSWORD",
        "NEO4J_ACCEPT_LICENSE_AGREEMENT",
        "PLUGINS_DIR",
        "PLUGINS_EXTRA_DIR",
        "CONFLICT_SCAN_DEDICATED_WORKER",
        "CONFLICT_SCAN_WORKER_CONCURRENCY",
        "SOURCE_SYNC_WEBHOOK_MAX_AGE_SECONDS",
        "SOURCE_SYNC_DELETE_MAX_RATIO",
        "SOURCE_SYNC_LIST_MAX_PAGES",
        "HELP_CENTER_RETIRE_MAX_RATIO",
        "HELP_CENTER_RECHECK_MAX_PAGES",
        "SPREADSHEET_EXPERIMENT_BRAINS",
        "BRAINPAT_SCOPES",
        "USAGE_CONTEXT_SECRET",
    ):
        assert name in guide
    assert "sk-" not in guide
    assert "password=" not in guide.lower()


def test_selfhost_docs_quote_busl_license_parameters():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Business Source License 1.1")
    assert "Additional Use Grant: None" in license_text
    assert "Change Date:          2030-08-13" in license_text
    assert "Change License:       Apache License, Version 2.0" in license_text
    assert "hello@lumen-labs.ai" in license_text
    for path in (ROOT / "docs" / "self-host.md", DEPLOY / "README.md"):
        text = path.read_text(encoding="utf-8")
        assert "Business Source License 1.1" in text
        assert "Additional Use Grant" in text and "None" in text
        assert "2030-08-13" in text
        assert "Apache License, Version 2.0" in text
        assert "hello@lumen-labs.ai" in text
        assert "non-production use of the Licensed Work" in text
        assert "must purchase a commercial license from the Licensor" in text


def test_selfhost_docs_cover_ocr_tags_backup_and_health():
    guide = (ROOT / "docs" / "self-host.md").read_text(encoding="utf-8")
    deploy_readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    assert "OCR_MODE=docling" in guide
    assert "opt-in" in guide
    assert '"version":"2.23.2"' in guide.replace(" ", "")
    assert "vX.Y.Z-<shortsha>" in guide
    assert "v2.23.2-5826a97b" in guide
    assert 'sudo install -d -m 700 -o "$USER" /srv/brainapi/backups' in deploy_readme
    assert "down -v" in deploy_readme
    assert "vX.Y.Z-<shortsha>" in deploy_readme
    assert '"version":"2.23.2"' in deploy_readme.replace(" ", "")
