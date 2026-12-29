from __future__ import annotations

from src.core.plugins.report import configured_failure_policy


def resolve_failure_policy() -> str:
    policy = configured_failure_policy()
    if policy not in {"fail", "warn"}:
        raise RuntimeError("PLUGIN_FAILURE_POLICY must be 'fail' or 'warn'")
    return policy


def enforce_plugin_results(results: dict[str, bool]) -> None:
    policy = resolve_failure_policy()
    failed = sorted(name for name, loaded in results.items() if not loaded)
    if failed and policy == "fail":
        raise RuntimeError(f"Required plugins failed to load: {', '.join(failed)}")
