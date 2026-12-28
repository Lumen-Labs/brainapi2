#!/bin/bash
set -e

plugin_failure_policy="${PLUGIN_FAILURE_POLICY:-}"
if [ -z "$plugin_failure_policy" ]; then
    if [ "${ENV:-production}" = "development" ]; then
        plugin_failure_policy="warn"
    else
        plugin_failure_policy="fail"
    fi
fi
if [ "$plugin_failure_policy" != "fail" ] && [ "$plugin_failure_policy" != "warn" ]; then
    echo "[brainapi] PLUGIN_FAILURE_POLICY must be 'fail' or 'warn'" >&2
    exit 64
fi

if [ -d /app/.cache ]; then
    chown -R appuser:appuser /app/.cache 2>/dev/null || true
fi

mkdir -p /app/plugins
chown -R appuser:appuser /app/plugins 2>/dev/null || true

mkdir -p /app/backups
chown appuser:appuser /app/backups 2>/dev/null || true

if [ -n "$BRAINAPI_PLUGINS" ]; then
    if ! setpriv --reuid=appuser --regid=appuser --init-groups -- \
        /app/.venv/bin/python -m src.core.plugins.cli plugins sync; then
        if [ "$plugin_failure_policy" = "fail" ]; then
            echo "[brainapi] Failed to install required plugins from BRAINAPI_PLUGINS" >&2
            exit 1
        fi
        echo "[brainapi] WARNING: Failed to install some plugins from BRAINAPI_PLUGINS" >&2
    fi
fi

exec setpriv --reuid=appuser --regid=appuser --init-groups -- \
    /app/.venv/bin/python "$@"
