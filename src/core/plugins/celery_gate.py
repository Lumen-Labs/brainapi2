from __future__ import annotations

from typing import Any, Iterable, Optional

from src.core.plugins.gate import SCOPE_BRAIN, PluginNotEnabledError, plugin_gate

_task_owners: dict[str, str] = {}


def register_task_owners(task_names: Iterable[str], plugin: str) -> None:
    for name in task_names:
        _task_owners[str(name)] = plugin


def task_owner(task_name: str) -> Optional[str]:
    return _task_owners.get(task_name)


def reset_task_owners() -> None:
    _task_owners.clear()


def _brain_id_from_call(args: tuple, kwargs: dict[str, Any]) -> Optional[str]:
    value = kwargs.get("brain_id")
    if value is None and args:
        value = args[0]
    return str(value) if isinstance(value, str) and value else None


def install_celery_gate(app: Any) -> None:
    base = app.Task

    class GatedTask(base):
        abstract = True

        def __call__(self, *args: Any, **kwargs: Any):
            plugin = task_owner(self.name)
            if (
                plugin
                and plugin_gate.required()
                and plugin_gate.scope_of(plugin) == SCOPE_BRAIN
            ):
                brain_id = _brain_id_from_call(args, kwargs)
                if not brain_id:
                    raise PluginNotEnabledError("", plugin)
                plugin_gate.require(brain_id, plugin)
            return super().__call__(*args, **kwargs)

    app.Task = GatedTask
