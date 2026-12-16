"""Registry for Python-side task runtimes."""

from __future__ import annotations

from typing import TypeAlias

import mujoco

from xdof_sim.task_runtime.base import TaskRuntime
from xdof_sim.task_registry import resolve_env_task_name
from xdof_sim.task_specs import SimTaskSpec


TaskRuntimeFactory: TypeAlias = type[TaskRuntime]

# Vendored release: none of the included tasks (bottles / mugs / sweep) has a runtime.
_TASK_RUNTIMES: dict[str, TaskRuntimeFactory] = {}


def make_task_runtime(
    task: str | SimTaskSpec | None,
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> TaskRuntime | None:
    """Instantiate and bind the task runtime for a task, if one is registered."""

    env_task = resolve_env_task_name(task)
    if env_task is None:
        return None

    runtime_cls = _TASK_RUNTIMES.get(env_task)
    if runtime_cls is None:
        return None

    runtime = runtime_cls()
    runtime.bind(model, data)
    return runtime
