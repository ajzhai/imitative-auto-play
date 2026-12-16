"""Shared task-resolution helpers for env construction and replay."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from xdof_sim.task_specs import SimTaskSpec, maybe_get_task_spec


_MODELS_DIR = Path(__file__).parent / "models"


@dataclass(frozen=True)
class SceneTaskSpec:
    """Low-level scene task definition used by the simulator runtime."""

    name: str
    scene_xml: Path
    physics_defaults: tuple[tuple[str, Any], ...] = ()

    def physics_kwargs(self) -> dict[str, Any]:
        return dict(self.physics_defaults)


@dataclass(frozen=True)
class ResolvedTask:
    """Resolved task metadata spanning prompt specs and scene/runtime data."""

    request_name: str | None
    env_task: str | None
    task_spec: SimTaskSpec | None
    scene_task: SceneTaskSpec | None


_SCENE_TASKS: tuple[SceneTaskSpec, ...] = (
    # Vendored release: only the default scene (loaded by MuJoCoYAMEnv before
    # reload_from_model swaps in a recorded scene) is included.
    SceneTaskSpec(name="bottles", scene_xml=_MODELS_DIR / "yam_bottles_scene.xml"),
)

_SCENE_TASK_LOOKUP = {spec.name: spec for spec in _SCENE_TASKS}
_SCENE_TASK_ALIASES = {
    "water_bottles": "put_bottles",
}

SCENE_XMLS: dict[str, Path] = {
    spec.name: spec.scene_xml
    for spec in _SCENE_TASKS
}

DEFAULT_SCENE_XML = Path(
    os.environ.get("MUJOCO_SCENE_XML", str(SCENE_XMLS["bottles"]))
)


def list_scene_tasks() -> tuple[SceneTaskSpec, ...]:
    """Return all known low-level scene tasks."""

    return _SCENE_TASKS


def list_scene_task_names() -> tuple[str, ...]:
    """Return all valid low-level scene task names."""

    return tuple(spec.name for spec in _SCENE_TASKS)


def resolve_env_task_name(task: str | SimTaskSpec | None) -> str | None:
    """Resolve a user-facing task or prompt alias into a scene task name."""

    if task is None:
        return None
    if isinstance(task, SimTaskSpec):
        return _SCENE_TASK_ALIASES.get(task.env_task, task.env_task)

    spec = maybe_get_task_spec(task)
    if spec is not None:
        return _SCENE_TASK_ALIASES.get(spec.env_task, spec.env_task)
    return _SCENE_TASK_ALIASES.get(task, task)


def maybe_get_scene_task_spec(task: str | SimTaskSpec | None) -> SceneTaskSpec | None:
    """Resolve the low-level scene task definition, if available."""

    env_task = resolve_env_task_name(task)
    if env_task is None:
        return None
    return _SCENE_TASK_LOOKUP.get(env_task)


def get_scene_task_spec(task: str | SimTaskSpec) -> SceneTaskSpec:
    """Resolve the low-level scene task definition or raise."""

    spec = maybe_get_scene_task_spec(task)
    if spec is None:
        available = ", ".join(list_scene_task_names())
        raise KeyError(f"Unknown scene task {task!r}. Available: {available}")
    return spec


def resolve_task(task: str | SimTaskSpec | None) -> ResolvedTask:
    """Resolve prompt/task aliases into both task-spec and scene-task data."""

    request_name: str | None
    if task is None:
        request_name = None
    elif isinstance(task, SimTaskSpec):
        request_name = task.name
    else:
        request_name = task

    task_spec = task if isinstance(task, SimTaskSpec) else maybe_get_task_spec(task)
    scene_task = maybe_get_scene_task_spec(task_spec or task)
    env_task = scene_task.name if scene_task is not None else resolve_env_task_name(task_spec or task)
    return ResolvedTask(
        request_name=request_name,
        env_task=env_task,
        task_spec=task_spec,
        scene_task=scene_task,
    )


def get_task_scene_xml(task: str | SimTaskSpec | None) -> Path | None:
    """Return the XML path for a task if it maps to a known scene."""

    scene_task = maybe_get_scene_task_spec(task)
    return None if scene_task is None else scene_task.scene_xml


def get_task_physics_defaults(task: str | SimTaskSpec | None) -> dict[str, Any]:
    """Return task-specific physics overrides for a scene task."""

    scene_task = maybe_get_scene_task_spec(task)
    if scene_task is None:
        return {}
    return scene_task.physics_kwargs()


def get_task_randomizer(task: str | SimTaskSpec | None) -> Any:
    """Return the scene randomizer associated with a task, if any."""

    env_task = resolve_env_task_name(task)
    if env_task is None:
        return None
    raise NotImplementedError(
        f"Task randomizers (xdof_sim.randomization) are not included in this release; "
        f"cannot randomize task {env_task!r}. Call reset(randomize=False)."
    )


__all__ = [
    "DEFAULT_SCENE_XML",
    "ResolvedTask",
    "SCENE_XMLS",
    "SceneTaskSpec",
    "get_scene_task_spec",
    "get_task_physics_defaults",
    "get_task_randomizer",
    "get_task_scene_xml",
    "list_scene_task_names",
    "list_scene_tasks",
    "maybe_get_scene_task_spec",
    "resolve_env_task_name",
    "resolve_task",
]
