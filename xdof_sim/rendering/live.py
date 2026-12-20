"""Live camera backend helpers for interactive simulation."""

from __future__ import annotations

from typing import Literal


LiveRenderBackend = Literal["mujoco", "mjwarp", "madrona"]


def create_live_camera_provider(
    *,
    model,
    data,
    backend: LiveRenderBackend,
    width: int,
    height: int,
    gpu_id: int | None = None,
    camera_names: tuple[str, ...] | None = None,
):
    """Create a live camera renderer for the current MuJoCo state."""
    # Vendored release: the camera-provider stack (xdof_sim.rendering.replay, which
    # wraps mujoco_warp / madrona) is not included. MuJoCoYAMEnv only calls this for
    # camera_backend != "mujoco"; with "mujoco" it uses mujoco.Renderer directly.
    raise NotImplementedError(
        f"camera_backend={backend!r} is not included in this release of xdof_sim; "
        "use camera_backend='mujoco'."
    )
