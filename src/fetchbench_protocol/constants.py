"""Locked protocol constants and package-bundled FetchBench++ assets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from fetchbench_protocol import _core
except ImportError:
    _core = None  # Planner-only container without libfcl-dev can still use `fb.Planner` & `fb.serve`!

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
ROBOT_DIR = ASSETS_DIR / "robot"
SCHEMAS_DIR = ASSETS_DIR / "schemas"


def _load_asset_json(rel_path: str) -> Any:
    return json.loads((ASSETS_DIR / rel_path).read_text(encoding="utf-8"))


UPSTREAM_LOCK: dict[str, Any] = _load_asset_json("upstream_lock.json")
PROTOCOL_VERSION: str = UPSTREAM_LOCK["protocol_version"]
UPSTREAM_REPO: str = UPSTREAM_LOCK["upstream_repo"]
UPSTREAM_COMMIT: str = UPSTREAM_LOCK["upstream_commit"]
UPSTREAM_FILE_SHA256: dict[str, str] = UPSTREAM_LOCK["upstream_file_sha256"]
LOCKED_SIM_INVARIANTS: dict[str, Any] = UPSTREAM_LOCK["locked_sim_invariants"]
GOAL_MATCH_TOLERANCES: dict[str, float] = UPSTREAM_LOCK["goal_match_tolerances"]
AUDIT_POLICY: dict[str, Any] = UPSTREAM_LOCK["audit_policy"]
TRACK_B_DEFAULT_PLANNER: dict[str, Any] = UPSTREAM_LOCK["track_b_default_planner"]
CUROBO_FR3_SPHERE_MODEL: dict[str, Any] = UPSTREAM_LOCK["curobo_fr3_sphere_model"]

CONTACT_POLICY: dict[str, Any] = _load_asset_json("contact_policy.json")
SCORE_MASKS: dict[str, Any] = _load_asset_json("score_masks.json")
COLLISION_COACD_SHA256: dict[str, str] = _load_asset_json("robot/collision_coacd_sha256.json")
COLLISION_CVX_SHA256: dict[str, str] = _load_asset_json("robot/collision_cvx_sha256.json")
COLLISION_COACD_DIR: Path = ROBOT_DIR / "collision_coacd"
DEFAULT_AUDITOR_MESH_SOURCE: str = str(AUDIT_POLICY.get("auditor_mesh_source", "fetchbench_collision_coacd"))
AUDITOR_MESH_SHA256_BY_SOURCE: dict[str, dict[str, str]] = {
    "fetchbench_collision_coacd": COLLISION_COACD_SHA256,
    "fetchbench_collision_cvx": COLLISION_CVX_SHA256,
}
PUBLIC_TASKS_RAW: list[dict[str, Any]] = _load_asset_json("public_tasks.json")

PUBLIC_TASKS: dict[tuple[str, int], str] = {
    (row["scene_name"], int(row["task_id"])): str(row["category"]) for row in PUBLIC_TASKS_RAW
}
PUBLIC_SCENES: tuple[str, ...] = tuple(dict.fromkeys(row["scene_name"] for row in PUBLIC_TASKS_RAW))
CATEGORIES: dict[str, int] = {"on_table": 4, "in_drawer": 8, "on_shelf": 22, "in_basket": 18}

BUCKETS: tuple[str, ...] = (
    "success",
    "start_invalid",
    "approach_plan_fail",
    "approach_collision",
    "physical_grasp_slip",
    "retrieval_plan_fail",
    "retrieval_collision",
)

URDF_PATH: Path = ROBOT_DIR / "franka_r3_cvx.urdf"
COACD_URDF_PATH: Path = ROBOT_DIR / "franka_r3_coacd.urdf"
CUROBO_FR3_CUSTOM_SPHERES_YML: Path = ROBOT_DIR / "curobo_fr3_custom_spheres.yml"
URDF_EXPECTED_SHA256: str = (
    str(_core.URDF_EXPECTED_SHA256)
    if _core is not None
    else "23ef0f40b7ceb91eb67eaee1149c34ae86a5f5a88c3ad5d592ee5d6df2791e1b"
)

# Exact FR3 kinematic constants (sourced from C++ _core when compiled, byte-identical fallback for planner-only containers)
FR3_Q_MIN: np.ndarray = (
    np.asarray(_core.FR3_Q_MIN, dtype=np.float64)
    if _core is not None
    else np.array([-2.7437, -1.7837, -2.9000, -3.0421, -2.8065, 0.5445, -3.0159], dtype=np.float64)
)
FR3_Q_MAX: np.ndarray = (
    np.asarray(_core.FR3_Q_MAX, dtype=np.float64)
    if _core is not None
    else np.array([2.7437, 1.7837, 2.9000, -0.1518, 2.8065, 4.5169, 3.0159], dtype=np.float64)
)
FR3_V_MAX: np.ndarray = (
    np.asarray(_core.FR3_V_MAX, dtype=np.float64)
    if _core is not None
    else np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100], dtype=np.float64)
)
FR3_A_MAX: np.ndarray = (
    np.asarray(_core.FR3_A_MAX, dtype=np.float64)
    if _core is not None
    else np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0], dtype=np.float64)
)
MOVING_BODY_NAMES: tuple[str, ...] = (
    tuple(_core.MOVING_BODY_NAMES)
    if _core is not None
    else (
        "panda_link0", "panda_link1", "panda_link2", "panda_link3",
        "panda_link4", "panda_link5", "panda_link6", "panda_link7",
        "panda_hand", "panda_leftfinger", "panda_rightfinger", "carried_goal",
    )
)

# Official FetchBench free-space retrieval target poses (pq7: x, y, z, qw, qx, qy, qz)
FREE_SPACE_GOAL_POSES: np.ndarray = np.asarray(
    LOCKED_SIM_INVARIANTS["free_space_goal_poses_pq7"], dtype=np.float64
)

# Official FR3 legacy collision_cvx filenames inside franka_description/meshes/collision_cvx/
FR3_LINK_OBJ_FILES: dict[str, str] = {
    "panda_link0": "link0.obj",
    "panda_link1": "link1.obj",
    "panda_link2": "link2.obj",
    "panda_link3": "link3.obj",
    "panda_link4": "link4.obj",
    "panda_link5": "link5.obj",
    "panda_link6": "link6.obj",
    "panda_link7": "link7.obj",
    "panda_hand": "hand.obj",
    "panda_leftfinger": "finger_4part.obj",
    "panda_rightfinger": "finger_4part.obj",
}

# Official FR3 CoACD concave convex-decomposition filenames inside assets/robot/collision_coacd/
FR3_COACD_LINK_OBJ_FILES: dict[str, str] = {
    "panda_link0": "link0.obj",
    "panda_link1": "link1.obj",
    "panda_link2": "link2.obj",
    "panda_link3": "link3.obj",
    "panda_link4": "link4.obj",
    "panda_link5": "link5.obj",
    "panda_link6": "link6.obj",
    "panda_link7": "link7.obj",
    "panda_hand": "hand.obj",
    "panda_leftfinger": "finger.obj",
    "panda_rightfinger": "finger.obj",
}


def resolve_core_shared_lib() -> Path:
    """Return path to libfetchbench_core.so (C-ABI shared library for ig_py38 ctypes)."""
    candidate = PACKAGE_DIR / "libfetchbench_core.so"
    if candidate.is_file():
        return candidate
    core_dir = Path(_core.__file__).resolve().parent
    alt = core_dir / "libfetchbench_core.so"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"libfetchbench_core.so not found in {PACKAGE_DIR} or {core_dir}")
