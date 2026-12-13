"""Tests for official FetchBench `assets_root` mounting, multi-component OBJ splitting & MuJoCo rollout."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

import fetchbench_protocol as fb
from fetchbench_protocol.runtime.assets import _split_obj_for_mujoco
from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner

_ENV_FR3_DIR = os.environ.get("FETCHBENCH_ROBOT_DESC_DIR", "").strip()
_CANDIDATE_FR3_DIR = Path(_ENV_FR3_DIR) if _ENV_FR3_DIR else None
REAL_FR3_OPT = (
    _CANDIDATE_FR3_DIR
    if (_CANDIDATE_FR3_DIR is not None and (_CANDIDATE_FR3_DIR / "collision_cvx" / "link0.obj").is_file())
    else None
)


def test_multicomponent_scene_obj_splits_for_mujoco_convex_safety(tmp_path: Path) -> None:
    """Two separated shelf boards in one OBJ MUST split into 2 files so MuJoCo never convex-fills the gap."""
    b1 = trimesh.creation.box(extents=[0.4, 0.4, 0.02])
    b1.apply_translation([0.0, 0.0, 0.0])
    b2 = trimesh.creation.box(extents=[0.4, 0.4, 0.02])
    b2.apply_translation([0.0, 0.0, 0.30])
    combined = trimesh.util.concatenate([b1, b2])
    obj_path = tmp_path / "two_board_shelf.obj"
    combined.export(str(obj_path))

    parts = _split_obj_for_mujoco(obj_path, tmp_path / "cache")
    assert len(parts) == 2
    assert all(p.is_file() for p in parts)
    # Second call hits disk cache identically
    parts2 = _split_obj_for_mujoco(obj_path, tmp_path / "cache")
    assert parts2 == parts


@pytest.mark.parametrize("obs", ["mesh", "full_pc", "partial_pc"])
def test_mounted_fetchbench_assets_root_end_to_end(tmp_path: Path, obs: str) -> None:
    aroot = fb.create_synthetic_fetchbench_assets(tmp_path / "assets", scene_name="RigidObjDesk_0", num_tasks=2)
    loader = fb.FetchBenchAssetLoader(aroot)
    spec = loader.load_task("RigidObjDesk_0", 0)
    assert spec.scene_name == "RigidObjDesk_0"
    assert spec.category == "on_table"
    assert len(spec.scene_parts) == 2
    assert len(spec.objects) == 2
    assert len(spec.ga_grasps_pq7) == 1
    assert len(spec.camera_lookats) == 2

    priv, pub = fb.generate_ed25519_keypair()
    out_dir = tmp_path / f"sub_{obs}"
    rep = fb.evaluate(
        _ReferenceCalibrationPlanner(),
        track="motion_planning",
        observation=obs,
        scenes={"RigidObjDesk_0": [0, 1]},
        backend="mujoco",
        assets_root=aroot,
        record_replay=True,
        robot_description_dir=REAL_FR3_OPT,
        output_dir=out_dir,
        sign_key=("mount-test-v2", priv),
        method_name=f"mount_{obs}",
    )
    assert rep.sim_invariants["assets_mounted"] is True
    assert rep.summary["metrics"]["strict_cf"]["count"] == 2
    assert rep.summary["metrics"]["app_gt_mesh_col"]["count"] == 0
    assert rep.summary["metrics"]["ret_gt_mesh_col"]["count"] == 0

    verdict = fb.validate_submission(out_dir, evaluator_public_keys={"mount-test-v2": pub})
    assert verdict["valid"] is True and verdict["receipt_verified"] is True
