"""Tests for C++17 fetchbench_core: kinematics, C-ABI parity, retiming, geometry & FCL ExactMeshAuditor."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol import _core
from fetchbench_protocol.constants import (
    COLLISION_CVX_SHA256,
    CONTACT_POLICY,
    FR3_LINK_OBJ_FILES,
    FR3_Q_MAX,
    FR3_Q_MIN,
    FR3_V_MAX,
    resolve_core_shared_lib,
)
from fetchbench_protocol.runtime.backend import DryRunSimBackend
from fetchbench_protocol.runtime.ig_worker import CoreCBridge
from fetchbench_protocol.runtime.orchestrator import _get_synthetic_fr3_meshes

_ENV_FR3_DIR = os.environ.get("FETCHBENCH_ROBOT_DESC_DIR", "").strip()
SCRATCH_FR3_DIR = Path(_ENV_FR3_DIR) if _ENV_FR3_DIR else Path("__unset_fr3_dir__")
HAS_REAL_FR3_MESHES = bool(_ENV_FR3_DIR) and (SCRATCH_FR3_DIR / "collision_cvx" / "link0.obj").is_file()


def test_fk_and_c_abi_parity() -> None:
    bridge = CoreCBridge(resolve_core_shared_lib())
    rng = np.random.default_rng(7)
    qs = rng.uniform(FR3_Q_MIN + 0.05, FR3_Q_MAX - 0.05, size=(16, 7))

    for q in qs:
        T_pybind = np.asarray(_core.hand_pose(q), dtype=np.float64)
        T_cabi = bridge.hand_pose(q)
        assert np.allclose(T_pybind, T_cabi, atol=1e-15, rtol=0.0)
        R = T_pybind[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12

    fk = np.asarray(_core.fk_batch(qs), dtype=np.float64)
    assert fk.shape == (16, 11, 4, 4)
    # Body index 8 is panda_hand
    hand_idx = fb.constants.MOVING_BODY_NAMES.index("panda_hand")
    for i, q in enumerate(qs):
        assert np.allclose(fk[i, hand_idx], _core.hand_pose(q), atol=1e-14)


def test_limits_so3_and_goal_matching() -> None:
    q_ok = DryRunSimBackend.DEFAULT_HOME.copy()
    assert _core.check_limits(q_ok, tol=1e-4) is True
    q_bad = q_ok.copy()
    q_bad[5] = 0.0  # Below j6 min (0.5445)
    assert _core.check_limits(q_bad, tol=1e-4) is False
    q_nan = q_ok.copy()
    q_nan[0] = np.nan
    assert _core.check_limits(q_nan, tol=1e-4) is False

    # SO(3) checks
    R_ok = np.eye(3)[None, :, :]
    assert _core.check_so3_batch(R_ok, tol=1e-4)["ok"] is True
    R_refl = np.diag([1.0, 1.0, -1.0])[None, :, :]
    assert _core.check_so3_batch(R_refl, tol=1e-4)["ok"] is False

    # Pose goal matching with pre-grasp offset
    T = np.asarray(_core.hand_pose(q_ok), dtype=np.float64)
    p_grasp = T[:3, 3] + 0.04 * T[:3, 2]
    g = fb.GraspPose(translation_m=p_grasp, rotation=T[:3, :3])
    targets = np.stack([g.to_pq7_wxyz()], axis=0)
    assert _core.match_pose_goal(q_ok, targets, pre_offset_m=0.04, pos_tol_m=0.005, rot_tol_rad=0.05) == 0
    assert _core.match_pose_goal(q_ok, targets, pre_offset_m=0.10, pos_tol_m=0.005, rot_tol_rad=0.05) is None

    # Joint goal matching
    assert _core.match_joint_goal(q_ok, q_ok[None, :], joint_tol_rad=1e-3) == 0
    assert _core.match_joint_goal(q_ok, (q_ok + 0.05)[None, :], joint_tol_rad=1e-3) is None


def test_retime_official_vs_legacy_and_validation() -> None:
    q0 = DryRunSimBackend.DEFAULT_HOME
    q1 = DryRunSimBackend.DEFAULT_APPROACH_Q
    path = np.linspace(q0, q1, 5)

    cmd_off = _core.retime_official(path, velocity_scale=0.1, acceleration_scale=0.1, dt=0.01, hold_steps=10, num_step_repeat=2)
    assert cmd_off.dtype == np.float32
    assert cmd_off.shape[1] == 7
    assert np.allclose(cmd_off[0], q0, atol=1e-4)
    assert np.allclose(cmd_off[-1], q1, atol=1e-4)
    # Last 20 frames (10 hold_steps * num_step_repeat=2) must hold steady at q1
    assert np.allclose(cmd_off[-20:], q1[None, :], atol=1e-4)
    # Per-frame step must respect per-joint V_MAX * 0.1 * dt (+ float32 margin)
    dq = np.abs(np.diff(cmd_off.astype(np.float64), axis=0))
    assert np.all(dq <= FR3_V_MAX[None, :] * 0.1 * 0.01 + 1e-4)

    v_off = _core.validate_commands(cmd_off, max_step_rad=0.02, limit_tol_rad=1e-4, max_frames=20000)
    assert v_off["ok"] is True
    assert v_off["command_sha256"] == _core.command_sha256(cmd_off)

    # C-ABI retimer must match pybind retimer bit-for-bit
    bridge = CoreCBridge(resolve_core_shared_lib())
    cmd_cabi = bridge.retime(path, profile="official")
    assert np.array_equal(cmd_off, cmd_cabi)

    # Legacy cosine retimer
    max_step = float(np.min(FR3_V_MAX)) * 0.1 * 0.01
    cmd_leg = _core.retime_cosine_legacy(path, max_step_rad=max_step, num_step_repeat=2)
    assert _core.validate_commands(cmd_leg, max_step_rad=0.02)["ok"] is True

    # Invalid jump trajectory rejected by validate_commands
    bad_jump = np.vstack([q0, q1]).astype(np.float32)
    assert _core.validate_commands(bad_jump, max_step_rad=0.02)["ok"] is False


def test_exact_mesh_auditor_policies_and_dedup(tmp_path: Path) -> None:
    auditor = fb.ExactAuditor(verify_hashes=True)
    assert auditor.mesh_source == "fetchbench_collision_coacd"

    table_tf = np.eye(4, dtype=np.float64)
    table_tf[:3, 3] = [0.0, 0.0, -0.05]
    table_scene = [{"name": "table", "box_extents": [0.8, 1.2, 0.1], "world_from_mesh": table_tf}]

    # 1. Home pose vs table: panda_link0/table is exempt -> 0 collisions; repeated frames deduped
    q_rep = np.repeat(DryRunSimBackend.DEFAULT_HOME[None, :], 10, axis=0)
    rep = auditor.audit_phase("approach", q_rep, table_scene)
    assert rep.col_steps == 0
    assert rep.audited_pts == 10
    assert rep.dedup_frames_skipped == 9

    # 2. panda_link0 non-table obstacle MUST be caught (check_link0=True)
    link0_obs = np.eye(4, dtype=np.float64)
    link0_obs[:3, 3] = [0.0, 0.0, 0.05]
    rep_l0 = auditor.audit_phase(
        "approach",
        DryRunSimBackend.DEFAULT_HOME[None, :],
        table_scene + [{"name": "scene_base_blocker", "box_extents": [0.12, 0.12, 0.12], "world_from_mesh": link0_obs}],
    )
    assert rep_l0.col_steps == 1
    assert rep_l0.col_body == "panda_link0"
    assert rep_l0.scene_col_steps == 1

    # 3. Retrieval k_start=1 + +2.5mm Z-lift policy:
    # Place a shelf surface at z_top = obj_bottom + 1.5mm under carried object at frame 0 & 1.
    # With +2.5mm Z-lift, the carried object clears the shelf by +1.0mm -> 0 collisions!
    # With 0.0mm lift, it penetrates by 1.5mm -> collision detected!
    q_ret = np.repeat(DryRunSimBackend.DEFAULT_APPROACH_Q[None, :], 4, axis=0)
    T_hand = np.asarray(_core.hand_pose(DryRunSimBackend.DEFAULT_APPROACH_Q), dtype=np.float64)
    hfo = np.eye(4, dtype=np.float64)
    hfo[:3, 3] = [0.0, 0.0, 0.12]
    obj_world_pos = (T_hand @ hfo)[:3, 3]
    # Carried box is 0.04m cube -> bottom at obj_world_pos[2] - 0.02
    # Shelf box height 0.02m -> top at shelf_z + 0.01. Set top = bottom + 0.0015 (1.5mm overlap before lift).
    shelf_tf = np.eye(4, dtype=np.float64)
    shelf_tf[:3, 3] = [obj_world_pos[0], obj_world_pos[1], obj_world_pos[2] - 0.02 + 0.0015 - 0.01]
    shelf_scene = table_scene + [{"name": "shelf_surface", "box_extents": [0.2, 0.2, 0.02], "world_from_mesh": shelf_tf}]

    rep_lifted = auditor.audit_phase(
        "retrieval",
        q_ret,
        shelf_scene,
        carried_box_extents=(0.04, 0.04, 0.04),
        hand_from_object=hfo,
    )
    assert rep_lifted.audited_pts == 3  # k_start = 1 skips frame 0
    assert rep_lifted.carried_col_steps == 0

    rep_unlifted = auditor.audit_phase(
        "retrieval",
        q_ret,
        shelf_scene,
        carried_box_extents=(0.04, 0.04, 0.04),
        hand_from_object=hfo,
        carried_z_lift_m=0.0,
    )
    assert rep_unlifted.carried_col_steps == 3
    assert rep_unlifted.col_body == "carried_goal"


def test_bundled_coacd_sha256_tamper_concave_clearance_and_self_collision(tmp_path: Path) -> None:
    # 1. Bundled collision_coacd/*.obj tamper rejection (1-byte modification MUST raise RuntimeError)
    coacd_copy = tmp_path / "collision_coacd"
    shutil.copytree(fb.constants.COLLISION_COACD_DIR, coacd_copy)
    with open(coacd_copy / "link5.obj", "ab") as f:
        f.write(b"\n# tampered\n")
    with pytest.raises(RuntimeError, match="SHA-256"):
        fb.ExactAuditor(tmp_path, mesh_source="fetchbench_collision_coacd", verify_hashes=True)

    # 2. Bundled CoACD auditor verifies clean home pose & catches folded elbow self-collision
    auditor = fb.ExactAuditor(verify_hashes=True)
    assert auditor.audit_phase("approach", DryRunSimBackend.DEFAULT_HOME[None, :], []).self_col_steps == 0
    q_self = np.array([[0.0, 1.5, 0.0, -3.0, 0.0, 3.6, 0.0]], dtype=np.float64)
    rep_self = auditor.audit_phase("approach", q_self, [])
    assert rep_self.self_col_steps == 1
    assert rep_self.col_steps == 1

    # 3. Concave recess clearance check on panda_link5:
    # A small probe placed inside link5's true concave pocket (outside all 24 CoACD pieces yet
    # strictly inside link5's single convex hull) MUST report 0 collisions under CoACD, whereas a
    # probe on link5's true forearm body MUST trigger collision!
    q0 = DryRunSimBackend.DEFAULT_HOME
    T_l5 = np.asarray(_core.fk_batch(q0[None, :]), dtype=np.float64)[0, 5]
    # In link5 local frame, forearm shaft runs near (0, +0.05, -0.18) while (0, -0.05, -0.22) is in the concave cutout
    # Verify dynamically against loaded link5 vertices so the test is exact and self-contained.
    import trimesh

    from fetchbench_protocol.planners.ompl_rrtconnect import _load_obj_convex_pieces

    _, _, pieces = _load_obj_convex_pieces(trimesh, fb.constants.COLLISION_COACD_DIR / "link5.obj")
    assert len(pieces) == 24
    # Find a point inside link5's outer convex hull that is >= 15 mm outside every concave piece
    m_l5 = trimesh.load(str(fb.constants.COLLISION_COACD_DIR / "link5.obj"), force="mesh")
    ch_l5 = m_l5.convex_hull
    rng = np.random.default_rng(0)
    bmin, bmax = ch_l5.bounds
    cand = rng.uniform(bmin, bmax, size=(4000, 3))
    ch_n = np.asarray(ch_l5.face_normals, dtype=np.float64)
    ch_d = np.einsum("ij,ij->i", ch_n, np.asarray(ch_l5.triangles_center, dtype=np.float64))
    in_hull = np.max(cand @ ch_n.T - ch_d[None, :], axis=1) < -0.012
    cand = cand[in_hull]
    out_dist = np.full(len(cand), np.inf)
    for _pc, _pr, fn, fd in pieces:
        out_dist = np.minimum(out_dist, np.max(cand @ fn.T - fd[None, :], axis=1))
    best_idx = int(np.argmax(out_dist))
    assert float(out_dist[best_idx]) > 0.015  # >15 mm deep concave pocket on link5
    pocket_world = (T_l5[:3, :3] @ cand[best_idx]) + T_l5[:3, 3]
    probe_tf = np.eye(4, dtype=np.float64)
    probe_tf[:3, 3] = pocket_world
    rep_pocket = auditor.audit_phase(
        "approach",
        q0[None, :],
        [{"name": "concave_pocket_probe", "box_extents": [0.008, 0.008, 0.008], "world_from_mesh": probe_tf}],
    )
    assert rep_pocket.col_steps == 0

    # Moving the same probe onto a surface vertex of link5 MUST trigger panda_link5 collision
    surf_pt = np.asarray(m_l5.vertices[0], dtype=np.float64)
    solid_world = (T_l5[:3, :3] @ surf_pt) + T_l5[:3, 3]
    solid_tf = np.eye(4, dtype=np.float64)
    solid_tf[:3, 3] = solid_world
    rep_solid = auditor.audit_phase(
        "approach",
        q0[None, :],
        [{"name": "solid_link5_probe", "box_extents": [0.008, 0.008, 0.008], "world_from_mesh": solid_tf}],
    )
    assert rep_solid.col_steps == 1
    assert rep_solid.col_body == "panda_link5"


@pytest.mark.skipif(not HAS_REAL_FR3_MESHES, reason="Official FR3 collision_cvx/*.obj not cached locally")
def test_real_fr3_sha256_tamper_rejection_and_self_collision(tmp_path: Path) -> None:
    # Copy real legacy collision_cvx meshes and tamper 1 byte of link5.obj -> MUST raise RuntimeError
    cvx_copy = tmp_path / "collision_cvx"
    shutil.copytree(SCRATCH_FR3_DIR / "collision_cvx", cvx_copy)
    with open(cvx_copy / "link5.obj", "ab") as f:
        f.write(b"\n# tampered\n")
    with pytest.raises(RuntimeError, match="SHA-256"):
        fb.ExactAuditor(tmp_path, mesh_source="fetchbench_collision_cvx", verify_hashes=True)

    # Self-collision detection on legacy official FR3 collision_cvx meshes
    auditor = fb.ExactAuditor(SCRATCH_FR3_DIR, mesh_source="fetchbench_collision_cvx", verify_hashes=True)
    # Fold elbow + wrist sharply back into link1/link2 torso
    q_self = np.array([[0.0, 1.5, 0.0, -3.0, 0.0, 3.6, 0.0]], dtype=np.float64)
    rep_self = auditor.audit_phase("approach", q_self, [])
    assert rep_self.self_col_steps == 1
    assert rep_self.col_steps == 1


def test_geometry_ops_sampling_and_sphere_fitting(tmp_path: Path) -> None:
    mesh_path = (
        str(SCRATCH_FR3_DIR / "collision_cvx" / "link5.obj")
        if HAS_REAL_FR3_MESHES
        else _get_synthetic_fr3_meshes()["panda_link5"]
    )
    tf = np.eye(4, dtype=np.float64)
    surf = _core.sample_surface_points(mesh_path, tf, num_points=512, seed=123)
    assert surf.shape == (512, 3) and surf.dtype == np.float32 and np.isfinite(surf).all()

    edges = _core.sample_mesh_edge_points(mesh_path, tf, step_m=0.01, voxel_dedup_m=0.005)
    assert edges.ndim == 2 and edges.shape[1] == 3 and len(edges) > 20

    spheres = _core.fit_spheres_from_cloud(surf.astype(np.float64), max_spheres=32, voxel_m=0.005)
    assert spheres.ndim == 2 and spheres.shape[1] == 4 and 1 <= len(spheres) <= 32
    assert np.all(spheres[:, 3] > 0.0)
