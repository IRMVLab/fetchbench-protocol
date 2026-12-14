"""Regression tests for v2.0.2 OMPL & VAMP correctness fixes."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from fetchbench_protocol import _core
from fetchbench_protocol.constants import TRACK_B_DEFAULT_PLANNER
from fetchbench_protocol.planners.ompl_rrtconnect import (
    _CARRIED_SELF_COLLISION_LINKS,
    _SELF_COLLISION_PAIRS,
)
from fetchbench_protocol.types import (
    CuboidAsset,
    GraspContext,
    MeshAsset,
    Observation,
    ObservationKind,
    RetrievalRequest,
    Track,
)


def test_ompl_self_and_carried_collision_pairs_match_auditor() -> None:
    # link0 vs link1/link2 are exempt, link0 vs link3..10 are checked
    assert (0, 1) not in _SELF_COLLISION_PAIRS
    assert (0, 2) not in _SELF_COLLISION_PAIRS
    assert (0, 3) in _SELF_COLLISION_PAIRS
    assert (0, 8) in _SELF_COLLISION_PAIRS
    # carried_object is checked against link0..link5, exempt against link6/7/hand/fingers
    assert _CARRIED_SELF_COLLISION_LINKS == (0, 1, 2, 3, 4, 5)
    assert float(TRACK_B_DEFAULT_PLANNER["check_step_rad"]) == 0.015


def test_retrieval_z_lift_unbaking_matches_exact_auditor_pose() -> None:
    z_lift = 0.0025
    q_post = np.array([0.2, -0.3, 0.1, -1.9, 0.4, 1.7, 0.5], dtype=np.float64)
    q_rot = np.array([-0.6, -0.5, 0.7, -2.1, -0.8, 2.2, -0.9], dtype=np.float64)
    f_arr = np.array([[0.02, 0.02]], dtype=np.float64)

    T_hand_post = _core.fk_batch(q_post.reshape(1, 7), f_arr)[0][8]
    T_hand_rot = _core.fk_batch(q_rot.reshape(1, 7), f_arr)[0][8]

    hfo_true = np.eye(4, dtype=np.float64)
    hfo_true[:3, 3] = np.array([0.01, -0.02, 0.11], dtype=np.float64)

    # Backend bakes +z_lift into q_post hand frame
    T_shifted = hfo_true.copy()
    T_shifted[:3, 3] += T_hand_post[:3, :3].T @ np.array([0.0, 0.0, z_lift], dtype=np.float64)

    # OMPL unbakes q_post hand-frame shift and applies +z_lift once in world Z
    baked_shift = T_hand_post[:3, :3].T @ np.array([0.0, 0.0, z_lift], dtype=np.float64)
    goal_tf_ee = T_shifted.copy()
    goal_tf_ee[:3, 3] -= baked_shift

    for q_eval, T_hand_eval in [(q_post, T_hand_post), (q_rot, T_hand_rot)]:
        T_ompl = (T_hand_eval @ goal_tf_ee).copy()
        T_ompl[2, 3] += z_lift
        T_auditor = _core.fk_batch(
            q_eval.reshape(1, 7),
            f_arr,
            attachment=hfo_true,
            carried_z_lift_m=z_lift,
        )[0][11]
        assert np.allclose(T_ompl, T_auditor, atol=1e-12)


def test_vamp_adapter_mesh_sampling_and_multiseed_ik() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import trimesh
    from examples.vamp_adapter import PANDA_HI, PANDA_LO, VAMPPlannerAdapter

    adapter = VAMPPlannerAdapter(use_curobo_ik=False)
    box = trimesh.creation.box(extents=[0.12, 0.12, 0.12])
    mesh_asset = MeshAsset(
        name="box_obs",
        vertices=np.asarray(box.vertices, dtype=np.float32),
        faces=np.asarray(box.faces, dtype=np.int32),
        world_from_mesh=np.eye(4, dtype=np.float64),
    )
    cuboid_asset = CuboidAsset(
        name="table",
        extents=(1.0, 1.0, 0.05),
        world_from_cuboid=np.eye(4, dtype=np.float64),
    )
    obs = Observation(
        kind=ObservationKind.MESH,
        scene_xyz=np.zeros((10, 3), dtype=np.float32),  # tiny placeholder -> must sample meshes instead!
        goal_xyz=np.zeros((5, 3), dtype=np.float32),
        finger_m=0.04,
        pre_offset_m=0.04,
        scene_meshes=[mesh_asset],
        goal_mesh=mesh_asset,
        cuboids=[cuboid_asset],
    )
    pts = adapter._obs_to_vamp_pts(obs, include_goal=True)
    assert pts.shape[0] >= 5000

    # Attached spheres must sample faces (not just 8 corners of box)
    req = RetrievalRequest(
        query_id="test_ret_0",
        track=Track.MOTION_PLANNING,
        q_start=np.zeros(7, dtype=np.float64),
        goal_poses_pq7=np.zeros((1, 7), dtype=np.float64),
        observation=obs,
        grasp_context=GraspContext(
            finger_m=0.02,
            hand_pose_4x4=np.eye(4, dtype=np.float64),
            attach_z_offset_m=0.0025,
            observed_goal_in_hand_xyz=np.zeros((0, 3), dtype=np.float32),
            goal_mesh_in_hand=mesh_asset,
        ),
        deadline_ms=1000,
    )
    spheres = adapter._fit_attached_spheres(req)
    assert spheres is not None and spheres.shape[0] >= 32

    # Multi-seed IK finds valid Panda-limit solutions even from a distant q_start
    q_target = np.array([0.4, -0.4, -0.2, -2.0, 0.1, 1.6, 0.7], dtype=np.float64)
    T_tgt = _core.hand_pose(q_target)
    from scipy.spatial.transform import Rotation

    quat_xyzw = Rotation.from_matrix(T_tgt[:3, :3]).as_quat()
    pq7 = np.array(
        [[T_tgt[0, 3], T_tgt[1, 3], T_tgt[2, 3], quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]],
        dtype=np.float64,
    )
    q_far = np.array([-2.2, -0.4, 0.0, -1.9, 0.0, 1.6, 0.785], dtype=np.float64)
    cands = adapter._solve_ik_candidates(
        q_start=q_far,
        target_poses_pq7=pq7,
        obs=obs,
        include_goal=True,
        finger_m=0.04,
        Q_goals=None,
        deadline_t=time.perf_counter() + 3.0,
    )
    assert len(cands) >= 1
    assert np.all(cands[0] >= PANDA_LO) and np.all(cands[0] <= PANDA_HI)


def test_ompl_multipart_coacd_piece_loader_preserves_concavity() -> None:
    import trimesh

    from fetchbench_protocol.constants import COLLISION_COACD_DIR
    from fetchbench_protocol.planners.ompl_rrtconnect import _load_obj_convex_pieces

    c_loc, r_loc, pieces = _load_obj_convex_pieces(trimesh, COLLISION_COACD_DIR / "link5.obj")
    assert c_loc.shape == (3,) and r_loc > 0.1
    assert len(pieces) == 24
    # Each convex piece must have a much smaller radius than the full link bounding sphere
    assert max(p[1] for p in pieces) < r_loc

