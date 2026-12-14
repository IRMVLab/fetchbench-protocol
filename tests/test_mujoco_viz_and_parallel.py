"""Tests for MuJoCoSimBackend, CombinedPipeline, real OS subprocess isolation, parallel lock & MP4/GIF export."""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol.runtime.backend import DryRunSimBackend
from fetchbench_protocol.runtime.mujoco_backend import MuJoCoSimBackend, _quat_wxyz_to_mat
from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner

_ENV_FR3_DIR = os.environ.get("FETCHBENCH_ROBOT_DESC_DIR", "").strip()
_CANDIDATE_FR3_DIR = Path(_ENV_FR3_DIR) if _ENV_FR3_DIR else None
REAL_FR3_OPT = (
    _CANDIDATE_FR3_DIR
    if (_CANDIDATE_FR3_DIR is not None and (_CANDIDATE_FR3_DIR / "collision_cvx" / "link0.obj").is_file())
    else None
)


def test_mujoco_fr3_fk_exact_parity() -> None:
    sim = MuJoCoSimBackend(robot_description_dir=REAL_FR3_OPT)
    try:
        sim.load_scene("RigidObjBasket_0", 4, fb.ObservationKind.MESH)
        sim.reset_task(0)
        # Check exact static FK parity at 5 random legal joint configs via mj_forward
        rng = np.random.default_rng(123)
        for _ in range(5):
            q = rng.uniform(fb.constants.FR3_Q_MIN + 0.1, fb.constants.FR3_Q_MAX - 0.1)
            sim._data.qpos[:7] = q
            sim._mj.mj_forward(sim._model, sim._data)
            T_cpp = np.asarray(fb._core.hand_pose(q), dtype=np.float64)
            p_mj = sim._data.xpos[sim._hand_body_id]
            R_mj = _quat_wxyz_to_mat(sim._data.xquat[sim._hand_body_id])
            assert np.allclose(T_cpp[:3, 3], p_mj, atol=1e-6)
            assert np.allclose(T_cpp[:3, :3], R_mj, atol=1e-6)
    finally:
        sim.close()


def test_mujoco_real_physics_calibrate_all_11_scenarios() -> None:
    res = fb.calibrate_backend(MuJoCoSimBackend, robot_description_dir=REAL_FR3_OPT)
    assert res["passed"] is True, res
    assert res["n_passed"] == res["n_total"] == 11


def test_real_os_subprocess_isolation_and_combined_pipeline() -> None:
    parent_pid = os.getpid()

    class PidCheckingGraspProposer(fb.Planner):
        def identity(self):
            return {"name": "pid_grasp", "pid": os.getpid()}

        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            T_pre = np.asarray(fb._core.hand_pose(DryRunSimBackend.DEFAULT_APPROACH_Q), dtype=np.float64)
            target_ctr = req.observation.goal_xyz.mean(axis=0).astype(np.float64)
            p_grasp = target_ctr - 0.103 * T_pre[:3, 2]
            good = fb.GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
            bad = fb.GraspPose(translation_m=p_grasp, rotation=np.diag([1.0, 1.0, -1.0]))
            return fb.ProposeGraspsResult(candidates=[bad, good], scores=[0.99, 0.88], build_ms=0.2)

    combined = fb.CombinedPipeline(PidCheckingGraspProposer(), _ReferenceCalibrationPlanner(), name="demo_combined")
    report = fb.evaluate(
        combined,
        track="joint_grasp_motion",
        observation="partial_pc",
        scenes="smoke1",
        backend="dryrun",
        isolation="subprocess",
        robot_description_dir=REAL_FR3_OPT,
    )
    assert report.meta["isolation_effective"] == "fork_process"
    assert report.meta["planner_handshake"]["source"]["grasp_planner"]["pid"] != parent_pid
    assert report.summary["metrics"]["strict_cf"]["count"] == 1


def test_parallel_mujoco_serialized_planner_lock_and_video_export(tmp_path: Path) -> None:
    # Verify concurrent simulation workers NEVER overlap inside planner calls (serialized clock fairness!)
    active = 0
    max_concurrent = 0
    guard = threading.Lock()

    class ContentionDetectorPlanner(_ReferenceCalibrationPlanner):
        def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
            nonlocal active, max_concurrent
            with guard:
                active += 1
                max_concurrent = max(max_concurrent, active)
            try:
                time.sleep(0.01)
                return super().plan_approach(req)
            finally:
                with guard:
                    active -= 1

    out_dir = tmp_path / "mj_run"
    scenes = {fb.constants.PUBLIC_SCENES[0]: [0], fb.constants.PUBLIC_SCENES[1]: [0], fb.constants.PUBLIC_SCENES[2]: [0]}
    report = fb.evaluate(
        ContentionDetectorPlanner(),
        track="motion_planning",
        observation="partial_pc",
        scenes=scenes,
        backend="mujoco",
        num_workers=3,
        record_replay=True,
        robot_description_dir=REAL_FR3_OPT,
        output_dir=out_dir,
        method_name="mj_parallel_test",
    )

    assert max_concurrent == 1  # Planner calls strictly serialized!
    assert report.sim_invariants["num_workers"] == 3
    assert report.summary["metrics"]["strict_cf"]["count"] == 3
    assert (out_dir / "rollout_states.npz").is_file()
    assert (out_dir / "replay_manifest.json").is_file()

    # Verify leaderboard v1.2 export schema
    v12 = fb.export_leaderboard_v12_tasks(report.tasks)
    assert len(v12) == 3
    assert v12[0]["exact_mesh_audit"]["auditor_mesh_source"] == "fetchbench_collision_coacd"
    assert set(v12[0]["exact_mesh_audit"]["approach"]) == {"audited_pts", "col_steps", "col_step", "col_body", "max_pen_mm"}

    # Export real headless EGL MP4 & GIF with HUD overlay and verify non-blank frames!
    mp4_path = report.export_video(tmp_path / "demo.mp4", width=320, height=240, fps=20.0, robot_description_dir=REAL_FR3_OPT)
    assert mp4_path.is_file() and mp4_path.stat().st_size > 2000
    cap = cv2.VideoCapture(str(mp4_path))
    ok, frame = cap.read()
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert ok and frame.shape == (240, 320, 3) and float(frame.std()) > 10.0 and n_frames >= 20

    gif_path = fb.export_video(out_dir, output_path=tmp_path / "demo.gif", width=240, height=180, fps=15.0)
    assert gif_path.is_file() and gif_path.stat().st_size > 2000


def test_track_b_scores_and_grasp_diagnostics() -> None:
    seen_scores: list[np.ndarray] = []

    class ScoreInspectingMotionPlanner(_ReferenceCalibrationPlanner):
        def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
            if req.permitted_goal_scores is not None:
                seen_scores.append(req.permitted_goal_scores.copy())
            return super().plan_approach(req)

    class ScoredGraspProposer(fb.Planner):
        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            T_pre = np.asarray(fb._core.hand_pose(DryRunSimBackend.DEFAULT_APPROACH_Q), dtype=np.float64)
            target_ctr = req.observation.goal_xyz.mean(axis=0).astype(np.float64)
            p_grasp = target_ctr - 0.103 * T_pre[:3, 2]
            g1 = fb.GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
            g_bad = fb.GraspPose(translation_m=p_grasp, rotation=np.diag([1.0, 1.0, -1.0]))
            return fb.ProposeGraspsResult(candidates=[g_bad, g1], scores=[0.95, 0.85], build_ms=0.3)

    rep = fb.evaluate(
        ScoredGraspProposer(),
        track="grasp_planning",
        motion_planner=ScoreInspectingMotionPlanner(),
        observation="mesh",
        scenes="smoke1",
        backend="dryrun",
        robot_description_dir=REAL_FR3_OPT,
    )
    assert len(seen_scores) == 1 and np.allclose(seen_scores[0], [0.85])
    gd = rep.summary["grasp_diagnostics"]
    assert gd["mean_proposed"] == 2.0 and gd["mean_so3_valid"] == 1.0 and gd["so3_valid_pct"] == 50.0
