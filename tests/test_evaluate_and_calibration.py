"""End-to-end tests for fb.evaluate across Tracks A/B/C, observation modes, receipts & calibration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol.runtime.backend import DryRunSimBackend
from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner, _solve_fr3_dls_ik

_ENV_FR3_DIR = os.environ.get("FETCHBENCH_ROBOT_DESC_DIR", "").strip()
_CANDIDATE_FR3_DIR = Path(_ENV_FR3_DIR) if _ENV_FR3_DIR else None
REAL_FR3_OPT = (
    _CANDIDATE_FR3_DIR
    if (_CANDIDATE_FR3_DIR is not None and (_CANDIDATE_FR3_DIR / "collision_cvx" / "link0.obj").is_file())
    else None
)


@pytest.mark.parametrize("observation", ["mesh", "full_pc", "partial_pc"])
@pytest.mark.parametrize("isolation", ["in_process", "subprocess"])
def test_track_a_end_to_end_and_signed_receipt(tmp_path: Path, observation: str, isolation: str) -> None:
    priv_pem, pub_pem = fb.generate_ed25519_keypair()
    out_dir = tmp_path / f"sub_{observation}_{isolation}"

    report = fb.evaluate(
        _ReferenceCalibrationPlanner(),
        track="motion_planning",
        observation=observation,
        scenes="smoke1",
        backend="dryrun",
        isolation=isolation,
        robot_description_dir=REAL_FR3_OPT,
        output_dir=out_dir,
        sign_key=("test-key-v2", priv_pem),
        method_name="ref_track_a",
    )

    assert report.summary["metrics"]["strict_cf"]["count"] == 1
    assert report.summary["failure_buckets"]["success"] == 1
    assert "StrictCF" in report.table()
    if observation == "partial_pc":
        assert (out_dir / "partial_egress.json").is_file()
        assert report.partial_egress_log is not None

    # Cryptographic & C++ trajectory validation MUST pass
    verdict = fb.validate_submission(out_dir, evaluator_public_keys={"test-key-v2": pub_pem})
    assert verdict["valid"] is True
    assert verdict["receipt_verified"] is True

    # Unregistered key MUST fail
    with pytest.raises(ValueError, match="unregistered"):
        fb.validate_submission(out_dir, evaluator_public_keys={"other-key": pub_pem})

    # Tampering per_task.json MUST fail Ed25519 verification
    tasks_path = out_dir / "per_task.json"
    orig_tasks = tasks_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_tasks)
    tampered[0]["approach_reason"] = "tampered_by_attacker"
    tasks_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ed25519"):
        fb.validate_submission(out_dir, evaluator_public_keys={"test-key-v2": pub_pem})
    tasks_path.write_text(orig_tasks, encoding="utf-8")

    # Tampering trajectories.npz MUST fail command_sha256 check against signed receipt
    npz_path = out_dir / "trajectories.npz"
    with np.load(npz_path, allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in d.files}
    first_key = sorted(arrays)[0]
    arrays[first_key][len(arrays[first_key]) // 2, 0] += 1e-3
    np.savez_compressed(npz_path, **arrays)
    with pytest.raises(ValueError, match="SHA-256"):
        fb.validate_submission(out_dir, evaluator_public_keys={"test-key-v2": pub_pem})


def test_track_b_grasp_planning_with_so3_filtering() -> None:
    """Track B: grasp proposer emits one invalid reflection + one valid grasp; protocol keeps only valid SO(3)."""

    class DemoGraspProposer(fb.Planner):
        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            # Propose grasp targeting DryRunSimBackend's target centroid from DEFAULT_APPROACH_Q orientation
            T_pre = np.asarray(fb._core.hand_pose(DryRunSimBackend.DEFAULT_APPROACH_Q), dtype=np.float64)
            target_ctr = req.observation.goal_xyz.mean(axis=0).astype(np.float64)
            p_grasp = target_ctr - 0.103 * T_pre[:3, 2]
            bad_grasp = fb.GraspPose(translation_m=p_grasp, rotation=np.diag([1.0, 1.0, -1.0]))  # det = -1!
            good_grasp = fb.GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
            return fb.ProposeGraspsResult(candidates=[bad_grasp, good_grasp], scores=[0.99, 0.90], build_ms=0.5)

    report = fb.evaluate(
        DemoGraspProposer(),
        track="grasp_planning",
        motion_planner=_ReferenceCalibrationPlanner(),
        observation="partial_pc",
        scenes={"RigidObjBasket_0": [0]},
        backend="dryrun",
        isolation="subprocess",
        robot_description_dir=REAL_FR3_OPT,
        method_name="demo_track_b",
    )
    assert report.summary["metrics"]["strict_cf"]["count"] == 1
    assert report.summary["failure_buckets"]["success"] == 1


def test_track_c_joint_grasp_motion_and_fair_masking() -> None:
    """Track C: receives zero permitted_goals, chooses grasp+path jointly, and is not penalized by Track-A GA masks."""

    class DemoJointPlanner(_ReferenceCalibrationPlanner):
        def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
            assert req.permitted_goals.shape == (0, 7)  # Track C receives zero GT GA grasps
            T_pre = np.asarray(fb._core.hand_pose(DryRunSimBackend.DEFAULT_APPROACH_Q), dtype=np.float64)
            target_ctr = req.observation.goal_xyz.mean(axis=0).astype(np.float64)
            p_grasp = target_ctr - 0.103 * T_pre[:3, 2]
            grasp = fb.GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
            T_goal = np.eye(4, dtype=np.float64)
            T_goal[:3, :3] = grasp.rotation
            T_goal[:3, 3] = grasp.translation_m - req.observation.pre_offset_m * grasp.rotation[:, 2]
            q_sol = _solve_fr3_dls_ik(T_goal, DryRunSimBackend.DEFAULT_APPROACH_Q)
            assert q_sol is not None
            return fb.ApproachResult(found=True, path=np.linspace(req.q_start, q_sol, 8), grasp=grasp, reason="ok")

    # Test on RigidObjLargeShelf_0 task 3 (excluded only from legacy Track-A GA IK mask, solvable in Track C)
    report = fb.evaluate(
        DemoJointPlanner(),
        track="joint_grasp_motion",
        observation="partial_pc",
        scenes={"RigidObjLargeShelf_0": [3]},
        backend="dryrun",
        isolation="subprocess",
        robot_description_dir=REAL_FR3_OPT,
        method_name="demo_track_c",
    )
    assert report.summary["metrics"]["strict_cf"]["count"] == 1
    # Track C adjusted denominator MUST include RigidObjLargeShelf_0 t3 (not excluded as Track-A GA infeasible!)
    assert report.summary["adjusted"]["strict_cf"]["denominator"] == 1
    assert report.summary["adjusted"]["strict_cf"]["count"] == 1


def test_calibrate_backend_all_11_scenarios() -> None:
    res = fb.calibrate_backend(robot_description_dir=REAL_FR3_OPT)
    assert res["passed"] is True
    assert res["n_passed"] == res["n_total"] == 11
    if REAL_FR3_OPT is not None:
        assert res["audit_robot_meshes_verified"] is True


def test_classify_failure_bucket_strict_cf_invariant() -> None:
    from fetchbench_protocol.audit import classify_failure_bucket

    # Even if an intermediate finger-contact snapshot flickered, a verified StrictCF delivery is always "success".
    assert (
        classify_failure_bucket(
            evaluator_start_valid=True,
            approach_found=True,
            approach_collision=False,
            approach_e_ok=True,
            grasp_contact_ok=False,
            retract_contact_ok=True,
            retrieval_found=True,
            retrieval_collision=False,
            final_e_ok=True,
            strict_cf_success=True,
        )
        == "success"
    )
    assert (
        classify_failure_bucket(
            evaluator_start_valid=True,
            approach_found=True,
            approach_collision=False,
            approach_e_ok=True,
            grasp_contact_ok=True,
            retract_contact_ok=False,
            retrieval_found=True,
            retrieval_collision=False,
            final_e_ok=True,
            strict_cf_success=True,
        )
        == "success"
    )
