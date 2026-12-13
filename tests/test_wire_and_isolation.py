"""Tests for dual-mode wire protocol (FBV2 binary & JSON-RPC 2.0), Partial-PC egress gate & P0 contact fix."""
from __future__ import annotations

from pathlib import Path
import uuid

import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol.constants import FREE_SPACE_GOAL_POSES
from fetchbench_protocol.runtime.backend import DryRunSimBackend
from fetchbench_protocol.runtime.ig_worker import _parse_finger_contact
from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner
from fetchbench_protocol.wire import (
    encode_approach_request,
    encode_propose_request,
    encode_retrieval_request,
    validate_partial_egress,
)


def test_p0_finger_contact_dict_parsing_regression() -> None:
    """Guard against Work 2 / Work 6 P0 bug: bool(np.asarray(dict).reshape(-1)[0]) == True always."""
    assert _parse_finger_contact({"left": np.array([False]), "right": np.array([False])}) == (False, False)
    assert _parse_finger_contact({"left": np.array([True]), "right": np.array([False])}) == (True, False)
    assert _parse_finger_contact({"left": np.array([False]), "right": np.array([True])}) == (False, True)
    assert _parse_finger_contact({"left": np.array([True]), "right": np.array([True])}) == (True, True)


@pytest.mark.parametrize("transport", ["tcp", "unix"])
@pytest.mark.parametrize("use_binary", [True, False])
def test_rpc_server_and_client_all_transports_and_framings(
    tmp_path: Path, transport: str, use_binary: bool
) -> None:
    sim = DryRunSimBackend()
    sim.load_scene("RigidObjBasket_0", 4, fb.ObservationKind.MESH)
    init = sim.reset_task(0)
    obs_mesh = sim.observe_approach(fb.ObservationKind.MESH)

    received_mesh_names: list[str] = []

    class InspectingPlanner(_ReferenceCalibrationPlanner):
        def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
            if req.observation.goal_mesh is not None:
                received_mesh_names.append(req.observation.goal_mesh.name)
            return super().plan_approach(req)

    if transport == "unix":
        sock_path = tmp_path / "planner.sock"
        srv = fb.RpcServer(InspectingPlanner(), unix_socket=sock_path)
        srv.start(background=True)
        client = fb.RpcPlannerClient(unix_socket=sock_path, use_binary=use_binary)
    else:
        srv = fb.RpcServer(InspectingPlanner(), bind="127.0.0.1", port=0)
        host, port = srv.start(background=True)
        client = fb.RpcPlannerClient(host=host, port=port, use_binary=use_binary)

    try:
        hs = client.ping()
        assert hs["readiness"] is True
        assert hs["protocol_version"] == fb.constants.PROTOCOL_VERSION

        req = fb.ApproachRequest(
            query_id=uuid.uuid4().hex,
            track=fb.Track.MOTION_PLANNING,
            observation=obs_mesh,
            q_start=init.q_init,
            permitted_goals=init.ga_grasps_pq7,
            deadline_ms=5000.0,
        )
        res, egress, elapsed_ms = client.plan_approach(req)
        assert res.found is True
        assert res.path is not None and res.path.shape[1] == 7
        assert egress is None  # Mesh mode
        assert elapsed_ms >= 0.0
        assert received_mesh_names == ["target"]
    finally:
        srv.stop()


def test_partial_egress_gate_allows_clean_and_blocks_all_leaks() -> None:
    sim = DryRunSimBackend()
    sim.load_scene("RigidObjBasket_0", 4, fb.ObservationKind.PARTIAL_PC)
    init = sim.reset_task(0)
    obs_app = sim.observe_approach(fb.ObservationKind.PARTIAL_PC)
    qid = uuid.uuid4().hex

    # 1. Track B propose_grasps clean pass
    p0 = encode_propose_request(
        fb.ProposeGraspsRequest(query_id=qid, observation=obs_app, q_start=init.q_init, deadline_ms=5000.0)
    )
    eg0 = validate_partial_egress("propose_grasps", p0)
    assert eg0["policy"] == "partial-camera-fk-v2" and len(eg0["sha256"]) == 64

    # 2. Track A approach clean pass
    p1 = encode_approach_request(
        fb.ApproachRequest(
            query_id=qid,
            track=fb.Track.MOTION_PLANNING,
            observation=obs_app,
            q_start=init.q_init,
            permitted_goals=init.ga_grasps_pq7,
            deadline_ms=5000.0,
        )
    )
    eg1 = validate_partial_egress("approach", p1)
    assert eg1["scene_points"] == len(obs_app.scene_xyz)

    # 3. Track C approach with leaked permitted_goals -> REJECTED
    p1_leak = dict(p1, track=fb.Track.JOINT_GRASP_MOTION.value)
    with pytest.raises(ValueError, match="permitted_goals"):
        validate_partial_egress("approach", p1_leak)

    # 4. Leaked scene_name / cad_path / scene_meshes -> REJECTED
    with pytest.raises(ValueError, match="allowlist"):
        validate_partial_egress("approach", {**p1, "scene_name": "RigidObjBasket_0"})
    obs_bad = dict(p1["observation"], scene_meshes=[])
    with pytest.raises(ValueError, match="unapproved"):
        validate_partial_egress("approach", {**p1, "observation": obs_bad})

    # 5. Retrieval clean pass vs leaked true T_ee_obj / goal_mesh_in_hand
    g_out = sim.execute_grasp_sequence()
    obs_ret, gctx = sim.observe_retrieval(fb.ObservationKind.PARTIAL_PC, g_out)
    p2 = encode_retrieval_request(
        fb.RetrievalRequest(
            query_id=qid,
            track=fb.Track.JOINT_GRASP_MOTION,
            observation=obs_ret,
            q_start=g_out.q_post,
            goal_poses_pq7=FREE_SPACE_GOAL_POSES,
            grasp_context=gctx,
            deadline_ms=5000.0,
        )
    )
    eg2 = validate_partial_egress("retrieval", p2)
    assert eg2["target_points"] == len(obs_ret.goal_xyz)

    bad_gc = dict(p2["grasp_context"], T_ee_obj=np.eye(4).tolist())
    with pytest.raises(ValueError, match="grasp_context"):
        validate_partial_egress("retrieval", {**p2, "grasp_context": bad_gc})
