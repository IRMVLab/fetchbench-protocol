"""FetchBench++ v2.0 wire protocol: zero-copy binary FBV2 + strict JSON-RPC 2.0 + Partial-PC egress gate."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from typing import Any, BinaryIO, Optional

import numpy as np

from fetchbench_protocol.constants import PROTOCOL_VERSION, _core
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    CuboidAsset,
    GraspContext,
    GraspPose,
    MeshAsset,
    Observation,
    ObservationKind,
    ProposeGraspsRequest,
    ProposeGraspsResult,
    RetrievalRequest,
    RetrievalResult,
    Track,
)

BINARY_MAGIC = b"FBV2"
MAX_JSON_LINE_BYTES = 32 * 1024 * 1024
MAX_BINARY_PAYLOAD_BYTES = 128 * 1024 * 1024
PARTIAL_EGRESS_POLICY = "partial-camera-fk-v2"


# ---------------------------------------------------------------------------
# Strict Partial-PC Zero-Leakage Egress Gate (works across ALL 3 tracks & phases)
# ---------------------------------------------------------------------------

def _sha256_bytes_hex(data: bytes) -> str:
    return _core.sha256_bytes(data) if _core is not None else hashlib.sha256(data).hexdigest()


def _check_so3_ok(mats: np.ndarray, tol: float = 1e-3) -> bool:
    if _core is not None:
        return bool(_core.check_so3_batch(mats, tol=tol)["ok"])
    arr = np.asarray(mats, dtype=np.float64).reshape(-1, 3, 3)
    for R in arr:
        if np.max(np.abs(R.T @ R - np.eye(3))) > tol or abs(float(np.linalg.det(R)) - 1.0) > tol:
            return False
    return True


def _check_packed_xyz(val: Any) -> int:
    if not isinstance(val, dict) or set(val) != {"count", "f32le"}:
        raise ValueError("Partial-PC point cloud must contain only {count, f32le}")
    n = val["count"]
    if type(n) is not int or not (0 <= n <= 1_000_000):
        raise ValueError("invalid Partial-PC point count")
    b64 = val["f32le"]
    if not isinstance(b64, str) or len(b64) != n * 16:
        raise ValueError("invalid Partial-PC base64 length")
    raw = base64.b64decode(b64, validate=True)
    if len(raw) != n * 12:
        raise ValueError("invalid Partial-PC raw byte length")
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("non-finite coordinate in Partial-PC cloud")
    return n


def validate_partial_egress(phase: str, params: dict[str, Any]) -> dict[str, Any]:
    """Validate an outbound Partial-PC request against the strict zero-leakage allowlist.

    Supports all 3 tracks (motion_planning, grasp_planning, joint_grasp_motion) and
    all 3 phases (propose_grasps, approach, retrieval). Never permits CAD meshes,
    scene_name, task_id, T_ee_obj, or undeclared keys.
    """
    allowed_by_phase = {
        "propose_grasps": {"query_id", "track", "observation", "q_start", "deadline_ms", "candidate_limit"},
        "approach": {"query_id", "track", "observation", "q_start", "permitted_goals", "deadline_ms"},
        "retrieval": {"query_id", "track", "observation", "q_start", "goal_poses_pq7", "grasp_context", "deadline_ms"},
    }
    if phase not in allowed_by_phase:
        raise ValueError(f"invalid Partial-PC phase: {phase!r}")

    required_keys = allowed_by_phase[phase]
    optional_by_phase = {
        "propose_grasps": set(),
        "approach": {"permitted_goal_scores"},
        "retrieval": {"permitted_joint_goals"},
    }
    extra = set(params) - required_keys - optional_by_phase[phase]
    missing = required_keys - set(params)
    if extra or missing:
        raise ValueError(f"Partial-PC {phase} allowlist mismatch: extra={sorted(extra)}, missing={sorted(missing)}")

    if not isinstance(params["query_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", params["query_id"]):
        raise ValueError("invalid opaque query_id nonce")
    if params["track"] not in {t.value for t in Track}:
        raise ValueError(f"invalid track: {params['track']!r}")

    obs = params["observation"]
    obs_req = {"kind", "scene", "goal", "finger_m", "pre_offset_m"}
    obs_opt = {"camera_extrinsics"}
    if not isinstance(obs, dict) or (set(obs) - obs_req - obs_opt) or (obs_req - set(obs)):
        raise ValueError("Partial-PC observation contains unapproved or missing keys (no meshes/cuboids allowed)")
    if obs["kind"] != ObservationKind.PARTIAL_PC.value:
        raise ValueError("Partial-PC observation kind must be 'partial_pc'")
    if "camera_extrinsics" in obs and obs["camera_extrinsics"] is not None:
        ext = np.asarray(obs["camera_extrinsics"], dtype=np.float64)
        if ext.ndim != 3 or ext.shape[1:] != (4, 4) or not (1 <= ext.shape[0] <= 8) or not np.isfinite(ext).all():
            raise ValueError("invalid Partial-PC camera_extrinsics shape or values")
        if not _check_so3_ok(ext[:, :3, :3], tol=1e-3):
            raise ValueError("Partial-PC camera_extrinsics rotation not in SO(3)")

    for scalar in (params["deadline_ms"], obs["finger_m"], obs["pre_offset_m"]):
        if type(scalar) not in (int, float) or not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError("invalid non-finite or negative Partial-PC scalar")

    q = np.asarray(params["q_start"], dtype=np.float64)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("invalid Partial-PC q_start")

    if phase == "approach":
        goals = np.asarray(params["permitted_goals"], dtype=np.float64)
        if goals.size and (goals.ndim != 2 or goals.shape[1] != 7 or not np.isfinite(goals).all()):
            raise ValueError("invalid Partial-PC permitted_goals")
        if params["track"] == Track.JOINT_GRASP_MOTION.value and goals.size != 0:
            raise ValueError("Track C approach must not leak permitted_goals")
        if "permitted_goal_scores" in params and params["permitted_goal_scores"] is not None:
            sc = np.asarray(params["permitted_goal_scores"], dtype=np.float64)
            if sc.ndim != 1 or len(sc) != (len(goals) if goals.size else 0) or not np.isfinite(sc).all():
                raise ValueError("invalid Partial-PC permitted_goal_scores")
    elif phase == "retrieval":
        gp = np.asarray(params["goal_poses_pq7"], dtype=np.float64)
        if gp.ndim != 2 or gp.shape[1] != 7 or gp.shape[0] == 0 or not np.isfinite(gp).all():
            raise ValueError("invalid Partial-PC goal_poses_pq7")
        gc = params["grasp_context"]
        if not isinstance(gc, dict) or set(gc) != {
            "finger_m", "hand_pose_4x4", "attach_z_offset_m", "observed_goal_in_hand"
        }:
            raise ValueError("Partial-PC grasp_context contains unapproved keys (no CAD or true T_ee_obj allowed)")
        _check_packed_xyz(gc["observed_goal_in_hand"])
        hp = np.asarray(gc["hand_pose_4x4"], dtype=np.float64)
        if hp.shape != (4, 4) or not np.isfinite(hp).all():
            raise ValueError("invalid Partial-PC hand_pose_4x4")

    n_scene = _check_packed_xyz(obs["scene"])
    n_goal = _check_packed_xyz(obs["goal"])
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "policy": PARTIAL_EGRESS_POLICY,
        "scene_points": n_scene,
        "target_points": n_goal,
        "sha256": _sha256_bytes_hex(canonical),
    }


# ---------------------------------------------------------------------------
# Serialization helpers (Observation, Requests, Results)
# ---------------------------------------------------------------------------

def encode_points_b64(pts: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(pts, dtype="<f4").reshape(-1, 3)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("non-finite XYZ points")
    return {"count": int(len(arr)), "f32le": base64.b64encode(arr.tobytes()).decode("ascii")}


def decode_points_b64(rec: dict[str, Any]) -> np.ndarray:
    if not isinstance(rec, dict) or set(rec) != {"count", "f32le"} or type(rec["count"]) is not int:
        raise ValueError("invalid packed XYZ record")
    raw = base64.b64decode(rec["f32le"], validate=True)
    if len(raw) != rec["count"] * 12:
        raise ValueError("XYZ byte count mismatch")
    arr = np.frombuffer(raw, dtype="<f4").reshape(-1, 3).copy()
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("non-finite XYZ sample")
    return arr


def _encode_mesh(m: MeshAsset) -> dict[str, Any]:
    v = np.ascontiguousarray(m.vertices, dtype="<f4").reshape(-1, 3)
    f = np.ascontiguousarray(m.faces, dtype="<i4").reshape(-1, 3)
    tf = np.asarray(m.world_from_mesh, dtype=np.float64).reshape(4, 4)
    return {
        "name": m.name,
        "v_count": int(len(v)),
        "v_f32le": base64.b64encode(v.tobytes()).decode("ascii"),
        "f_count": int(len(f)),
        "f_i32le": base64.b64encode(f.tobytes()).decode("ascii"),
        "world_from_mesh": tf.tolist(),
    }


def _decode_mesh(d: dict[str, Any]) -> MeshAsset:
    v_raw = base64.b64decode(d["v_f32le"], validate=True)
    f_raw = base64.b64decode(d["f_i32le"], validate=True)
    v = np.frombuffer(v_raw, dtype="<f4").reshape(int(d["v_count"]), 3).copy()
    f = np.frombuffer(f_raw, dtype="<i4").reshape(int(d["f_count"]), 3).copy()
    return MeshAsset(
        name=str(d["name"]),
        vertices=v,
        faces=f,
        world_from_mesh=np.asarray(d["world_from_mesh"], dtype=np.float64).reshape(4, 4),
    )


def encode_observation(obs: Observation) -> dict[str, Any]:
    d: dict[str, Any] = {
        "kind": obs.kind.value,
        "scene": encode_points_b64(obs.scene_xyz),
        "goal": encode_points_b64(obs.goal_xyz),
        "finger_m": float(obs.finger_m),
        "pre_offset_m": float(obs.pre_offset_m),
    }
    if obs.camera_extrinsics is not None:
        d["camera_extrinsics"] = np.asarray(obs.camera_extrinsics, dtype=np.float64).reshape(-1, 4, 4).tolist()
    if obs.kind == ObservationKind.MESH:
        if obs.scene_meshes is not None:
            d["scene_meshes"] = [_encode_mesh(m) for m in obs.scene_meshes]
        if obs.goal_mesh is not None:
            d["goal_mesh"] = _encode_mesh(obs.goal_mesh)
        if obs.cuboids is not None:
            d["cuboids"] = [
                {"name": c.name, "extents": list(c.extents), "world_from_cuboid": c.world_from_cuboid.tolist()}
                for c in obs.cuboids
            ]
    return d


def decode_observation(d: dict[str, Any]) -> Observation:
    kind = ObservationKind(d["kind"])
    cam_ext = (
        np.asarray(d["camera_extrinsics"], dtype=np.float64).reshape(-1, 4, 4)
        if d.get("camera_extrinsics") is not None
        else None
    )
    scene_meshes = [_decode_mesh(x) for x in d["scene_meshes"]] if "scene_meshes" in d and d["scene_meshes"] is not None else None
    goal_mesh = _decode_mesh(d["goal_mesh"]) if d.get("goal_mesh") is not None else None
    cuboids = (
        [
            CuboidAsset(
                name=str(c["name"]),
                extents=(float(c["extents"][0]), float(c["extents"][1]), float(c["extents"][2])),
                world_from_cuboid=np.asarray(c["world_from_cuboid"], dtype=np.float64).reshape(4, 4),
            )
            for c in d["cuboids"]
        ]
        if d.get("cuboids") is not None
        else None
    )
    return Observation(
        kind=kind,
        scene_xyz=decode_points_b64(d["scene"]),
        goal_xyz=decode_points_b64(d["goal"]),
        finger_m=float(d["finger_m"]),
        pre_offset_m=float(d["pre_offset_m"]),
        camera_extrinsics=cam_ext,
        scene_meshes=scene_meshes,
        goal_mesh=goal_mesh,
        cuboids=cuboids,
    )


def encode_grasp_context(gc: GraspContext, kind: ObservationKind) -> dict[str, Any]:
    d: dict[str, Any] = {
        "finger_m": float(gc.finger_m),
        "hand_pose_4x4": np.asarray(gc.hand_pose_4x4, dtype=np.float64).reshape(4, 4).tolist(),
        "attach_z_offset_m": float(gc.attach_z_offset_m),
        "observed_goal_in_hand": encode_points_b64(gc.observed_goal_in_hand_xyz),
    }
    if kind == ObservationKind.MESH and gc.goal_mesh_in_hand is not None:
        d["goal_mesh_in_hand"] = _encode_mesh(gc.goal_mesh_in_hand)
    return d


def decode_grasp_context(d: dict[str, Any]) -> GraspContext:
    return GraspContext(
        finger_m=float(d["finger_m"]),
        hand_pose_4x4=np.asarray(d["hand_pose_4x4"], dtype=np.float64).reshape(4, 4),
        attach_z_offset_m=float(d["attach_z_offset_m"]),
        observed_goal_in_hand_xyz=decode_points_b64(d["observed_goal_in_hand"]),
        goal_mesh_in_hand=_decode_mesh(d["goal_mesh_in_hand"]) if d.get("goal_mesh_in_hand") is not None else None,
    )


def encode_approach_request(req: ApproachRequest) -> dict[str, Any]:
    d: dict[str, Any] = {
        "query_id": req.query_id,
        "track": req.track.value,
        "observation": encode_observation(req.observation),
        "q_start": np.asarray(req.q_start, dtype=np.float64).reshape(7).tolist(),
        "permitted_goals": np.asarray(req.permitted_goals, dtype=np.float64).reshape(-1, 7).tolist()
        if req.permitted_goals.size
        else [],
        "deadline_ms": float(req.deadline_ms),
    }
    if req.permitted_goal_scores is not None:
        d["permitted_goal_scores"] = np.asarray(req.permitted_goal_scores, dtype=np.float64).reshape(-1).tolist()
    return d


def decode_approach_request(params: dict[str, Any]) -> ApproachRequest:
    raw_goals = params.get("permitted_goals", [])
    goals = np.asarray(raw_goals, dtype=np.float64).reshape(-1, 7) if len(raw_goals) else np.zeros((0, 7), dtype=np.float64)
    raw_scores = params.get("permitted_goal_scores")
    scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1) if raw_scores is not None else None
    return ApproachRequest(
        query_id=str(params["query_id"]),
        track=Track(params["track"]),
        observation=decode_observation(params["observation"]),
        q_start=np.asarray(params["q_start"], dtype=np.float64).reshape(7),
        permitted_goals=goals,
        deadline_ms=float(params["deadline_ms"]),
        permitted_goal_scores=scores,
    )


def encode_retrieval_request(req: RetrievalRequest) -> dict[str, Any]:
    d: dict[str, Any] = {
        "query_id": req.query_id,
        "track": req.track.value,
        "observation": encode_observation(req.observation),
        "q_start": np.asarray(req.q_start, dtype=np.float64).reshape(7).tolist(),
        "goal_poses_pq7": np.asarray(req.goal_poses_pq7, dtype=np.float64).reshape(-1, 7).tolist(),
        "grasp_context": encode_grasp_context(req.grasp_context, req.observation.kind),
        "deadline_ms": float(req.deadline_ms),
    }
    if req.permitted_joint_goals is not None:
        d["permitted_joint_goals"] = np.asarray(req.permitted_joint_goals, dtype=np.float64).reshape(-1, 7).tolist()
    return d


def decode_retrieval_request(params: dict[str, Any]) -> RetrievalRequest:
    pjg = params.get("permitted_joint_goals")
    return RetrievalRequest(
        query_id=str(params["query_id"]),
        track=Track(params["track"]),
        observation=decode_observation(params["observation"]),
        q_start=np.asarray(params["q_start"], dtype=np.float64).reshape(7),
        goal_poses_pq7=np.asarray(params["goal_poses_pq7"], dtype=np.float64).reshape(-1, 7),
        grasp_context=decode_grasp_context(params["grasp_context"]),
        deadline_ms=float(params["deadline_ms"]),
        permitted_joint_goals=np.asarray(pjg, dtype=np.float64).reshape(-1, 7) if pjg is not None else None,
    )


def encode_propose_request(req: ProposeGraspsRequest) -> dict[str, Any]:
    return {
        "query_id": req.query_id,
        "track": Track.GRASP_PLANNING.value,
        "observation": encode_observation(req.observation),
        "q_start": np.asarray(req.q_start, dtype=np.float64).reshape(7).tolist(),
        "deadline_ms": float(req.deadline_ms),
        "candidate_limit": int(req.candidate_limit),
    }


def decode_propose_request(params: dict[str, Any]) -> ProposeGraspsRequest:
    return ProposeGraspsRequest(
        query_id=str(params["query_id"]),
        observation=decode_observation(params["observation"]),
        q_start=np.asarray(params["q_start"], dtype=np.float64).reshape(7),
        deadline_ms=float(params["deadline_ms"]),
        candidate_limit=int(params.get("candidate_limit", 200)),
    )


def encode_approach_result(res: ApproachResult) -> dict[str, Any]:
    return {
        "found": bool(res.found),
        "path": np.asarray(res.path, dtype=np.float64).reshape(-1, 7).tolist() if res.path is not None else None,
        "candidate_index": res.candidate_index,
        "grasp": res.grasp.to_dict() if res.grasp is not None else None,
        "reason": str(res.reason),
        "build_ms": float(res.build_ms),
        "ik_ms": float(res.ik_ms),
    }


def decode_approach_result(d: dict[str, Any]) -> ApproachResult:
    raw_path = d.get("path")
    return ApproachResult(
        found=bool(d["found"]),
        path=np.asarray(raw_path, dtype=np.float64).reshape(-1, 7) if raw_path is not None else None,
        candidate_index=d.get("candidate_index"),
        grasp=GraspPose.from_dict(d["grasp"]) if d.get("grasp") is not None else None,
        reason=str(d.get("reason", "")),
        build_ms=float(d.get("build_ms", 0.0)),
        ik_ms=float(d.get("ik_ms", 0.0)),
    )


def encode_retrieval_result(res: RetrievalResult) -> dict[str, Any]:
    return {
        "found": bool(res.found),
        "path": np.asarray(res.path, dtype=np.float64).reshape(-1, 7).tolist() if res.path is not None else None,
        "goal_index": res.goal_index,
        "reason": str(res.reason),
        "build_ms": float(res.build_ms),
        "ik_ms": float(res.ik_ms),
    }


def decode_retrieval_result(d: dict[str, Any]) -> RetrievalResult:
    raw_path = d.get("path")
    idx = d.get("goal_index")
    if idx is None and "candidate_index" in d:
        idx = d["candidate_index"]
    return RetrievalResult(
        found=bool(d["found"]),
        path=np.asarray(raw_path, dtype=np.float64).reshape(-1, 7) if raw_path is not None else None,
        goal_index=idx,
        reason=str(d.get("reason", "")),
        build_ms=float(d.get("build_ms", 0.0)),
        ik_ms=float(d.get("ik_ms", 0.0)),
    )


def encode_propose_result(res: ProposeGraspsResult) -> dict[str, Any]:
    return {
        "candidates": [g.to_dict() for g in res.candidates],
        "scores": list(res.scores) if res.scores is not None else None,
        "build_ms": float(res.build_ms),
        "reason": str(res.reason),
    }


def decode_propose_result(d: dict[str, Any]) -> ProposeGraspsResult:
    return ProposeGraspsResult(
        candidates=[GraspPose.from_dict(c) for c in d.get("candidates", [])],
        scores=list(d["scores"]) if d.get("scores") is not None else None,
        build_ms=float(d.get("build_ms", 0.0)),
        reason=str(d.get("reason", "ok")),
    )


# ---------------------------------------------------------------------------
# Dual-Mode Framing: Auto-detects FBV2 Binary Frame vs JSON-RPC 2.0 Line
# ---------------------------------------------------------------------------

def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("unexpected EOF while reading framed RPC payload")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_frame(stream: BinaryIO, payload: dict[str, Any], *, binary: bool = True) -> None:
    """Write either an FBV2 length-prefixed frame (fast) or newline JSON-RPC 2.0 frame."""
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if binary:
        if len(body) > MAX_BINARY_PAYLOAD_BYTES:
            raise ValueError(f"FBV2 frame exceeds limit ({len(body)} bytes)")
        stream.write(BINARY_MAGIC + struct.pack("<I", len(body)) + body)
    else:
        if len(body) + 1 > MAX_JSON_LINE_BYTES:
            raise ValueError(f"JSON-RPC line exceeds limit ({len(body)} bytes)")
        stream.write(body + b"\n")
    stream.flush()


def read_frame(stream: BinaryIO) -> tuple[dict[str, Any], bool]:
    """Read one RPC frame, auto-detecting FBV2 binary vs JSON-RPC 2.0 line.

    Returns (decoded_dict, is_binary).
    """
    prefix = stream.read(4)
    if not prefix:
        raise EOFError("peer closed connection")
    if prefix == BINARY_MAGIC:
        (length,) = struct.unpack("<I", _read_exact(stream, 4))
        if length > MAX_BINARY_PAYLOAD_BYTES:
            raise ValueError(f"FBV2 frame too large: {length}")
        raw = _read_exact(stream, length)
        return json.loads(raw.decode("utf-8")), True

    # JSON-RPC 2.0 newline-delimited fallback
    rest = stream.readline(MAX_JSON_LINE_BYTES - len(prefix) + 1)
    line = prefix + rest
    if len(line) > MAX_JSON_LINE_BYTES or not line.endswith(b"\n"):
        raise ValueError("invalid or oversized JSON-RPC 2.0 frame")
    return json.loads(line.decode("utf-8")), False


def protocol_handshake_payload(source: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "readiness": True,
        "supports_binary": True,
        "source": source or {},
    }
