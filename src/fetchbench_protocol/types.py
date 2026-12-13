"""Strongly typed protocol data structures for FetchBench++ v2.0."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Optional

import numpy as np


class Track(str, Enum):
    MOTION_PLANNING = "motion_planning"
    GRASP_PLANNING = "grasp_planning"
    JOINT_GRASP_MOTION = "joint_grasp_motion"


class ObservationKind(str, Enum):
    MESH = "mesh"
    FULL_PC = "full_pc"
    PARTIAL_PC = "partial_pc"


class IsolationMode(str, Enum):
    IN_PROCESS = "in_process"
    SUBPROCESS = "subprocess"
    DOCKER = "docker"


class RetimeProfile(str, Enum):
    OFFICIAL = "official"            # Per-joint V_MAX/A_MAX * 0.1 + 10 hold steps (official FetchBench)
    COSINE_LEGACY = "cosine_legacy"  # Work 2/6 scalar min(V_MAX)*0.1 cosine ramp (historical A/B only)


def parse_track(value: str | Track) -> Track:
    if isinstance(value, Track):
        return value
    return Track(value.strip().lower())


def parse_observation_kind(value: str | ObservationKind) -> ObservationKind:
    if isinstance(value, ObservationKind):
        return value
    norm = value.strip().lower().replace("-", "_")
    aliases = {"exact_mesh": "mesh", "mesh": "mesh", "full_pc": "full_pc", "partial_pc": "partial_pc"}
    if norm not in aliases:
        raise ValueError(f"Unsupported observation kind: {value!r} (expected mesh, full_pc, partial_pc)")
    return ObservationKind(aliases[norm])


@dataclass(frozen=True)
class MeshAsset:
    """Explicit triangle mesh delivered by value in Mesh mode (zero filesystem dependency)."""
    name: str
    vertices: np.ndarray          # (V, 3) float32 in local mesh frame
    faces: np.ndarray             # (F, 3) int32
    world_from_mesh: np.ndarray   # (4, 4) float64 rigid transform in robot base frame


@dataclass(frozen=True)
class CuboidAsset:
    """Axis-aligned cuboid primitive in robot base frame (e.g., mounting table)."""
    name: str
    extents: tuple[float, float, float]
    world_from_cuboid: np.ndarray  # (4, 4) float64


@dataclass(frozen=True)
class GraspPose:
    """6-DoF grasp pose in robot base frame (panda_hand frame at grasp contact)."""
    translation_m: np.ndarray  # (3,) float64
    rotation: np.ndarray       # (3, 3) float64 in SO(3)

    def to_pq7_wxyz(self) -> np.ndarray:
        R = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        t = np.asarray(self.translation_m, dtype=np.float64).reshape(3)
        tr = float(np.trace(R))
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        return np.array([t[0], t[1], t[2], q[0], q[1], q[2], q[3]], dtype=np.float64)

    @staticmethod
    def from_pq7_wxyz(pq7: np.ndarray) -> "GraspPose":
        arr = np.asarray(pq7, dtype=np.float64).reshape(7)
        w, x, y, z = arr[3:7]
        n = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / n, x / n, y / n, z / n
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        return GraspPose(translation_m=arr[:3].copy(), rotation=R)

    def to_dict(self) -> dict[str, Any]:
        return {
            "translation_m": np.asarray(self.translation_m, dtype=np.float64).reshape(3).tolist(),
            "rotation": np.asarray(self.rotation, dtype=np.float64).reshape(3, 3).tolist(),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "GraspPose":
        return GraspPose(
            translation_m=np.asarray(d["translation_m"], dtype=np.float64).reshape(3),
            rotation=np.asarray(d["rotation"], dtype=np.float64).reshape(3, 3),
        )


@dataclass(frozen=True)
class Observation:
    """Strictly boundary-enforced observation delivered by value for one phase."""
    kind: ObservationKind
    scene_xyz: np.ndarray                         # (N, 3) float32 in robot base frame
    goal_xyz: np.ndarray                          # (M, 3) float32 (robot base on approach, panda_hand on retrieval)
    finger_m: float = 0.04
    pre_offset_m: float = 0.04
    # Calibrated camera extrinsics (C, 4, 4) float64 robot_base_from_cam (legal sensor calibration in all modes)
    camera_extrinsics: Optional[np.ndarray] = None
    # Populated ONLY when kind == ObservationKind.MESH (never in FULL_PC / PARTIAL_PC!)
    scene_meshes: Optional[list[MeshAsset]] = None
    goal_mesh: Optional[MeshAsset] = None
    cuboids: Optional[list[CuboidAsset]] = None


@dataclass(frozen=True)
class GraspContext:
    """Explicit post-grasp context standardized across all tracks during retrieval."""
    finger_m: float
    hand_pose_4x4: np.ndarray                     # (4, 4) float64 panda_hand in robot base (from robot FK)
    attach_z_offset_m: float                      # Official 0.0025 m world-Z lift
    observed_goal_in_hand_xyz: np.ndarray         # (M, 3) float32 target points in panda_hand frame
    goal_mesh_in_hand: Optional[MeshAsset] = None # Populated ONLY in MESH mode (None in FULL_PC / PARTIAL_PC)


@dataclass(frozen=True)
class ProposeGraspsRequest:
    query_id: str
    observation: Observation
    q_start: np.ndarray
    deadline_ms: float
    candidate_limit: int = 200


@dataclass
class ProposeGraspsResult:
    candidates: list[GraspPose] = field(default_factory=list)
    scores: Optional[list[float]] = None
    build_ms: float = 0.0
    reason: str = "ok"


@dataclass(frozen=True)
class ApproachRequest:
    query_id: str
    track: Track
    observation: Observation
    q_start: np.ndarray                     # (7,) float64
    permitted_goals: np.ndarray             # (K, 7) pq7_wxyz in Track A/B; (0, 7) in Track C
    deadline_ms: float
    permitted_goal_scores: Optional[np.ndarray] = None  # (K,) float64 optional Track B ranking scores


@dataclass
class ApproachResult:
    found: bool
    path: Optional[np.ndarray] = None       # (M, 7) float64 waypoints
    candidate_index: Optional[int] = None   # Required for Track A/B; None for Track C
    grasp: Optional[GraspPose] = None       # Required for Track C when found=True
    reason: str = ""
    build_ms: float = 0.0
    ik_ms: float = 0.0


@dataclass(frozen=True)
class RetrievalRequest:
    query_id: str
    track: Track
    observation: Observation
    q_start: np.ndarray                     # (7,) float64 post-grasp configuration
    goal_poses_pq7: np.ndarray              # Official 2 SE(3) free-space poses (2, 7) pq7_wxyz
    grasp_context: GraspContext
    deadline_ms: float
    permitted_joint_goals: Optional[np.ndarray] = None  # Optional legacy Q_free compatibility


@dataclass
class RetrievalResult:
    found: bool
    path: Optional[np.ndarray] = None       # (M, 7) float64 waypoints
    goal_index: Optional[int] = None        # Index into goal_poses_pq7 (or permitted_joint_goals)
    reason: str = ""
    build_ms: float = 0.0
    ik_ms: float = 0.0


@dataclass
class PhaseAuditReport:
    audited_pts: int = 0
    col_steps: int = 0
    col_step: int = -1
    col_body: str = ""
    col_partner: str = ""
    max_pen_mm: float = 0.0
    self_col_steps: int = 0
    scene_col_steps: int = 0
    carried_col_steps: int = 0
    limit_violated: bool = False
    max_step_rad: float = 0.0
    dedup_frames_skipped: int = 0

    def to_leaderboard_dict(self) -> dict[str, Any]:
        """Exact 5-field dict compatible with fetchbench-leaderboard v1.2+ schema."""
        return {
            "audited_pts": int(self.audited_pts),
            "col_steps": int(self.col_steps),
            "col_step": int(self.col_step),
            "col_body": str(self.col_body),
            "max_pen_mm": float(self.max_pen_mm),
        }

    def to_full_dict(self) -> dict[str, Any]:
        return {
            **self.to_leaderboard_dict(),
            "col_partner": str(self.col_partner),
            "self_col_steps": int(self.self_col_steps),
            "scene_col_steps": int(self.scene_col_steps),
            "carried_col_steps": int(self.carried_col_steps),
            "limit_violated": bool(self.limit_violated),
            "max_step_rad": float(self.max_step_rad),
            "dedup_frames_skipped": int(self.dedup_frames_skipped),
        }
