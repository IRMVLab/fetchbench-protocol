"""Pluggable physics backend abstraction (`SimBackend`) and deterministic CPU `DryRunSimBackend`."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from fetchbench_protocol.constants import (
    FR3_Q_MAX,
    FR3_Q_MIN,
    LOCKED_SIM_INVARIANTS,
    PUBLIC_TASKS,
    _core,
)
from fetchbench_protocol.types import (
    CuboidAsset,
    GraspContext,
    GraspPose,
    MeshAsset,
    Observation,
    ObservationKind,
)


@dataclass
class EvalFlags:
    z: bool
    x: bool
    e: bool

    @property
    def official_zxe(self) -> bool:
        return bool(self.z and self.x and self.e)

    @property
    def fetch_zx(self) -> bool:
        return bool(self.z and self.x)


@dataclass
class TaskInitState:
    scene_name: str
    task_id: int
    category: str
    q_init: np.ndarray                          # (7,) float64
    init_eval: EvalFlags
    ga_grasps_pq7: np.ndarray                   # (K, 7) float64
    gt_static_scene: list[dict[str, Any]]       # For C++ ExactAuditor (approach)
    gt_goal_static: dict[str, Any]              # Goal mesh entry (included during approach)
    gt_world_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraspOutcome:
    grasp_contact_left: bool
    grasp_contact_right: bool
    retract_contact_left: bool
    retract_contact_right: bool
    q_post: np.ndarray                          # (7,) float64
    finger_m: float
    hand_from_object_true: np.ndarray           # (4, 4) float64 (evaluator-private GT!)
    gt_static_scene_retrieval: list[dict[str, Any]]
    carried_mesh_path: str = ""
    carried_box_extents: Optional[tuple[float, float, float]] = None

    @property
    def grasp_contact_ok(self) -> bool:
        return bool(self.grasp_contact_left and self.grasp_contact_right)

    @property
    def retract_contact_ok(self) -> bool:
        return bool(self.retract_contact_left and self.retract_contact_right)


class SimBackend(ABC):
    """Engine-agnostic simulator interface (Official Isaac Gym, MuJoCo, Isaac Sim, DryRun)."""

    @abstractmethod
    def backend_name(self) -> str:
        """Stable identifier recorded in run metadata and receipts."""

    @abstractmethod
    def sim_invariants(self) -> dict[str, Any]:
        """Effective locked simulator settings & upstream provenance checksums."""

    @abstractmethod
    def load_scene(self, scene_name: str, num_tasks: int, observation_kind: ObservationKind) -> None:
        """Initialize or switch to a FetchBench scene."""

    @abstractmethod
    def reset_task(self, task_id: int) -> TaskInitState:
        """Reset scene to task `task_id` and run official 20 settling steps."""

    @abstractmethod
    def observe_approach(self, observation_kind: ObservationKind) -> Observation:
        """Return strictly boundary-enforced approach observation."""

    @abstractmethod
    def execute_arm(self, commands_f32: np.ndarray, gripper_state: int) -> np.ndarray:
        """Execute (T, 7) float32 joint commands; return measured (T, 2) finger positions."""

    @abstractmethod
    def eval_state(self) -> EvalFlags:
        """Evaluate official FetchBench (z, x, e) predicates at the current sim state."""

    @abstractmethod
    def execute_grasp_sequence(self) -> GraspOutcome:
        """Execute official +42mm Cartesian insert -> close_gripper(90) -> +20mm retract."""

    @abstractmethod
    def observe_retrieval(
        self, observation_kind: ObservationKind, grasp_outcome: GraspOutcome
    ) -> tuple[Observation, GraspContext]:
        """Return strictly boundary-enforced post-grasp retrieval observation & GraspContext."""

    @abstractmethod
    def hold_and_eval(self) -> EvalFlags:
        """Run official 600-step hold (`repeat()`) and return final EvalFlags."""

    def get_replay_trace(self) -> Optional[dict[str, Any]]:
        """Optional compact physical rollout trace for offline replay/video export."""
        return None

    def close(self) -> None:
        """Release simulator resources."""


def _box_mesh_arrays(extents: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = 0.5 * extents[0], 0.5 * extents[1], 0.5 * extents[2]
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    return v, f


def _sample_box_points(extents: tuple[float, float, float], center: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    hx, hy, hz = 0.5 * extents[0], 0.5 * extents[1], 0.5 * extents[2]
    pts = rng.uniform([-hx, -hy, -hz], [hx, hy, hz], size=(n, 3))
    # Snap each point to one of the 6 faces for realistic surface sampling
    face = rng.integers(0, 6, size=n)
    pts[face == 0, 0] = -hx
    pts[face == 1, 0] = hx
    pts[face == 2, 1] = -hy
    pts[face == 3, 1] = hy
    pts[face == 4, 2] = -hz
    pts[face == 5, 2] = hz
    return (pts + center[None, :]).astype(np.float32)


class DryRunSimBackend(SimBackend):
    """Deterministic CPU simulator backend for unit tests, CI, and defect-exposure calibration.

    Supports explicit fault injection so tests can prove all 7 failure buckets fire accurately.
    """

    DEFAULT_HOME = np.array(
        [-0.31267092, -1.1996635, 0.05781832, -2.1767514, 0.06494738, 0.9786396, 0.53001183],
        dtype=np.float64,
    )
    DEFAULT_APPROACH_Q = np.array(
        [0.05, -0.35, 0.0, -1.85, 0.0, 1.55, 0.785],
        dtype=np.float64,
    )

    def __init__(
        self,
        *,
        inject_slip: bool = False,
        inject_retract_slip: bool = False,
        inject_approach_e_fail: bool = False,
        inject_final_e_fail: bool = False,
        inject_start_invalid: bool = False,
        inject_obstacle_pos: Optional[tuple[float, float, float]] = None,
        inject_empty_partial_retrieval_goal: bool = False,
        record_replay: bool = False,
    ) -> None:
        self.inject_slip = inject_slip
        self.inject_retract_slip = inject_retract_slip
        self.inject_approach_e_fail = inject_approach_e_fail
        self.inject_final_e_fail = inject_final_e_fail
        self.inject_start_invalid = inject_start_invalid
        self.inject_obstacle_pos = inject_obstacle_pos
        self.inject_empty_partial_retrieval_goal = inject_empty_partial_retrieval_goal
        self.record_replay = bool(record_replay)

        self._scene_name = ""
        self._task_id = 0
        self._q = self.DEFAULT_HOME.copy()
        self._target_pos = np.array([0.48, 0.0, 0.30], dtype=np.float64)
        self._target_extents = (0.05, 0.05, 0.07)
        self._table_extents = (0.80, 1.20, 0.10)
        self._table_tf = np.eye(4, dtype=np.float64)
        self._table_tf[:3, 3] = [0.0, 0.0, -0.05]
        self._holding = False
        self._approach_done = False
        self._hand_from_obj = np.eye(4, dtype=np.float64)
        self._ga_grasps_pq7 = np.zeros((0, 7), dtype=np.float64)
        self._static_scene: list[dict[str, Any]] = []
        self._goal_static: dict[str, Any] = {}
        self._replay_q: list[np.ndarray] = []
        self._replay_obj: list[np.ndarray] = []
        self._replay_phase: list[int] = []

    def backend_name(self) -> str:
        return "dryrun_cpu_v2"

    def sim_invariants(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name(),
            "upstream_verified": False,
            "controller": dict(LOCKED_SIM_INVARIANTS),
        }

    def load_scene(self, scene_name: str, num_tasks: int, observation_kind: ObservationKind) -> None:
        self._scene_name = scene_name

    def reset_task(self, task_id: int) -> TaskInitState:
        self._task_id = int(task_id)
        self._holding = False
        self._approach_done = False
        self._q = self.DEFAULT_HOME.copy()
        self._replay_q = []
        self._replay_obj = []
        self._replay_phase = []
        if self.inject_start_invalid:
            self._q[5] = 0.0  # Violates FR3 j6 lower bound 0.5445

        # Construct a guaranteed-reachable GA grasp directly from DEFAULT_APPROACH_Q FK
        q_pre = self.DEFAULT_APPROACH_Q.copy()
        q_pre[0] += 0.05 * (task_id - 1.5)
        T_pre = np.asarray(_core.hand_pose(q_pre), dtype=np.float64)
        pre_off = float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"])
        p_grasp = T_pre[:3, 3] + pre_off * T_pre[:3, 2]
        grasp_pose = GraspPose(translation_m=p_grasp, rotation=T_pre[:3, :3])
        self._ga_grasps_pq7 = grasp_pose.to_pq7_wxyz()[None, :]

        # Place target object at grasp tip (+0.103m along grasp +Z)
        self._target_pos = p_grasp + 0.103 * T_pre[:3, 2]
        target_tf = np.eye(4, dtype=np.float64)
        target_tf[:3, 3] = self._target_pos
        self._goal_static = {
            "name": "target",
            "box_extents": list(self._target_extents),
            "world_from_mesh": target_tf,
        }
        self._static_scene = [
            {"name": "table", "box_extents": list(self._table_extents), "world_from_mesh": self._table_tf.copy()},
        ]
        if self.inject_obstacle_pos is not None:
            obs_tf = np.eye(4, dtype=np.float64)
            obs_tf[:3, 3] = list(self.inject_obstacle_pos)
            self._static_scene.append(
                {"name": "scene_0", "box_extents": [0.16, 0.16, 0.16], "world_from_mesh": obs_tf}
            )

        category = PUBLIC_TASKS.get((self._scene_name, self._task_id), "on_table")
        return TaskInitState(
            scene_name=self._scene_name,
            task_id=self._task_id,
            category=category,
            q_init=self._q.copy(),
            init_eval=EvalFlags(z=False, x=False, e=True),
            ga_grasps_pq7=self._ga_grasps_pq7.copy(),
            gt_static_scene=[dict(x) for x in self._static_scene] + [dict(self._goal_static)],
            gt_goal_static=dict(self._goal_static),
        )

    def observe_approach(self, observation_kind: ObservationKind) -> Observation:
        rng = np.random.default_rng(1000 + self._task_id)
        scene_pts = _sample_box_points(self._table_extents, self._table_tf[:3, 3], 256, rng)
        if self.inject_obstacle_pos is not None:
            obs_pts = _sample_box_points((0.16, 0.16, 0.16), np.asarray(self.inject_obstacle_pos), 128, rng)
            scene_pts = np.concatenate([scene_pts, obs_pts], axis=0)
        n_goal = 64 if observation_kind == ObservationKind.PARTIAL_PC else 128
        goal_pts = _sample_box_points(self._target_extents, self._target_pos, n_goal, rng)

        scene_meshes, goal_mesh, cuboids = None, None, None
        if observation_kind == ObservationKind.MESH:
            tv, tf = _box_mesh_arrays(self._target_extents)
            goal_mesh = MeshAsset("target", tv, tf, self._goal_static["world_from_mesh"].copy())
            cuboids = [CuboidAsset("table", self._table_extents, self._table_tf.copy())]
            scene_meshes = []
            if self.inject_obstacle_pos is not None:
                ov, of = _box_mesh_arrays((0.16, 0.16, 0.16))
                otf = np.eye(4); otf[:3, 3] = list(self.inject_obstacle_pos)
                scene_meshes.append(MeshAsset("scene_0", ov, of, otf))

        cam_ext = np.stack([np.eye(4, dtype=np.float64), np.eye(4, dtype=np.float64)], axis=0)
        cam_ext[0, :3, 3] = [0.95, 0.45, 0.85]
        cam_ext[1, :3, 3] = [0.95, -0.45, 0.85]

        return Observation(
            kind=observation_kind,
            scene_xyz=scene_pts,
            goal_xyz=goal_pts,
            finger_m=0.04,
            pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
            camera_extrinsics=cam_ext,
            scene_meshes=scene_meshes,
            goal_mesh=goal_mesh,
            cuboids=cuboids,
        )

    def execute_arm(self, commands_f32: np.ndarray, gripper_state: int) -> np.ndarray:
        f_val = 0.04 if gripper_state == 0 else 0.022
        phase_id = 1 if gripper_state == 0 else 5
        if self.record_replay:
            step_stride = max(1, len(commands_f32) // 40)
            for k in range(0, len(commands_f32), step_stride):
                qk = np.asarray(commands_f32[k], dtype=np.float64)
                self._replay_q.append(np.concatenate([qk, [f_val, f_val]]).astype("<f4"))
                if self._holding:
                    Th = np.asarray(_core.hand_pose(qk), dtype=np.float64)
                    To = Th @ self._hand_from_obj
                    op = GraspPose(To[:3, 3], To[:3, :3]).to_pq7_wxyz()
                else:
                    op = np.array([self._target_pos[0], self._target_pos[1], self._target_pos[2], 1.0, 0.0, 0.0, 0.0])
                self._replay_obj.append(op[None, :].astype("<f4"))
                self._replay_phase.append(phase_id)
        self._q = np.asarray(commands_f32[-1], dtype=np.float64).copy()
        if gripper_state == 0:
            self._approach_done = True
        return np.full((len(commands_f32), 2), f_val, dtype=np.float32)

    def eval_state(self) -> EvalFlags:
        if self._holding:
            T_hand = np.asarray(_core.hand_pose(self._q), dtype=np.float64)
            obj_pos = (T_hand @ self._hand_from_obj)[:3, 3]
        else:
            obj_pos = self._target_pos
        th = LOCKED_SIM_INVARIANTS["thresholds"]
        z_ok = bool(obj_pos[2] >= th["z_threshold"])
        x_ok = bool(obj_pos[0] <= th["x_threshold"])
        e_ok = not (self.inject_approach_e_fail if (self._approach_done and not self._holding) else self.inject_final_e_fail)
        if self.inject_approach_e_fail and self._holding:
            e_ok = False
        return EvalFlags(z=z_ok, x=x_ok, e=e_ok)

    def execute_grasp_sequence(self) -> GraspOutcome:
        T_pre = np.asarray(_core.hand_pose(self._q), dtype=np.float64)
        # Check physical grasp alignment: tip after +42mm insert must be within 6cm of target center
        p_tip = T_pre[:3, 3] + (0.042 + 0.103) * T_pre[:3, 2]
        aligned = float(np.linalg.norm(p_tip - self._target_pos)) <= 0.06
        grasp_ok = aligned and (not self.inject_slip)
        retract_ok = grasp_ok and (not self.inject_retract_slip)
        self._holding = retract_ok

        T_hand_inv = np.linalg.inv(T_pre)
        T_obj = np.eye(4, dtype=np.float64)
        T_obj[:3, 3] = self._target_pos
        self._hand_from_obj = T_hand_inv @ T_obj
        return GraspOutcome(
            grasp_contact_left=grasp_ok,
            grasp_contact_right=grasp_ok,
            retract_contact_left=retract_ok,
            retract_contact_right=retract_ok,
            q_post=self._q.copy(),
            finger_m=0.022 if grasp_ok else 0.0,
            hand_from_object_true=self._hand_from_obj.copy(),
            gt_static_scene_retrieval=[dict(x) for x in self._static_scene],
            carried_box_extents=self._target_extents,
        )

    def observe_retrieval(
        self, observation_kind: ObservationKind, grasp_outcome: GraspOutcome
    ) -> tuple[Observation, GraspContext]:
        rng = np.random.default_rng(2000 + self._task_id)
        scene_pts = _sample_box_points(self._table_extents, self._table_tf[:3, 3], 256, rng)
        if self.inject_obstacle_pos is not None:
            obs_pts = _sample_box_points((0.16, 0.16, 0.16), np.asarray(self.inject_obstacle_pos), 128, rng)
            scene_pts = np.concatenate([scene_pts, obs_pts], axis=0)

        T_hand = np.asarray(_core.hand_pose(grasp_outcome.q_post), dtype=np.float64)
        z_lift = float(LOCKED_SIM_INVARIANTS["attach_object_z_offset"])

        if observation_kind == ObservationKind.PARTIAL_PC and self.inject_empty_partial_retrieval_goal:
            goal_in_hand = np.zeros((0, 3), dtype=np.float32)
        else:
            goal_world = _sample_box_points(self._target_extents, self._target_pos, 64, rng)
            goal_in_hand = ((goal_world.astype(np.float64) + np.array([[0.0, 0.0, z_lift]]) - T_hand[:3, 3]) @ T_hand[:3, :3]).astype(np.float32)

        scene_meshes, goal_mesh_in_hand, cuboids = None, None, None
        if observation_kind == ObservationKind.MESH:
            tv, tf = _box_mesh_arrays(self._target_extents)
            T_shifted = grasp_outcome.hand_from_object_true.copy()
            T_shifted[:3, 3] += T_hand[:3, :3].T @ np.array([0.0, 0.0, z_lift])
            goal_mesh_in_hand = MeshAsset("carried_object", tv, tf, T_shifted)
            cuboids = [CuboidAsset("table", self._table_extents, self._table_tf.copy())]
            scene_meshes = []
            if self.inject_obstacle_pos is not None:
                ov, of = _box_mesh_arrays((0.16, 0.16, 0.16))
                otf = np.eye(4); otf[:3, 3] = list(self.inject_obstacle_pos)
                scene_meshes.append(MeshAsset("scene_0", ov, of, otf))

        obs = Observation(
            kind=observation_kind,
            scene_xyz=scene_pts,
            goal_xyz=goal_in_hand,
            finger_m=grasp_outcome.finger_m,
            pre_offset_m=float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"]),
            scene_meshes=scene_meshes,
            goal_mesh=goal_mesh_in_hand,
            cuboids=cuboids,
        )
        gctx = GraspContext(
            finger_m=grasp_outcome.finger_m,
            hand_pose_4x4=T_hand,
            attach_z_offset_m=z_lift,
            observed_goal_in_hand_xyz=goal_in_hand,
            goal_mesh_in_hand=goal_mesh_in_hand,
        )
        return obs, gctx

    def hold_and_eval(self) -> EvalFlags:
        return self.eval_state()

    def get_replay_trace(self) -> Optional[dict[str, Any]]:
        if not self.record_replay or not self._replay_q:
            return None
        return {
            "q_actual": np.asarray(self._replay_q, dtype="<f4"),
            "obj_poses": np.asarray(self._replay_obj, dtype="<f4"),
            "phase_id": np.asarray(self._replay_phase, dtype=np.int32),
            "scene_boxes": [
                {"name": s["name"], "extents": list(s["box_extents"]), "world_from_mesh": np.asarray(s["world_from_mesh"]).tolist()}
                for s in self._static_scene
                if "box_extents" in s
            ],
            "target_box_extents": list(self._target_extents),
        }
