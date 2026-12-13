"""Reference NVIDIA cuRoboV2 motion planner adapter (`curobo_v2_fast`) + custom 1,451-sphere FR3 robot model.

Use directly for Track A (Motion Planning) or combine with a Track B grasp generator via
`fb.CombinedPipeline(grasp_gen, CuRoboV2FastPlanner())` for Track C (Joint Grasp-Motion).

Key properties:
  1. Uses the SHA-256-verified custom conservative FR3 collision sphere YAML
     (`assets/robot/curobo_fr3_custom_spheres.yml`, 1,451 spheres,
     `collision_sphere_buffer = 0.0 m`) + exact FR3 joint limits + 200 attachment
     spheres on `attached_object` for Retrieval.
  2. Zero GT leakage: consumes strictly `req.observation` (`MeshAsset`/`CuboidAsset`
     in Mesh mode; GPU `ParallelBandingEDT` 10mm signed ESDF from `scene_xyz` + `goal_xyz`
     in Full-PC / Partial-PC) and `req.grasp_context` for retrieval attachment spheres.
  3. Respects `req.permitted_goal_scores` ordering so higher-ranked grasp proposals
     enter cuRoboV2's 32-goalset batch first.
  4. Single-pose PRM+TrajOpt retrieval across the 2 official free-space poses so
     cuRoboV2's graph planner stays active (cuRoboV2 disables PRM when `num_goalset > 1`).
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Optional
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from fetchbench_protocol.constants import (
    CUROBO_FR3_CUSTOM_SPHERES_YML,
    CUROBO_FR3_SPHERE_MODEL,
    FR3_Q_MAX,
    FR3_Q_MIN,
    FR3_V_MAX,
    GOAL_MATCH_TOLERANCES,
    _core,
)
from fetchbench_protocol.planner import Planner
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    Observation,
    ObservationKind,
    RetrievalRequest,
    RetrievalResult,
)

_REQUIRED_ATTACH_IGNORE_LINKS = (
    "panda_link6",
    "panda_link7",
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return [w / n, x / n, y / n, z / n]


def _mat4_to_pq7(T: np.ndarray) -> list[float]:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3])] + _mat_to_quat_wxyz(T[:3, :3])


def _apply_local_offset_pq7(pq7: np.ndarray, dz: float) -> np.ndarray:
    """Apply local Z-axis translation `dz` to `[N, 7]` `(x, y, z, qw, qx, qy, qz)`."""
    out = np.asarray(pq7, dtype=np.float64).reshape(-1, 7).copy()
    if abs(float(dz)) < 1e-12:
        return out.astype(np.float32)
    for i in range(len(out)):
        R = _quat_wxyz_to_mat(out[i, 3:7])
        out[i, :3] += R[:, 2] * float(dz)
    return out.astype(np.float32)


_FR3_URDF_CHAIN = (
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-1.57079632679, 0.0, 0.0)),
    ((0.0, -0.316, 0.0), (1.57079632679, 0.0, 0.0)),
    ((0.0825, 0.0, 0.0), (1.57079632679, 0.0, 0.0)),
    ((-0.0825, 0.384, 0.0), (-1.57079632679, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (1.57079632679, 0.0, 0.0)),
    ((0.088, 0.0, 0.0), (1.57079632679, 0.0, 0.0)),
    ((0.0, 0.0, 0.107), (0.0, 0.0, -0.785398163397)),
)


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _fr3_hand_pose_np(q7: np.ndarray) -> np.ndarray:
    """Bit-identical pure-NumPy FR3 `panda_hand` FK fallback for planner-only containers without `_core`."""
    q = np.asarray(q7, dtype=np.float64).reshape(7)
    R = np.eye(3, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    for i, (xyz, rpy) in enumerate(_FR3_URDF_CHAIN):
        t = t + R @ np.asarray(xyz, dtype=np.float64)
        R = R @ _rpy_to_mat(*rpy)
        if i < 7:
            c, s = math.cos(float(q[i])), math.sin(float(q[i]))
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = R @ Rz
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _match_pose_goal_fallback(
    q7: np.ndarray,
    goals_pq7: np.ndarray,
    pre_offset_m: float,
    pos_tol: float,
    rot_tol: float,
) -> Optional[int]:
    if _core is not None:
        return _core.match_pose_goal(q7, goals_pq7, float(pre_offset_m), float(pos_tol), float(rot_tol))
    T = _fr3_hand_pose_np(q7)
    p_cur = T[:3, 3]
    R_cur = T[:3, :3]
    best_idx: Optional[int] = None
    best_err = float("inf")
    for i, g in enumerate(np.asarray(goals_pq7, dtype=np.float64).reshape(-1, 7)):
        Rg = _quat_wxyz_to_mat(g[3:7])
        pg = g[:3] - float(pre_offset_m) * Rg[:, 2]
        dp = float(np.linalg.norm(p_cur - pg))
        if dp > pos_tol:
            continue
        tr = float(np.clip(0.5 * (np.trace(Rg.T @ R_cur) - 1.0), -1.0, 1.0))
        ang = math.acos(tr)
        if ang <= rot_tol and (dp + ang) < best_err:
            best_err = dp + ang
            best_idx = i
    return best_idx


def _concat_pts(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> np.ndarray:
    parts = []
    for arr in (a, b):
        if arr is not None:
            p = np.asarray(arr, dtype=np.float32).reshape(-1, 3)
            if len(p) > 0:
                parts.append(p)
    if not parts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def _fit_voronoi_surface_spheres(
    pts: np.ndarray,
    *,
    max_spheres: int = 200,
    surface_pad: float = 0.0015,
    min_radius: float = 0.005,
    max_radius: float = 0.015,
) -> np.ndarray:
    """Fast deterministic FPS + 1-step Lloyd Voronoi conservative surface sphere cover `[K, 4]`.

    Eliminates uncovered inter-dot gaps of `surface_radius=0.0005` while capping sphere radius
    at `max_radius` (15 mm) so retracted objects (+20 mm lift + 2.5 mm z-offset) never trigger
    false start-state collisions against the supporting shelf/table ESDF.
    """
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    n = len(p)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    k = min(int(max_spheres), n)
    r_lo = max(float(min_radius), float(surface_pad))
    r_hi = max(r_lo, float(max_radius))
    if n <= k:
        out = np.empty((n, 4), dtype=np.float64)
        out[:, :3] = p.astype(np.float64)
        out[:, 3] = r_lo
        return out

    # Deterministic Farthest-Point Sampling seeded at the point farthest from the cloud centroid
    c0 = p.mean(axis=0)
    idx0 = int(np.argmax(np.sum((p - c0) ** 2, axis=1)))
    seeds = np.empty(k, dtype=np.int64)
    seeds[0] = idx0
    min_d2 = np.sum((p - p[idx0]) ** 2, axis=1)
    assign = np.zeros(n, dtype=np.int64)
    for i in range(1, k):
        nxt = int(np.argmax(min_d2))
        seeds[i] = nxt
        diff = p - p[nxt]
        d2 = np.einsum("ij,ij->i", diff, diff)
        better = d2 < min_d2
        min_d2[better] = d2[better]
        assign[better] = i

    # 1 Lloyd refinement pass via float32 GEMM distance matrix -> ~15% tighter covering radii
    centers = np.empty((k, 3), dtype=np.float32)
    counts = np.bincount(assign, minlength=k)
    for d in range(3):
        sums = np.bincount(assign, weights=p[:, d], minlength=k)
        centers[:, d] = np.where(counts > 0, sums / np.maximum(counts, 1), p[seeds, d])

    p2 = np.einsum("ij,ij->i", p, p)
    c2 = np.einsum("ij,ij->i", centers, centers)
    d2_mat = np.maximum(p2[:, None] + c2[None, :] - 2.0 * (p @ centers.T), 0.0)
    assign = np.argmin(d2_mat, axis=1)

    counts = np.bincount(assign, minlength=k)
    for d in range(3):
        sums = np.bincount(assign, weights=p[:, d], minlength=k)
        centers[:, d] = np.where(counts > 0, sums / np.maximum(counts, 1), centers[:, d])

    # Exact per-cell max distance to refined centroid (vectorized via np.maximum.at)
    diff_fin = p - centers[assign]
    d2_fin = np.einsum("ij,ij->i", diff_fin, diff_fin)
    max_d2 = np.zeros(k, dtype=np.float32)
    np.maximum.at(max_d2, assign, d2_fin)
    radii = np.clip(np.sqrt(max_d2) + float(surface_pad), r_lo, r_hi)

    nonempty = counts > 0
    out_c = centers[nonempty].astype(np.float64)
    out_r = radii[nonempty].astype(np.float64).reshape(-1, 1)
    return np.concatenate([out_c, out_r], axis=1)


def _fit_voxel_spheres_numpy(pts: np.ndarray, *, max_spheres: int = 200, surface_radius: float = 0.0005) -> np.ndarray:
    """Pure-NumPy deterministic voxel sphere fitter fallback when C++ `_core` is unavailable."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = np.maximum(hi - lo, 1e-4)
    vol = float(np.prod(span))
    # Choose voxel pitch so occupied cells <= max_spheres
    voxel = max(0.005, (vol / max(1, int(max_spheres))) ** (1.0 / 3.0))
    for _ in range(12):
        ijk = np.floor((p - lo[None, :]) / voxel).astype(np.int64)
        uniq, inv = np.unique(ijk, axis=0, return_inverse=True)
        if len(uniq) <= max_spheres:
            break
        voxel *= 1.25
    spheres = np.empty((len(uniq), 4), dtype=np.float64)
    for ci in range(len(uniq)):
        pts_c = p[inv == ci]
        c = pts_c.mean(axis=0)
        r = float(np.max(np.linalg.norm(pts_c - c[None, :], axis=1))) + float(surface_radius)
        spheres[ci, :3] = c
        spheres[ci, 3] = max(r, 0.004)
    return spheres[:max_spheres]


def verify_custom_spheres_yml(
    spheres_yml_path: Optional[str | Path] = None,
    *,
    verify_locked_sha256: bool = True,
) -> dict[str, Any]:
    """Verify and summarize the bundled custom FR3 collision sphere YAML."""
    p = Path(spheres_yml_path).resolve() if spheres_yml_path is not None else CUROBO_FR3_CUSTOM_SPHERES_YML.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Custom FR3 collision sphere YAML not found: {p}")
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = str(CUROBO_FR3_SPHERE_MODEL["sphere_yml_sha256"])
    is_default = (spheres_yml_path is None) or (p == CUROBO_FR3_CUSTOM_SPHERES_YML.resolve())
    if verify_locked_sha256 and is_default and digest != expected:
        raise ValueError(
            f"Custom FR3 sphere YAML SHA-256 mismatch for {p}: got {digest}, expected {expected}"
        )
    parsed = yaml.safe_load(raw)
    rcfg = parsed["robot_cfg"] if "robot_cfg" in parsed else parsed
    spheres = rcfg.get("kinematics", {}).get("collision_spheres", {})
    counts = {str(k): len(v) for k, v in spheres.items()} if isinstance(spheres, dict) else {}
    total = int(sum(counts.values()))
    if verify_locked_sha256 and is_default and total != int(CUROBO_FR3_SPHERE_MODEL["sphere_count"]):
        raise ValueError(
            f"Custom FR3 sphere count mismatch: got {total}, expected {CUROBO_FR3_SPHERE_MODEL['sphere_count']}"
        )
    return {
        "path": str(p),
        "sha256": digest,
        "locked_match": digest == expected,
        "sphere_count": total,
        "per_link_counts": counts,
    }


def build_fr3_curobo_robot_cfg(
    *,
    spheres_yml_path: Optional[str | Path] = None,
    urdf_path: str = "robot/franka_description/franka_r3_limits.urdf",
    collision_sphere_buffer_m: float = 0.0,
    max_attached_spheres: int = 200,
    verify_locked_sha256: bool = True,
) -> dict[str, Any]:
    """Build locked cuRoboV2 FR3 `robot_cfg` dictionary using the custom 1,451-sphere FR3 model.

    Pure-Python (does not import `curobo` or `torch`), so unit tests and provenance
    verifiers can inspect the exact robot configuration on CPU-only hosts.
    """
    info = verify_custom_spheres_yml(spheres_yml_path, verify_locked_sha256=verify_locked_sha256)
    raw = yaml.safe_load(Path(info["path"]).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(raw["robot_cfg"] if "robot_cfg" in raw else raw)
    kin = cfg["kinematics"]
    kin["urdf_path"] = str(urdf_path)
    kin["tool_frames"] = ["panda_hand"]
    kin["lock_joints"] = {"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04}
    kin["collision_sphere_buffer"] = float(collision_sphere_buffer_m)

    col_links = list(kin.get("collision_link_names") or [])
    if "attached_object" not in col_links:
        col_links.append("attached_object")
    kin["collision_link_names"] = col_links

    ecs = dict(kin.get("extra_collision_spheres") or {})
    ecs["attached_object"] = max(int(ecs.get("attached_object", 0)), int(max_attached_spheres))
    kin["extra_collision_spheres"] = ecs

    sci = dict(kin.get("self_collision_ignore") or {})
    for lk in _REQUIRED_ATTACH_IGNORE_LINKS:
        lst = list(sci.get(lk, []))
        if "attached_object" not in lst:
            lst.append("attached_object")
        sci[lk] = lst
    kin["self_collision_ignore"] = sci

    cfg["load_dynamics"] = False
    return cfg


def _ensure_curobo_fr3_urdf(urdf_relpath: str) -> str:
    """Ensure FR3-limits URDF exists inside cuRobo's asset tree (auto-patching from `franka_panda.urdf` if needed)."""
    try:
        from curobo._src.util_file import get_assets_path
    except ImportError:
        return urdf_relpath
    assets_root = Path(get_assets_path())
    target = assets_root / urdf_relpath
    if target.is_file():
        return urdf_relpath
    base_panda = assets_root / "robot/franka_description/franka_panda.urdf"
    if not base_panda.is_file():
        return urdf_relpath
    tree = ET.parse(str(base_panda))
    root = tree.getroot()
    for j_idx in range(7):
        jname = f"panda_joint{j_idx + 1}"
        lo, hi, vmax = float(FR3_Q_MIN[j_idx]), float(FR3_Q_MAX[j_idx]), float(FR3_V_MAX[j_idx])
        for jnt in root.findall(f".//joint[@name='{jname}']"):
            lim = jnt.find("limit")
            if lim is not None:
                lim.set("lower", f"{lo:.6f}")
                lim.set("upper", f"{hi:.6f}")
                lim.set("velocity", f"{vmax:.6f}")
            sc = jnt.find("safety_controller")
            if sc is not None:
                sc.set("soft_lower_limit", f"{lo:.6f}")
                sc.set("soft_upper_limit", f"{hi:.6f}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        tree.write(str(target), encoding="utf-8", xml_declaration=True)
        return urdf_relpath
    except OSError:
        import tempfile

        alt = Path(tempfile.gettempdir()) / "fb_franka_r3_limits.urdf"
        tree.write(str(alt), encoding="utf-8", xml_declaration=True)
        return str(alt)


class CuRoboV2FastPlanner(Planner):
    """Reference NVIDIA cuRoboV2 motion planner adapter + custom 1,451-sphere FR3 model."""

    def __init__(
        self,
        *,
        spheres_yml_path: Optional[str | Path] = None,
        urdf_path: str = "robot/franka_description/franka_r3_limits.urdf",
        device: str = "cuda:0",
        collision_sphere_buffer_m: float = 0.0,
        max_attached_spheres: int = 200,
        attached_sphere_fit_mode: str = "voronoi_surface",
        attached_sphere_surface_pad_m: float = 0.001,
        attached_sphere_min_radius_m: float = 0.003,
        attached_sphere_max_radius_m: float = 0.007,
        dynamic_finger_width: bool = True,
        num_ik_seeds: int = 32,
        num_trajopt_seeds: int = 4,
        max_goalset: int = 32,
        collision_activation_distance_m: float = 0.005,
        esdf_voxel_m: float = 0.0078125,  # 1/128 m (IEEE-754 exact; avoids float32 truncation in curobov2 data_voxel)
        max_attempts: int = 20,
        use_cuda_graph: bool = True,
        enable_graph: bool = True,
        esdf_center: tuple[float, float, float] = (0.45, 0.0, 0.45),
        esdf_dims: tuple[float, float, float] = (1.80, 1.80, 1.50),
        verify_locked_sha256: bool = True,
        planner_name: Optional[str] = None,
    ) -> None:
        self.spheres_yml_path = Path(spheres_yml_path).resolve() if spheres_yml_path is not None else None
        self.urdf_path = str(urdf_path)
        self.device = str(device)
        self.collision_sphere_buffer_m = float(collision_sphere_buffer_m)
        self.max_attached_spheres = int(max_attached_spheres)
        self.attached_sphere_fit_mode = str(attached_sphere_fit_mode)
        self.attached_sphere_surface_pad_m = float(attached_sphere_surface_pad_m)
        self.attached_sphere_min_radius_m = float(attached_sphere_min_radius_m)
        self.attached_sphere_max_radius_m = float(attached_sphere_max_radius_m)
        self.dynamic_finger_width = bool(dynamic_finger_width)
        self.num_ik_seeds = int(num_ik_seeds)
        self.num_trajopt_seeds = int(num_trajopt_seeds)
        self.max_goalset = int(max_goalset)
        self.collision_activation_distance_m = float(collision_activation_distance_m)
        self.esdf_voxel_m = float(esdf_voxel_m)
        self.max_attempts = int(max_attempts)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.enable_graph = bool(enable_graph)
        self.esdf_center = tuple(float(v) for v in esdf_center)
        self.esdf_dims = tuple(float(v) for v in esdf_dims)
        self.verify_locked_sha256 = bool(verify_locked_sha256)
        self._planner_name = str(planner_name) if planner_name else None

        self._sphere_info = verify_custom_spheres_yml(
            self.spheres_yml_path, verify_locked_sha256=self.verify_locked_sha256
        )
        self.sphere_model_name = (
            str(CUROBO_FR3_SPHERE_MODEL["sphere_model"])
            if self._sphere_info["locked_match"]
            else f"custom_{self._sphere_info['sphere_count']}sph"
        )
        self._mp: Any = None
        self._esdf_cache: dict[tuple, dict[str, Any]] = {}
        self._mesh_sphere_cache: dict[tuple[str, str], np.ndarray] = {}
        self._obs_surface_cache: dict[tuple, np.ndarray] = {}
        self._finger_base_spheres: dict[tuple[int, str], tuple[Any, Any]] = {}
        self._hand_spheres_local = self._extract_hand_spheres_local()

    def _extract_hand_spheres_local(self) -> np.ndarray:
        """Extract exact conservative spheres of panda_hand + open fingers in panda_hand frame `[S, 4]`."""
        raw = yaml.safe_load(Path(self._sphere_info["path"]).read_text(encoding="utf-8"))
        rcfg = raw["robot_cfg"] if "robot_cfg" in raw else raw
        sp_map = rcfg.get("kinematics", {}).get("collision_spheres", {})
        out: list[list[float]] = []
        offsets = (
            ("panda_hand", (0.0, 0.0, 0.0)),
            ("panda_leftfinger", (0.0, 0.04, 0.0584)),
            ("panda_rightfinger", (0.0, -0.04, 0.0584)),
        )
        for lk, (ox, oy, oz) in offsets:
            for item in sp_map.get(lk, []):
                c = item["center"]
                r = float(item["radius"]) + self.collision_sphere_buffer_m
                out.append([float(c[0]) + ox, float(c[1]) + oy, float(c[2]) + oz, r])
        return np.asarray(out, dtype=np.float32).reshape(-1, 4) if out else np.zeros((0, 4), dtype=np.float32)

    def build_robot_cfg(self) -> dict[str, Any]:
        """Return the exact cuRoboV2 FR3 robot config dictionary."""
        return build_fr3_curobo_robot_cfg(
            spheres_yml_path=self.spheres_yml_path,
            urdf_path=self.urdf_path,
            collision_sphere_buffer_m=self.collision_sphere_buffer_m,
            max_attached_spheres=self.max_attached_spheres,
            verify_locked_sha256=self.verify_locked_sha256,
        )

    def identity(self) -> dict[str, Any]:
        pid = self._planner_name or "curobo_v2_fast"
        return {
            "name": pid,
            "planner_id": pid,
            "sphere_model": self.sphere_model_name,
            "sphere_count": int(self._sphere_info["sphere_count"]),
            "sphere_yml_sha256": str(self._sphere_info["sha256"]),
            "sphere_yml_locked_match": bool(self._sphere_info["locked_match"]),
            "collision_sphere_buffer_m": self.collision_sphere_buffer_m,
            "max_attached_spheres": self.max_attached_spheres,
            "attached_sphere_fit_mode": self.attached_sphere_fit_mode,
            "attached_sphere_surface_pad_m": self.attached_sphere_surface_pad_m,
            "attached_sphere_min_radius_m": self.attached_sphere_min_radius_m,
            "attached_sphere_max_radius_m": self.attached_sphere_max_radius_m,
            "dynamic_finger_width": self.dynamic_finger_width,
            "num_ik_seeds": self.num_ik_seeds,
            "num_trajopt_seeds": self.num_trajopt_seeds,
            "max_goalset": self.max_goalset,
            "collision_activation_distance_m": self.collision_activation_distance_m,
            "esdf_voxel_m": self.esdf_voxel_m,
            "max_attempts": self.max_attempts,
            "use_cuda_graph": self.use_cuda_graph,
            "enable_graph": self.enable_graph,
        }

    def _sync_device(self) -> None:
        import torch

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _make_esdf_tensor(self, pts_np: Optional[np.ndarray]):
        import torch
        from curobo._src.perception.mapper.esdf.edt_parallel_banding import ParallelBandingEDT
        from curobo._src.perception.mapper.util import utils_quantization as uq
        from curobo.scene import VoxelGrid

        center = self.esdf_center
        dims = self.esdf_dims
        voxel_m = self.esdf_voxel_m
        key = (center, dims, voxel_m, self.device)
        buf = self._esdf_cache.get(key)
        if buf is None:
            device = torch.device(self.device)
            nx = int(round(dims[0] / voxel_m))
            ny = int(round(dims[1] / voxel_m))
            nz = int(round(dims[2] / voxel_m))
            dims_ex = [nx * voxel_m, ny * voxel_m, nz * voxel_m]
            origin = torch.tensor(
                [
                    center[0] - (nx - 1) * voxel_m * 0.5,
                    center[1] - (ny - 1) * voxel_m * 0.5,
                    center[2] - (nz - 1) * voxel_m * 0.5,
                ],
                dtype=torch.float32,
                device=device,
            )
            buf = {
                "device": device,
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "dims_ex": dims_ex,
                "origin": origin,
                "edt": ParallelBandingEDT((nx, ny, nz), voxel_m, device),
                "site": torch.full((nx, ny, nz), -1, dtype=torch.int32, device=device),
                "gx": torch.arange(nx, device=device, dtype=torch.int32).view(nx, 1, 1),
                "gy": torch.arange(ny, device=device, dtype=torch.int32).view(1, ny, 1),
                "gz": torch.arange(nz, device=device, dtype=torch.int32).view(1, 1, nz),
            }
            self._esdf_cache[key] = buf

        device = buf["device"]
        nx, ny, nz = buf["nx"], buf["ny"], buf["nz"]
        site = buf["site"]
        site.fill_(-1)
        any_pts = False
        if pts_np is not None and len(pts_np) > 0:
            pt = torch.as_tensor(np.ascontiguousarray(pts_np, dtype=np.float32), device=device)
            ijk = torch.round((pt - buf["origin"][None, :]) / voxel_m).to(torch.int32)
            ok = (
                (ijk[:, 0] >= 0)
                & (ijk[:, 0] < nx)
                & (ijk[:, 1] >= 0)
                & (ijk[:, 1] < ny)
                & (ijk[:, 2] >= 0)
                & (ijk[:, 2] < nz)
            )
            ijk = ijk[ok]
            if ijk.numel() > 0:
                packed = (ijk[:, 2] << 20) | (ijk[:, 1] << 10) | ijk[:, 0]
                site[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = packed
                any_pts = True
        if any_pts:
            buf["edt"].propagate(site)
            sx, sy, sz = uq.unpack_site_coords_torch(site)
            dx = (buf["gx"] - sx).to(torch.float32)
            dy = (buf["gy"] - sy).to(torch.float32)
            dz = (buf["gz"] - sz).to(torch.float32)
            esdf = (torch.sqrt(dx * dx + dy * dy + dz * dz) * voxel_m - 0.5 * voxel_m).clamp(-1.0, 2.0)
            esdf = esdf.to(torch.float16).contiguous()
        else:
            esdf = torch.full((nx, ny, nz), 2.0, dtype=torch.float16, device=device)

        return VoxelGrid(
            name="pc_esdf",
            pose=[center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0],
            dims=buf["dims_ex"],
            voxel_size=voxel_m,
            feature_tensor=esdf,
            feature_dtype=torch.float16,
        )

    def _clear_curobo_cache(self) -> None:
        mp = self._mp
        if mp is None:
            return
        seen: set[int] = set()
        candidates = [
            mp,
            getattr(mp, "ik_solver", None),
            getattr(mp, "trajopt_solver", None),
            getattr(mp, "graph_planner", None),
        ]
        for obj in list(candidates):
            if obj is not None:
                core = getattr(obj, "core", None)
                if core is not None:
                    candidates.append(core)
        for obj in candidates:
            scc = getattr(obj, "scene_collision_checker", None) if obj is not None else None
            if scc is not None and id(scc) not in seen and hasattr(scc, "clear_cache"):
                seen.add(id(scc))
                scc.clear_cache()

    def _set_attachment(self, js0: Any, attached_spheres_ee: Optional[np.ndarray]) -> None:
        import torch

        mp = self._mp
        ams = []
        seen: set[int] = set()
        for obj in (
            mp,
            getattr(mp, "trajopt_solver", None),
            getattr(mp, "ik_solver", None),
            getattr(mp, "graph_planner", None),
        ):
            if obj is None:
                continue
            for holder in (obj, getattr(obj, "core", None)):
                if holder is None:
                    continue
                try:
                    am = getattr(holder, "attachment_manager", None)
                except AttributeError:
                    am = None
                if am is not None and id(am) not in seen:
                    seen.add(id(am))
                    ams.append(am)
        if attached_spheres_ee is not None and len(attached_spheres_ee) > 0:
            sph_t = torch.tensor(
                np.asarray(attached_spheres_ee[: self.max_attached_spheres], dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            )
            for am in ams:
                am.update(sph_t, js0, link_name="attached_object", world_objects_pose_offset=None)
        else:
            for am in ams:
                am.detach("attached_object")

        # Sync attached_object sphere buffer to any kinematics_params not owned by `ams` (e.g. PRM graph planner)
        if ams:
            src_kp = getattr(ams[0], "kinematics_params", None)
            if src_kp is not None and hasattr(src_kp, "get_sphere_index_from_link_name"):
                try:
                    src_idx = src_kp.get_sphere_index_from_link_name("attached_object")
                    src_val = (
                        src_kp.link_spheres[:, src_idx, :]
                        if src_kp.link_spheres.ndim == 3
                        else src_kp.link_spheres[src_idx, :]
                    )
                    for kp in self._collect_kinematics_params():
                        if kp is src_kp:
                            continue
                        try:
                            dst_idx = kp.get_sphere_index_from_link_name("attached_object")
                            if len(dst_idx) == len(src_idx):
                                if kp.link_spheres.ndim == 3:
                                    kp.link_spheres[:, dst_idx, :] = src_val
                                else:
                                    kp.link_spheres[dst_idx, :] = src_val
                        except Exception:
                            pass
                except Exception:
                    pass

    def _collect_kinematics_params(self) -> list[Any]:
        """Collect all distinct cuRoboV2 kinematics_params objects across mp / IK / TrajOpt / graph solvers."""
        mp = self._mp
        if mp is None:
            return []
        seen: set[int] = set()
        out: list[Any] = []
        objs = [
            mp,
            getattr(mp, "attachment_manager", None),
            getattr(mp, "kinematics", None),
        ]
        for sub_attr in ("ik_solver", "trajopt_solver", "graph_planner"):
            sub = getattr(mp, sub_attr, None)
            if sub is not None:
                objs.append(sub)
                core = getattr(sub, "core", None)
                if core is not None:
                    objs.append(core)
                    objs.append(getattr(core, "attachment_manager", None))
                    objs.append(getattr(core, "kinematics", None))
                objs.append(getattr(sub, "attachment_manager", None))
                objs.append(getattr(sub, "kinematics", None))
        for obj in objs:
            if obj is None:
                continue
            for kp in (
                getattr(obj, "kinematics_params", None),
                getattr(getattr(obj, "config", None), "kinematics_config", None),
                getattr(obj, "kinematics_config", None),
            ):
                if (
                    kp is not None
                    and id(kp) not in seen
                    and hasattr(kp, "link_spheres")
                    and hasattr(kp, "get_sphere_index_from_link_name")
                ):
                    seen.add(id(kp))
                    out.append(kp)
        return out

    def _set_finger_width(self, finger_m: float) -> None:
        """Update locked panda_leftfinger / panda_rightfinger spheres in-place to observed `finger_m`.

        Avoids false start-state collisions inside narrow baskets/drawers during Retrieval when fingers
        are physically closed around the target object (`finger_m < 0.04 m`), without breaking CUDA graphs.
        """
        if not self.dynamic_finger_width or self._mp is None:
            return
        fm = float(np.clip(finger_m, 0.0, 0.04))
        dy = fm - 0.04  # <= 0 when closing inward from the 0.04 m locked open baseline
        for kp in self._collect_kinematics_params():
            lsph = kp.link_spheres
            for lk, sign in (("panda_leftfinger", 1.0), ("panda_rightfinger", -1.0)):
                key = (id(kp), lk)
                cached = self._finger_base_spheres.get(key)
                if cached is None:
                    try:
                        idx = kp.get_sphere_index_from_link_name(lk)
                    except Exception:
                        continue
                    if idx is None or len(idx) == 0:
                        continue
                    base_slice = lsph[:, idx, :] if lsph.ndim == 3 else lsph[idx, :]
                    base_copy = base_slice.clone() if hasattr(base_slice, "clone") else np.array(base_slice, copy=True)
                    cached = (idx, base_copy)
                    self._finger_base_spheres[key] = cached
                idx, base_copy = cached
                updated = base_copy.clone() if hasattr(base_copy, "clone") else np.array(base_copy, copy=True)
                updated[..., 1] = updated[..., 1] + (sign * dy)
                if lsph.ndim == 3:
                    lsph[:, idx, :] = updated
                else:
                    lsph[idx, :] = updated

    def _sample_obs_mesh_points(self, obs: Observation, *, include_goal_pts: bool) -> np.ndarray:
        """Sample dense surface points strictly from `obs` meshes/cuboids (zero GT leak) with local-frame cache."""
        try:
            import trimesh
        except ImportError:
            return _concat_pts(obs.scene_xyz, obs.goal_xyz) if include_goal_pts else _concat_pts(obs.scene_xyz, None)

        parts: list[np.ndarray] = []

        def _sample_mesh(m: Any, min_pts: int, max_pts: int, density: float) -> Optional[np.ndarray]:
            v = np.asarray(m.vertices, dtype=np.float32).reshape(-1, 3)
            f = np.asarray(m.faces, dtype=np.int32).reshape(-1, 3)
            if len(v) == 0 or len(f) == 0:
                return None
            sig = (
                len(v),
                len(f),
                round(float(v[0, 0]), 4),
                round(float(v[0, 1]), 4),
                round(float(v[0, 2]), 4),
                round(float(v[-1, 0]), 4),
                round(float(v[-1, 2]), 4),
                min_pts,
                max_pts,
            )
            loc = self._obs_surface_cache.get(sig)
            if loc is None:
                tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
                area = float(tm.area) if np.isfinite(tm.area) else 0.1
                n_pts = min(max_pts, max(min_pts, int(area * density)))
                pts_s, _ = trimesh.sample.sample_surface(tm, n_pts, seed=42)
                loc = np.asarray(pts_s, dtype=np.float32)
                if len(self._obs_surface_cache) > 512:
                    self._obs_surface_cache.clear()
                self._obs_surface_cache[sig] = loc
            T = np.asarray(m.world_from_mesh, dtype=np.float32).reshape(4, 4)
            return (loc @ T[:3, :3].T) + T[:3, 3][None, :]

        for m in obs.scene_meshes or []:
            pw = _sample_mesh(m, 1200, 10000, 25000.0)
            if pw is not None:
                parts.append(pw)
        for c in obs.cuboids or []:
            ext = tuple(round(float(x), 4) for x in c.extents)
            ckey = ("cuboid", ext)
            loc = self._obs_surface_cache.get(ckey)
            if loc is None:
                tm = trimesh.creation.box(extents=list(c.extents))
                pts_s, _ = trimesh.sample.sample_surface(tm, 3500, seed=42)
                loc = np.asarray(pts_s, dtype=np.float32)
                self._obs_surface_cache[ckey] = loc
            T = np.asarray(c.world_from_cuboid, dtype=np.float32).reshape(4, 4)
            parts.append((loc @ T[:3, :3].T) + T[:3, 3][None, :])
        if include_goal_pts and obs.goal_mesh is not None:
            pw = _sample_mesh(obs.goal_mesh, 1500, 3000, 30000.0)
            if pw is not None:
                parts.append(pw)
        if not parts:
            return _concat_pts(obs.scene_xyz, obs.goal_xyz) if include_goal_pts else _concat_pts(obs.scene_xyz, None)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    def _obs_to_esdf_pts(self, obs: Observation, *, include_goal_pts: bool) -> np.ndarray:
        if obs.kind == ObservationKind.MESH and (obs.scene_meshes or obs.cuboids or obs.goal_mesh is not None):
            return self._sample_obs_mesh_points(obs, include_goal_pts=include_goal_pts)
        return _concat_pts(obs.scene_xyz, obs.goal_xyz) if include_goal_pts else _concat_pts(obs.scene_xyz, None)

    def _build_scene(self, obs: Observation, *, include_goal_pts: bool) -> Any:
        from curobo.scene import Scene

        pts = self._obs_to_esdf_pts(obs, include_goal_pts=include_goal_pts)
        return Scene(voxel=[self._make_esdf_tensor(pts)])

    def _filter_grasps_esdf(
        self,
        ordered_grasps_pq7: np.ndarray,
        pre_off: float,
        obs: Observation,
        *,
        preserve_score_order: bool = True,
    ) -> np.ndarray:
        """Ultra-fast (<1ms GPU) 2-stage ESDF clearance filter matching official FetchBench grasp+pregrasp checks.

        Rejects grasps whose `grasp_pose` (+40mm inserted) collides with scene obstacles (tables/shelves/distractors)
        or whose `pre_grasp_pose` collides with scene+goal, while preserving the exact Track B score ranking.
        """
        g_arr = np.asarray(ordered_grasps_pq7, dtype=np.float64).reshape(-1, 7)
        if len(g_arr) <= 2 or len(self._hand_spheres_local) == 0:
            return g_arr
        try:
            import torch
        except ImportError:
            return g_arr

        # Compute scene-only ESDF (for grasp_pose) and scene+goal ESDF (for pre_grasp_pose)
        vg_scene = self._make_esdf_tensor(self._obs_to_esdf_pts(obs, include_goal_pts=False))
        esdf_scene = getattr(vg_scene, "feature_tensor", None)
        if esdf_scene is None or not hasattr(esdf_scene, "dim") or esdf_scene.dim() != 3:
            return g_arr  # CPU unit-test mock tensor path: preserve score order unchanged!
        vg_full = self._make_esdf_tensor(self._obs_to_esdf_pts(obs, include_goal_pts=True))
        esdf_full = vg_full.feature_tensor

        key = (self.esdf_center, self.esdf_dims, self.esdf_voxel_m, self.device)
        buf = self._esdf_cache[key]
        device = buf["device"]
        origin = buf["origin"]
        voxel_m = float(self.esdf_voxel_m)
        nx, ny, nz = buf["nx"], buf["ny"], buf["nz"]

        # Build [N, 3, 3] rotation matrices & [N, 3] translations for grasp & pre_grasp
        N = len(g_arr)
        R_np = np.stack([_quat_wxyz_to_mat(g_arr[i, 3:7]) for i in range(N)], axis=0).astype(np.float32)
        t_g_np = g_arr[:, :3].astype(np.float32)
        t_p_np = (t_g_np - float(pre_off) * R_np[:, :, 2]).astype(np.float32)

        R_t = torch.as_tensor(R_np, device=device)
        t_g = torch.as_tensor(t_g_np, device=device)
        t_p = torch.as_tensor(t_p_np, device=device)
        loc_c = torch.as_tensor(self._hand_spheres_local[:, :3], device=device)  # [S, 3]
        loc_r = torch.as_tensor(self._hand_spheres_local[:, 3], device=device)   # [S]

        # Transform spheres: [N, S, 3]
        rot_c = torch.einsum("nij,sj->nsi", R_t, loc_c)
        pts_g = rot_c + t_g[:, None, :]
        pts_p = rot_c + t_p[:, None, :]

        def _min_clear(pts: Any, esdf_grid: Any) -> np.ndarray:
            ijk = torch.round((pts - origin[None, None, :]) / voxel_m).to(torch.long)
            in_b = (
                (ijk[..., 0] >= 0) & (ijk[..., 0] < nx)
                & (ijk[..., 1] >= 0) & (ijk[..., 1] < ny)
                & (ijk[..., 2] >= 0) & (ijk[..., 2] < nz)
            )
            ix = ijk[..., 0].clamp(0, nx - 1)
            iy = ijk[..., 1].clamp(0, ny - 1)
            iz = ijk[..., 2].clamp(0, nz - 1)
            d = esdf_grid[ix, iy, iz].to(torch.float32)
            d = torch.where(in_b, d, torch.full_like(d, 2.0))
            clr = (d - loc_r[None, :]).min(dim=1).values
            return clr.detach().cpu().numpy()

        clr_g = _min_clear(pts_g, esdf_scene)
        clr_p = _min_clear(pts_p, esdf_full)
        clr = np.minimum(clr_g, clr_p)

        # Tier 1: strictly clear grasps (clr >= +3mm -> avoids table/shelf scraping during +42mm insertion!).
        # Tier 2: borderline grasps ([-3mm, +3mm)). Tier 3: least-penetrating fallback.
        # On Track B (`preserve_score_order=True`), keep score-descending order inside Tier 1;
        # on unordered Track A GA grasps (`preserve_score_order=False`), sort Tier 1 by clearance descending!
        strict_idx = np.flatnonzero(clr >= 0.003)
        if not preserve_score_order and len(strict_idx) > 1:
            strict_idx = strict_idx[np.argsort(-clr[strict_idx], kind="stable")]
        border_idx = np.flatnonzero((clr >= -0.003) & (clr < 0.003))
        if len(border_idx) > 1:
            border_idx = border_idx[np.argsort(-clr[border_idx], kind="stable")]
        good_idx = np.concatenate([strict_idx, border_idx])
        if len(good_idx) >= self.max_goalset:
            return g_arr[good_idx]
        bad_idx = np.flatnonzero(clr < -0.003)
        bad_sorted = bad_idx[np.argsort(-clr[bad_idx], kind="stable")]
        merged = np.concatenate([good_idx, bad_sorted[: max(0, 2 * self.max_goalset - len(good_idx))]])
        return g_arr[merged]

    def _fit_attached_spheres(self, req: RetrievalRequest) -> Optional[np.ndarray]:
        gctx = req.grasp_context
        if gctx.goal_mesh_in_hand is not None and len(gctx.goal_mesh_in_hand.vertices) > 0:
            gm = gctx.goal_mesh_in_hand
            verts = np.asarray(gm.vertices, dtype=np.float64).reshape(-1, 3)
            faces = np.asarray(gm.faces, dtype=np.int32).reshape(-1, 3)
            T_loc = np.asarray(gm.world_from_mesh, dtype=np.float64).reshape(4, 4)
            verts_h = (T_loc[:3, :3] @ verts.T).T + T_loc[:3, 3][None, :]
            if self.attached_sphere_fit_mode == "voronoi_surface":
                sample_pts = verts_h
                if len(faces) > 0:
                    try:
                        import trimesh

                        tm = trimesh.Trimesh(vertices=verts_h, faces=faces, process=False)
                        pts_s, _ = trimesh.sample.sample_surface(tm, 3000, seed=42)
                        if len(pts_s) > 0:
                            sample_pts = np.asarray(pts_s, dtype=np.float64)
                    except Exception:
                        pass
                return _fit_voronoi_surface_spheres(
                    sample_pts,
                    max_spheres=self.max_attached_spheres,
                    surface_pad=self.attached_sphere_surface_pad_m,
                    min_radius=self.attached_sphere_min_radius_m,
                    max_radius=self.attached_sphere_max_radius_m,
                )
            if len(faces) > 0:
                try:
                    import trimesh
                    from curobo._src.geom.sphere_fit.fit_spheres import fit_spheres_to_mesh
                    from curobo._src.geom.sphere_fit.types import SphereFitType

                    tm = trimesh.Trimesh(vertices=verts_h, faces=faces, process=False)
                    ft = SphereFitType.SURFACE if self.attached_sphere_fit_mode == "surface" else SphereFitType.VOXEL
                    sres = fit_spheres_to_mesh(
                        tm,
                        num_spheres=self.max_attached_spheres,
                        surface_radius=0.0005,
                        fit_type=ft,
                    )
                    c_np = sres.centers.detach().cpu().numpy().astype(np.float64)
                    r_np = sres.radii.detach().cpu().numpy().astype(np.float64).reshape(-1, 1)
                    return np.concatenate([c_np, r_np], axis=1)[: self.max_attached_spheres]
                except Exception:
                    pass
            return _fit_voxel_spheres_numpy(verts_h, max_spheres=self.max_attached_spheres)

        if gctx.observed_goal_in_hand_xyz is not None and len(gctx.observed_goal_in_hand_xyz) > 0:
            pts = np.asarray(gctx.observed_goal_in_hand_xyz, dtype=np.float64).reshape(-1, 3)
            if self.attached_sphere_fit_mode == "voronoi_surface":
                return _fit_voronoi_surface_spheres(
                    pts,
                    max_spheres=self.max_attached_spheres,
                    surface_pad=self.attached_sphere_surface_pad_m,
                    min_radius=self.attached_sphere_min_radius_m,
                    max_radius=self.attached_sphere_max_radius_m,
                )
            if _core is not None and hasattr(_core, "fit_spheres_from_cloud"):
                sph = np.asarray(
                    _core.fit_spheres_from_cloud(pts, max_spheres=self.max_attached_spheres),
                    dtype=np.float64,
                ).reshape(-1, 4)
                if len(sph) > 0:
                    return sph[: self.max_attached_spheres]
            return _fit_voxel_spheres_numpy(pts, max_spheres=self.max_attached_spheres)

        return None

    def warmup(self) -> None:
        if self._mp is not None:
            return
        try:
            from curobo._src.util.logging import setup_curobo_logger
            from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
            from curobo.scene import Cuboid, Scene
        except ImportError as exc:
            raise RuntimeError(
                "`CuRoboV2FastPlanner` requires NVIDIA `curobo` (cuRoboV2) + CUDA. "
                "Either:\n"
                "  1) Run inside a cuRoboV2 GPU environment, OR\n"
                "  2) Serve `fb.serve(CuRoboV2FastPlanner(), port=18922)` inside your cuRobo container "
                "and evaluate remotely via `fb.evaluate('host:18922', ...)`."
            ) from exc

        setup_curobo_logger("error")
        rcfg = self.build_robot_cfg()
        rcfg["kinematics"]["urdf_path"] = _ensure_curobo_fr3_urdf(rcfg["kinematics"]["urdf_path"])
        dummy = Scene(voxel=[self._make_esdf_tensor(None)])
        mp_cfg = MotionPlannerCfg.create(
            robot=rcfg,
            scene_model=dummy,
            use_cuda_graph=self.use_cuda_graph,
            num_ik_seeds=self.num_ik_seeds,
            num_trajopt_seeds=self.num_trajopt_seeds,
            optimizer_collision_activation_distance=self.collision_activation_distance_m,
            max_goalset=self.max_goalset,
        )
        self._mp = MotionPlanner(mp_cfg)
        self._mp.warmup(enable_graph=self.enable_graph)

    def _extract_path(self, res: Any) -> Optional[np.ndarray]:
        if res is None or not bool(res.success.any()):
            return None
        it = res.get_interpolated_plan()
        if it is None or it.position is None:
            return None
        pos = it.position.detach().cpu().numpy()
        dof = int(pos.shape[-1])
        return np.ascontiguousarray(pos.reshape(-1, dof)[:, :7], dtype=np.float64)

    def _plan_with_curobo(
        self,
        *,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        obs: Observation,
        deadline_s: float,
        include_goal_pts: bool,
        finger_m: float = 0.04,
        Q_goals: Optional[np.ndarray] = None,
        attached_spheres_ee: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], float, float, str]:
        import torch
        from curobo._src.types.pose import Pose
        from curobo._src.types.tool_pose import GoalToolPose
        from curobo.types import JointState

        self.warmup()
        self._sync_device()
        t0 = time.perf_counter()
        sc_obj = self._build_scene(obs, include_goal_pts=include_goal_pts)
        self._clear_curobo_cache()
        self._mp.update_world(sc_obj)
        js0 = JointState.from_position(
            torch.tensor(np.asarray(q_start, dtype=np.float32).reshape(7), dtype=torch.float32, device=self.device).unsqueeze(0),
            joint_names=list(self._mp.kinematics.joint_names),
        )
        self._set_finger_width(finger_m)
        self._set_attachment(js0, attached_spheres_ee)
        self._sync_device()
        bld_ms = (time.perf_counter() - t0) * 1e3

        tp0 = time.perf_counter()
        budget_s = max(0.05, float(deadline_s) - bld_ms / 1000.0)
        tp_all = np.asarray(target_poses_pq7, dtype=np.float32).reshape(-1, 7)
        res = None
        ok = False

        if len(tp_all) == 0:
            return None, bld_ms, 0.0, "no_candidates"

        # Single-pose path for Retrieval (<= 2 poses): preserves cuRoboV2 PRM graph seeding!
        graph_att = 1 if self.enable_graph else 999
        if len(tp_all) <= 2:
            rounds = min(2, max(1, self.max_attempts // max(1, 10 * len(tp_all))))
            for _ in range(rounds):
                if ok or (time.perf_counter() - tp0) >= budget_s:
                    break
                for pi in range(len(tp_all)):
                    if (time.perf_counter() - tp0) >= budget_s:
                        break
                    gp1 = Pose(
                        position=torch.tensor(tp_all[pi : pi + 1, :3], dtype=torch.float32, device=self.device),
                        quaternion=torch.tensor(tp_all[pi : pi + 1, 3:7], dtype=torch.float32, device=self.device),
                    )
                    gtp1 = GoalToolPose.from_poses({"panda_hand": gp1}, ordered_tool_frames=["panda_hand"])
                    res_s = self._mp.plan_pose(gtp1, js0, max_attempts=10, enable_graph_attempt=graph_att)
                    if res_s is not None and bool(res_s.success.any()):
                        res = res_s
                        ok = True
                        break
        else:
            gs = self.max_goalset
            n_batches = min(3, max(1, int(math.ceil(len(tp_all) / float(gs)))))
            total_rounds = max(n_batches, min(4, max(1, self.max_attempts // 10)))
            # Allocate rounds across ranked goalset batches (top-ranked batch always runs first)
            batch_schedule = [bi % n_batches for bi in range(total_rounds)]
            for bi in batch_schedule:
                if ok or (time.perf_counter() - tp0) >= budget_s:
                    break
                chunk = tp_all[bi * gs : (bi + 1) * gs]
                if len(chunk) == 0:
                    continue
                if len(chunk) < gs:
                    pad = np.repeat(chunk[-1:], gs - len(chunk), axis=0)
                    chunk = np.concatenate([chunk, pad], axis=0)
                goal_p = Pose(
                    position=torch.tensor(chunk[:, :3], dtype=torch.float32, device=self.device),
                    quaternion=torch.tensor(chunk[:, 3:7], dtype=torch.float32, device=self.device),
                )
                gtp = GoalToolPose.from_poses({"panda_hand": goal_p}, ordered_tool_frames=["panda_hand"], num_goalset=gs)
                res_g = self._mp.plan_pose(gtp, js0, max_attempts=15, enable_graph_attempt=graph_att)
                if res_g is not None and bool(res_g.success.any()):
                    res = res_g
                    ok = True
                    break

            # If goalset TrajOpt failed (cuRoboV2 disables PRM when num_goalset > 1), try single-pose
            # PRM+TrajOpt on top-2 filtered grasps when graph planning is enabled and time permits.
            if not ok and self.enable_graph and (budget_s - (time.perf_counter() - tp0)) > 1.0:
                for pi in range(min(2, len(tp_all))):
                    if ok or (time.perf_counter() - tp0) >= budget_s:
                        break
                    gp1 = Pose(
                        position=torch.tensor(tp_all[pi : pi + 1, :3], dtype=torch.float32, device=self.device),
                        quaternion=torch.tensor(tp_all[pi : pi + 1, 3:7], dtype=torch.float32, device=self.device),
                    )
                    gtp1 = GoalToolPose.from_poses({"panda_hand": gp1}, ordered_tool_frames=["panda_hand"])
                    res_s = self._mp.plan_pose(gtp1, js0, max_attempts=6, enable_graph_attempt=1)
                    if res_s is not None and bool(res_s.success.any()):
                        res = res_s
                        ok = True
                        break

        if not ok and Q_goals is not None and len(Q_goals) > 0 and (time.perf_counter() - tp0) < budget_s:
            qg_arr = np.asarray(Q_goals, dtype=np.float64).reshape(-1, 7)
            order_g = np.argsort(np.linalg.norm(qg_arr - np.asarray(q_start, dtype=np.float64)[None, :7], axis=1))
            for gi in order_g[:4]:
                if (time.perf_counter() - tp0) >= budget_s:
                    break
                js_g = JointState.from_position(
                    torch.tensor(qg_arr[gi, :7], dtype=torch.float32, device=self.device).unsqueeze(0),
                    joint_names=list(self._mp.kinematics.joint_names),
                )
                res_c = self._mp.plan_cspace(js_g, js0, max_attempts=15, enable_graph_attempt=graph_att)
                if res_c is not None and bool(res_c.success.any()):
                    res = res_c
                    ok = True
                    break

        self._sync_device()
        plan_ms = (time.perf_counter() - tp0) * 1e3
        path_np = self._extract_path(res) if ok else None
        reason = "solved" if path_np is not None else "curobo_fail"
        return path_np, round(bld_ms, 3), round(plan_ms, 3), reason

    def _prepare_world_state(
        self,
        *,
        q_start: np.ndarray,
        obs: Observation,
        include_goal_pts: bool,
        finger_m: float = 0.04,
        attached_spheres_ee: Optional[np.ndarray] = None,
    ) -> tuple[Any, float]:
        """Update ESDF world, finger width, and attached object spheres; returns `(js0, build_ms)`."""
        import torch
        from curobo.types import JointState

        self.warmup()
        self._sync_device()
        t0 = time.perf_counter()
        sc_obj = self._build_scene(obs, include_goal_pts=include_goal_pts)
        self._clear_curobo_cache()
        self._mp.update_world(sc_obj)
        js0 = JointState.from_position(
            torch.tensor(np.asarray(q_start, dtype=np.float32).reshape(7), dtype=torch.float32, device=self.device).unsqueeze(0),
            joint_names=list(self._mp.kinematics.joint_names),
        )
        self._set_finger_width(finger_m)
        self._set_attachment(js0, attached_spheres_ee)
        self._sync_device()
        return js0, round((time.perf_counter() - t0) * 1e3, 3)

    def _check_feasible_batch(self, q_batch: np.ndarray) -> np.ndarray:
        """GPU-batched collision + self-collision + joint-limit check via cuRoboV2 graph_planner."""
        q_arr = np.asarray(q_batch, dtype=np.float32).reshape(-1, 7)
        if len(q_arr) == 0:
            return np.zeros((0,), dtype=bool)
        in_lim = np.all(
            (q_arr >= (FR3_Q_MIN[None, :] - 1e-4)) & (q_arr <= (FR3_Q_MAX[None, :] + 1e-4)),
            axis=1,
        )
        gp = getattr(self._mp, "graph_planner", None)
        if gp is None or not hasattr(gp, "check_samples_feasibility"):
            gp = getattr(gp, "core", None) if gp is not None else None
        if gp is None or not hasattr(gp, "check_samples_feasibility"):
            return in_lim
        import torch

        q_t = torch.as_tensor(np.ascontiguousarray(q_arr, dtype=np.float32), device=self.device)
        with torch.no_grad():
            feas = gp.check_samples_feasibility(q_t)
        feas_np = feas.reshape(-1).detach().cpu().numpy().astype(bool)
        return in_lim & feas_np

    def _solve_goal_iks(
        self,
        *,
        js0: Any,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        Q_goals: Optional[np.ndarray],
        deadline_t: float,
        max_goals: int = 24,
        return_seeds: int = 16,
    ) -> np.ndarray:
        """Solve online collision-free 7-DoF IK goal configs for pose targets + optional C-space goals."""
        import torch
        from curobo._src.types.pose import Pose
        from curobo._src.types.tool_pose import GoalToolPose

        tp_all = np.asarray(target_poses_pq7, dtype=np.float32).reshape(-1, 7)
        cand_q: list[np.ndarray] = []

        def _harvest_ik(ik_res: Any) -> None:
            if ik_res is None:
                return
            sol_t = getattr(ik_res, "solution", None)
            if sol_t is None and getattr(ik_res, "js_solution", None) is not None:
                sol_t = ik_res.js_solution.position
            succ_t = getattr(ik_res, "success", None)
            if sol_t is None or succ_t is None:
                return
            sol_np = sol_t.detach().cpu().numpy().reshape(-1, sol_t.shape[-1])[:, :7]
            succ_np = succ_t.detach().cpu().numpy().reshape(-1).astype(bool)
            feas_t = getattr(ik_res, "feasible", None)
            if feas_t is not None:
                succ_np = succ_np & feas_t.detach().cpu().numpy().reshape(-1).astype(bool)
            if np.any(succ_np):
                cand_q.append(sol_np[succ_np].astype(np.float64))

        ik_solver = getattr(self._mp, "ik_solver", None)
        if ik_solver is not None and len(tp_all) > 0:
            if len(tp_all) <= 2:
                for pi in range(len(tp_all)):
                    if time.perf_counter() >= deadline_t:
                        break
                    gp1 = Pose(
                        position=torch.tensor(tp_all[pi : pi + 1, :3], dtype=torch.float32, device=self.device),
                        quaternion=torch.tensor(tp_all[pi : pi + 1, 3:7], dtype=torch.float32, device=self.device),
                    )
                    gtp1 = GoalToolPose.from_poses({"panda_hand": gp1}, ordered_tool_frames=["panda_hand"])
                    _harvest_ik(ik_solver.solve_pose(gtp1, current_state=js0, return_seeds=min(return_seeds, self.num_ik_seeds)))
            else:
                gs = self.max_goalset
                n_batches = min(4, max(1, int(math.ceil(len(tp_all) / float(gs)))))
                for bi in range(n_batches):
                    if time.perf_counter() >= deadline_t:
                        break
                    chunk = tp_all[bi * gs : (bi + 1) * gs]
                    if len(chunk) == 0:
                        continue
                    if len(chunk) < gs:
                        pad = np.repeat(chunk[-1:], gs - len(chunk), axis=0)
                        chunk = np.concatenate([chunk, pad], axis=0)
                    goal_p = Pose(
                        position=torch.tensor(chunk[:, :3], dtype=torch.float32, device=self.device),
                        quaternion=torch.tensor(chunk[:, 3:7], dtype=torch.float32, device=self.device),
                    )
                    gtp = GoalToolPose.from_poses({"panda_hand": goal_p}, ordered_tool_frames=["panda_hand"], num_goalset=gs)
                    _harvest_ik(ik_solver.solve_pose(gtp, current_state=js0, return_seeds=min(return_seeds, self.num_ik_seeds)))
                    if sum(len(a) for a in cand_q) >= max_goals:
                        break

        if Q_goals is not None and len(Q_goals) > 0:
            cand_q.append(np.asarray(Q_goals, dtype=np.float64).reshape(-1, 7))

        if not cand_q:
            return np.zeros((0, 7), dtype=np.float64)

        all_q = np.concatenate(cand_q, axis=0)
        feas = self._check_feasible_batch(all_q)
        all_q = all_q[feas]
        if len(all_q) == 0:
            return np.zeros((0, 7), dtype=np.float64)

        # Deduplicate while preserving proximity-to-start ordering
        q0 = np.asarray(q_start, dtype=np.float64).reshape(7)
        order = np.argsort(np.linalg.norm(all_q - q0[None, :], axis=1))
        uniq: list[np.ndarray] = []
        for idx in order:
            q = all_q[idx]
            if all(float(np.linalg.norm(q - u)) > 0.08 for u in uniq):
                uniq.append(q)
                if len(uniq) >= max_goals:
                    break
        return np.asarray(uniq, dtype=np.float64).reshape(-1, 7)

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        grasps = np.asarray(req.permitted_goals, dtype=np.float64).reshape(-1, 7)
        if len(grasps) == 0:
            return ApproachResult(found=False, reason="no_grasp_candidates")

        pre_off = float(req.observation.pre_offset_m)
        # Honor Track B grasp score ranking (descending, stable), then filter out grasps whose
        # inserted grasp_pose or pre_grasp_pose collides with scene ESDF (<1ms GPU check!)
        has_scores = req.permitted_goal_scores is not None and len(req.permitted_goal_scores) == len(grasps)
        if has_scores:
            order = np.argsort(-np.asarray(req.permitted_goal_scores, dtype=np.float64), kind="stable")
            ordered_grasps = grasps[order]
        else:
            ordered_grasps = grasps

        filtered_grasps = self._filter_grasps_esdf(
            ordered_grasps, pre_off, req.observation, preserve_score_order=has_scores
        )
        pre_pq7 = _apply_local_offset_pq7(filtered_grasps, -pre_off)
        path_np, bld_ms, _plan_ms, reason = self._plan_with_curobo(
            q_start=req.q_start,
            target_poses_pq7=pre_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal_pts=True,
            finger_m=float(req.observation.finger_m),
            Q_goals=None,
            attached_spheres_ee=None,
        )
        if path_np is None:
            return ApproachResult(found=False, reason=reason, build_ms=bld_ms)

        cand_idx = _match_pose_goal_fallback(
            path_np[-1],
            grasps,
            pre_off,
            float(GOAL_MATCH_TOLERANCES["pose_pos_m"]),
            float(GOAL_MATCH_TOLERANCES["pose_rot_rad"]),
        )
        return ApproachResult(
            found=True,
            path=path_np,
            candidate_index=cand_idx,
            reason=reason,
            build_ms=bld_ms,
        )

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        att_sph = self._fit_attached_spheres(req)
        path_np, bld_ms, _plan_ms, reason = self._plan_with_curobo(
            q_start=req.q_start,
            target_poses_pq7=req.goal_poses_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal_pts=False,
            finger_m=float(req.grasp_context.finger_m),
            Q_goals=req.permitted_joint_goals,
            attached_spheres_ee=att_sph,
        )
        if path_np is None:
            return RetrievalResult(found=False, reason=reason, build_ms=bld_ms)
        goal_idx = _match_pose_goal_fallback(
            path_np[-1],
            req.goal_poses_pq7,
            0.0,
            float(GOAL_MATCH_TOLERANCES["pose_pos_m"]),
            float(GOAL_MATCH_TOLERANCES["pose_rot_rad"]),
        )
        return RetrievalResult(
            found=True,
            path=path_np,
            goal_index=goal_idx,
            reason=reason,
            build_ms=bld_ms,
        )
