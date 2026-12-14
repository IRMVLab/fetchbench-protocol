"""Locked Track B default motion planner: C++ OMPL `RRTConnect` + exact FCL BVH / 5 mm voxel.

Used automatically by `fb.evaluate(grasp_planner, track="grasp_planning")` when
`motion_planner=None` (or explicitly via `motion_planner="ompl_rrtconnect"` /
`OMPLRRTConnectPlanner()`).

Key guarantees:
  1. Pure open-source C++ OMPL `RRTConnect` (zero proprietary GPU planner dependency).
  2. Exact triangle-mesh collision checking in `mesh` mode against the official FetchBench
     FR3 `collision_cvx/*.obj` meshes via FCL BVH, and 5 mm voxel `cKDTree` + link convex-hull
     half-space checks in `full_pc` / `partial_pc` modes (matching official FetchBench CoRL 2024
     `FetchMeshPyompl.yaml` / `FetchPtdPyompl.yaml`).
  3. Zero GT leakage: consumes strictly `req.observation` and `req.grasp_context` for retrieval
     attachment geometry (`goal_mesh_in_hand` in Mesh mode, `observed_goal_in_hand_xyz` in PC modes).
  4. Respects Track B `req.permitted_goal_scores` ordering so higher-ranked grasp proposals are
     solved first via multi-seed FR3 damped-least-squares IK (or an optional GPU IK helper).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np

from fetchbench_protocol.audit import resolve_robot_collision_meshes
from fetchbench_protocol.constants import (
    CONTACT_POLICY,
    DEFAULT_AUDITOR_MESH_SOURCE,
    FR3_LINK_OBJ_FILES,
    FR3_Q_MAX,
    FR3_Q_MIN,
    GOAL_MATCH_TOLERANCES,
    TRACK_B_DEFAULT_PLANNER,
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


def apply_local_offset_pq7(pq7: np.ndarray, dz: float) -> np.ndarray:
    """Apply local Z-axis translation `dz` to `[N, 7]` `(x, y, z, qw, qx, qy, qz)`."""
    out = np.asarray(pq7, dtype=np.float64).reshape(-1, 7).copy()
    if abs(float(dz)) < 1e-12:
        return out.astype(np.float32)
    for i in range(len(out)):
        R = _quat_wxyz_to_mat(out[i, 3:7])
        out[i, :3] += R[:, 2] * float(dz)
    return out.astype(np.float32)


def concat_pts(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> np.ndarray:
    parts = []
    for arr in (a, b):
        if arr is not None:
            p = np.asarray(arr, dtype=np.float32).reshape(-1, 3)
            if len(p) > 0:
                parts.append(p)
    if not parts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def match_pose_goal_fallback(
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


def fit_voronoi_surface_spheres(
    pts: np.ndarray,
    *,
    max_spheres: int = 200,
    surface_pad: float = 0.001,
    min_radius: float = 0.003,
    max_radius: float = 0.007,
) -> np.ndarray:
    """Fast deterministic FPS + 1-step Lloyd Voronoi surface sphere cover `[K, 4]`."""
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

    diff_fin = p - centers[assign]
    d2_fin = np.einsum("ij,ij->i", diff_fin, diff_fin)
    max_d2 = np.zeros(k, dtype=np.float32)
    np.maximum.at(max_d2, assign, d2_fin)
    radii = np.clip(np.sqrt(max_d2) + float(surface_pad), r_lo, r_hi)

    nonempty = counts > 0
    out_c = centers[nonempty].astype(np.float64)
    out_r = radii[nonempty].astype(np.float64).reshape(-1, 1)
    return np.concatenate([out_c, out_r], axis=1)


def _build_active_self_pairs() -> tuple[tuple[int, int], ...]:
    names = list(FR3_LINK_OBJ_FILES.keys())
    exempt = {
        (min(a, b), max(a, b))
        for a, b in CONTACT_POLICY["approach"]["ignore_self_pairs"]
    }
    pairs: list[tuple[int, int]] = []
    for i in range(0, len(names)):
        for j in range(i + 1, len(names)):
            key = (min(names[i], names[j]), max(names[i], names[j]))
            if key not in exempt:
                pairs.append((i, j))
    return tuple(pairs)


def _build_carried_self_collision_links() -> tuple[int, ...]:
    names = list(FR3_LINK_OBJ_FILES.keys())
    exempt_with_carried: set[str] = set()
    for a, b in CONTACT_POLICY["retrieval"]["ignore_self_pairs"]:
        if a == "carried_object":
            exempt_with_carried.add(b)
        elif b == "carried_object":
            exempt_with_carried.add(a)
    return tuple(i for i, n in enumerate(names) if n not in exempt_with_carried)


_SELF_COLLISION_PAIRS = _build_active_self_pairs()
_CARRIED_SELF_COLLISION_LINKS = _build_carried_self_collision_links()

_DEFAULT_IK_SEEDS = (
    np.array([0.0, -0.45, 0.0, -2.05, 0.0, 1.60, 0.785], dtype=np.float64),
    np.array([0.8, -0.35, -0.4, -1.90, 0.2, 1.75, 0.40], dtype=np.float64),
    np.array([-0.8, -0.35, 0.4, -1.90, -0.2, 1.75, 1.15], dtype=np.float64),
    np.array([2.2, -0.40, 0.0, -1.90, 0.0, 1.60, 0.785], dtype=np.float64),
    np.array([-2.2, -0.40, 0.0, -1.90, 0.0, 1.60, 0.785], dtype=np.float64),
)


def _mesh_to_fcl_bvh(fcl_mod: Any, verts: np.ndarray, faces: np.ndarray) -> Any:
    bvh = fcl_mod.BVHModel()
    v = np.ascontiguousarray(verts, dtype=np.float64).reshape(-1, 3)
    f = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    bvh.beginModel(len(v), len(f))
    bvh.addSubModel(v, f)
    bvh.endModel()
    return bvh


def _load_obj_convex_pieces(
    trimesh_mod: Any,
    obj_path: str | Path,
) -> tuple[np.ndarray, float, list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]]:
    """Parse multi-part OBJ (`o piece_XX`) into per-piece convex half-space checkers (preserving concavity!)."""
    raw = Path(obj_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    verts: list[list[float]] = []
    groups: list[list[list[int]]] = []
    cur_faces: list[list[int]] = []
    for ln in raw:
        if ln.startswith("v "):
            toks = ln.split()
            verts.append([float(toks[1]), float(toks[2]), float(toks[3])])
        elif ln.startswith(("o ", "g ")):
            if cur_faces:
                groups.append(cur_faces)
                cur_faces = []
        elif ln.startswith("f "):
            idxs = [int(t.split("/")[0]) - 1 for t in ln.split()[1:]]
            for k in range(1, len(idxs) - 1):
                cur_faces.append([idxs[0], idxs[k], idxs[k + 1]])
    if cur_faces:
        groups.append(cur_faces)
    V = np.asarray(verts, dtype=np.float64)
    c_link = V.mean(axis=0)
    r_link = float(np.linalg.norm(V - c_link[None, :], axis=1).max())

    pieces: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]] = []
    for gf in groups:
        pm = trimesh_mod.Trimesh(vertices=V, faces=np.asarray(gf, dtype=np.int32), process=True)
        if len(pm.vertices) < 4 or len(pm.faces) < 4:
            continue
        ch = pm.convex_hull
        pv = np.asarray(ch.vertices, dtype=np.float64)
        pc = pv.mean(axis=0)
        pr = float(np.linalg.norm(pv - pc[None, :], axis=1).max())
        # Deduplicate near-coplanar face normals for fast vectorized half-space checks
        raw_n = np.asarray(ch.face_normals, dtype=np.float64)
        uniq_n: list[np.ndarray] = []
        uniq_d: list[float] = []
        seen: set[tuple[float, float, float]] = set()
        for n in raw_n:
            nrm = float(np.linalg.norm(n))
            if nrm < 1e-9:
                continue
            nu = n / nrm
            key = (round(float(nu[0]), 3), round(float(nu[1]), 3), round(float(nu[2]), 3))
            if key not in seen:
                seen.add(key)
                uniq_n.append(nu)
                uniq_d.append(float(np.max(pv @ nu)))
        if uniq_n:
            pieces.append((pc, pr, np.asarray(uniq_n, dtype=np.float64), np.asarray(uniq_d, dtype=np.float64)))
    return c_link, r_link, pieces


def _densify_polyline(path: np.ndarray, max_step_rad: float = 0.025) -> np.ndarray:
    p = np.asarray(path, dtype=np.float64).reshape(-1, 7)
    if len(p) <= 1:
        return p
    out: list[np.ndarray] = [p[0]]
    for i in range(len(p) - 1):
        d = float(np.linalg.norm(p[i + 1] - p[i]))
        n = max(1, int(math.ceil(d / max(1e-4, float(max_step_rad)))))
        for k in range(1, n + 1):
            out.append(p[i] + (k / float(n)) * (p[i + 1] - p[i]))
    return np.ascontiguousarray(np.asarray(out, dtype=np.float64), dtype=np.float64)


class OMPLRRTConnectPlanner(Planner):
    """Locked Track B default planner (`ompl_rrtconnect`): C++ OMPL + exact FCL (Mesh) / 5 mm voxel (PC)."""

    def __init__(
        self,
        *,
        robot_description_dir: Optional[Path | str] = None,
        mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
        planner_name: str = str(TRACK_B_DEFAULT_PLANNER["ompl_planner"]),
        range_rad: float = float(TRACK_B_DEFAULT_PLANNER["range_rad"]),
        check_step_rad: float = float(TRACK_B_DEFAULT_PLANNER["check_step_rad"]),
        voxel_size_m: float = float(TRACK_B_DEFAULT_PLANNER["voxel_size_m"]),
        per_goal_timeout_s: float = float(TRACK_B_DEFAULT_PLANNER["per_goal_timeout_s"]),
        max_valid_goals: int = int(TRACK_B_DEFAULT_PLANNER["max_valid_goals"]),
        shortcut_budget_s: float = float(TRACK_B_DEFAULT_PLANNER["shortcut_budget_s"]),
        ik_helper: Optional[Any] = None,
    ) -> None:
        self.robot_description_dir = Path(robot_description_dir).resolve() if robot_description_dir is not None else None
        self.mesh_source = str(mesh_source)
        self.ompl_planner_name = str(planner_name)
        self.range_rad = float(range_rad)
        self.check_step_rad = float(check_step_rad)
        self.voxel_size_m = float(voxel_size_m)
        self.per_goal_timeout_s = float(per_goal_timeout_s)
        self.max_valid_goals = int(max_valid_goals)
        self.shortcut_budget_s = float(shortcut_budget_s)
        self._ik_helper = ik_helper
        self._initialized = False

        self._fcl: Any = None
        self._link_fcl_objs: list[tuple[int, Any]] = []
        self._all_link_fcl_by_idx: dict[int, Any] = {}
        self._body_checkers: list[tuple[int, np.ndarray, float, list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]]] = []
        self._fcl_req: Any = None
        self._ompl_space: Any = None
        self._ompl_si: Any = None
        self._ompl_st: Any = None
        self._ompl_gl: Any = None
        self._ompl_pdef: Any = None
        self._ompl_planner: Any = None
        self._ompl_valid_fn: Any = None
        self._ompl_dispatch: Any = None

    def identity(self) -> dict[str, Any]:
        pid = f"ompl_{self.ompl_planner_name.lower()}"
        return {
            "name": pid,
            "planner_id": pid,
            "ompl_planner": self.ompl_planner_name,
            "range_rad": self.range_rad,
            "check_step_rad": self.check_step_rad,
            "voxel_size_m": self.voxel_size_m,
            "per_goal_timeout_s": self.per_goal_timeout_s,
            "max_valid_goals": self.max_valid_goals,
            "shortcut_budget_s": self.shortcut_budget_s,
            "collision_backend": "fcl_exact_mesh_and_5mm_voxel",
            "robot_mesh_source": self.mesh_source,
            "ik_backend": "custom_ik_helper" if self._ik_helper is not None else "fr3_dls_ik",
        }

    def warmup(self) -> None:
        if self._initialized:
            return
        try:
            import fcl
            from ompl import base as ob, geometric as og, util as ou
            import trimesh
        except ImportError as exc:
            raise ImportError(
                "Track B default planner `ompl_rrtconnect` requires `ompl`, `python-fcl`, `trimesh`, and `scipy`.\n"
                "Install them via:\n"
                '  1) pip install "fetchbench-protocol[ompl]"\n'
                "  2) Or serve `fb.serve(fb.OMPLRRTConnectPlanner(robot_description_dir=...), port=18931)` inside "
                "an OMPL container and pass `motion_planner='127.0.0.1:18931'`."
            ) from exc

        self._fcl = fcl
        self._fcl_req = fcl.CollisionRequest()

        link_paths: Optional[dict[str, str]] = None
        if self.robot_description_dir is not None:
            try:
                link_paths = resolve_robot_collision_meshes(self.robot_description_dir, mesh_source=self.mesh_source)
            except FileNotFoundError:
                link_paths = None
        if link_paths is None and self.mesh_source == "fetchbench_collision_coacd":
            link_paths = resolve_robot_collision_meshes(None, mesh_source=self.mesh_source)
        if link_paths is None:
            from fetchbench_protocol.runtime.orchestrator import _get_synthetic_fr3_meshes

            link_paths = _get_synthetic_fr3_meshes()

        ordered_names = list(FR3_LINK_OBJ_FILES.keys())
        self._link_fcl_objs = []
        self._all_link_fcl_by_idx = {}
        self._body_checkers = []
        for bidx, lname in enumerate(ordered_names):
            m = trimesh.load(link_paths[lname], force="mesh")
            if isinstance(m, trimesh.Scene):
                m = trimesh.util.concatenate(tuple(m.geometry.values()))
            co = fcl.CollisionObject(_mesh_to_fcl_bvh(fcl, m.vertices, m.faces))
            self._all_link_fcl_by_idx[bidx] = co
            if bidx != 0:  # link0 sits on the table pedestal
                self._link_fcl_objs.append((bidx, co))
                c_loc, r_loc, pieces = _load_obj_convex_pieces(trimesh, link_paths[lname])
                self._body_checkers.append((bidx, c_loc, r_loc, pieces))

        # Persistent single OMPL instance (avoids nanobind GC refcount corruption across calls)
        ou.setLogLevel(ou.LOG_ERROR)
        sp = ob.RealVectorStateSpace(7)
        bnds = ob.RealVectorBounds(7)
        for i in range(7):
            bnds.setLow(i, float(FR3_Q_MIN[i]))
            bnds.setHigh(i, float(FR3_Q_MAX[i]))
        sp.setBounds(bnds)
        si = ob.SpaceInformation(sp)
        self._ompl_valid_fn = lambda _q: True

        def _dispatch_valid(state: Any) -> bool:
            return bool(self._ompl_valid_fn(np.array([state[i] for i in range(7)], dtype=np.float64)))

        self._ompl_dispatch = _dispatch_valid
        si.setStateValidityChecker(self._ompl_dispatch)
        si.setStateValidityCheckingResolution(self.check_step_rad / max(float(sp.getMaximumExtent()), 1e-6))
        si.setup()

        planner_cls = getattr(og, self.ompl_planner_name, None)
        if planner_cls is None:
            raise ValueError(f"Unknown ompl.geometric planner: {self.ompl_planner_name!r}")
        pdef = ob.ProblemDefinition(si)
        planner = planner_cls(si)
        if hasattr(planner, "setRange"):
            planner.setRange(self.range_rad)
        planner.setProblemDefinition(pdef)
        planner.setup()

        self._ompl_space = sp
        self._ompl_si = si
        self._ompl_st = sp.allocState()
        self._ompl_gl = sp.allocState()
        self._ompl_pdef = pdef
        self._ompl_planner = planner

        if self._ik_helper is not None and hasattr(self._ik_helper, "warmup"):
            self._ik_helper.warmup()

        self._initialized = True

    def _build_fcl_scene(self, obs: Observation, *, include_goal_mesh: bool) -> tuple[Any, list[Any]]:
        fcl = self._fcl
        mgr = fcl.DynamicAABBTreeCollisionManager()
        objs: list[Any] = []
        for m in obs.scene_meshes or []:
            if len(m.vertices) == 0 or len(m.faces) == 0:
                continue
            bvh = _mesh_to_fcl_bvh(fcl, m.vertices, m.faces)
            T = np.asarray(m.world_from_mesh, dtype=np.float64).reshape(4, 4)
            co = fcl.CollisionObject(bvh, fcl.Transform(T[:3, :3], T[:3, 3]))
            objs.append(co)
        for c in obs.cuboids or []:
            ex, ey, ez = [float(x) for x in c.extents]
            box = fcl.Box(ex, ey, ez)
            T = np.asarray(c.world_from_cuboid, dtype=np.float64).reshape(4, 4)
            co = fcl.CollisionObject(box, fcl.Transform(T[:3, :3], T[:3, 3]))
            objs.append(co)
        if include_goal_mesh and obs.goal_mesh is not None and len(obs.goal_mesh.vertices) > 0:
            gm = obs.goal_mesh
            bvh = _mesh_to_fcl_bvh(fcl, gm.vertices, gm.faces)
            T = np.asarray(gm.world_from_mesh, dtype=np.float64).reshape(4, 4)
            objs.append(fcl.CollisionObject(bvh, fcl.Transform(T[:3, :3], T[:3, 3])))
        if objs:
            mgr.registerObjects(objs)
            mgr.setup()
        return mgr, objs

    def _solve_ik_candidates(
        self,
        *,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        obs: Observation,
        include_goal_pts: bool,
        finger_m: float,
        Q_goals: Optional[np.ndarray],
        deadline_t: float,
        attached_spheres_ee: Optional[np.ndarray] = None,
        valid_fn: Optional[Any] = None,
    ) -> np.ndarray:
        from fetchbench_protocol.runtime.orchestrator import _pq7_to_T, _solve_fr3_dls_ik

        cands: list[np.ndarray] = []
        fallback_cands: list[np.ndarray] = []
        tp_all = np.asarray(target_poses_pq7, dtype=np.float64).reshape(-1, 7)

        if self._ik_helper is not None and len(tp_all) > 0:
            js0, _ = self._ik_helper._prepare_world_state(
                q_start=q_start,
                obs=obs,
                include_goal_pts=include_goal_pts,
                finger_m=finger_m,
                attached_spheres_ee=attached_spheres_ee,
            )
            q_ik = self._ik_helper._solve_goal_iks(
                js0=js0,
                q_start=q_start,
                target_poses_pq7=tp_all,
                Q_goals=Q_goals,
                deadline_t=min(deadline_t, time.perf_counter() + 3.0),
                max_goals=48,
                return_seeds=16,
            )
            if len(q_ik) > 0:
                cands.append(q_ik)
        else:
            seeds = (np.asarray(q_start, dtype=np.float64).reshape(7),) + _DEFAULT_IK_SEEDS
            ik_deadline = min(deadline_t, time.perf_counter() + 4.0)
            target_valid = max(12, self.max_valid_goals * 2)
            for i in range(min(48, len(tp_all))):
                if time.perf_counter() >= ik_deadline:
                    break
                if valid_fn is not None and len(cands) >= target_valid and i >= 12:
                    break
                T_goal = _pq7_to_T(tp_all[i], 0.0)
                for seed in seeds:
                    if time.perf_counter() >= ik_deadline:
                        break
                    q_sol = _solve_fr3_dls_ik(T_goal, seed)
                    if q_sol is None:
                        continue
                    if valid_fn is None or valid_fn(q_sol):
                        cands.append(q_sol.reshape(1, 7))
                        break
                    fallback_cands.append(q_sol.reshape(1, 7))

        if Q_goals is not None and len(Q_goals) > 0:
            cands.append(np.asarray(Q_goals, dtype=np.float64).reshape(-1, 7))
        if not cands:
            cands = fallback_cands
        if not cands:
            return np.zeros((0, 7), dtype=np.float64)
        return np.concatenate(cands, axis=0)

    def _plan_ompl(
        self,
        *,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        obs: Observation,
        deadline_s: float,
        include_goal: bool,
        finger_m: float,
        Q_goals: Optional[np.ndarray] = None,
        goal_mesh_in_hand: Any = None,
        goal_xyz_in_hand: Optional[np.ndarray] = None,
        attached_spheres_ee: Optional[np.ndarray] = None,
        hand_pose_post: Optional[np.ndarray] = None,
        attach_z_offset_m: float = 0.0,
    ) -> tuple[Optional[np.ndarray], float, float, str]:
        from scipy.spatial import cKDTree
        import trimesh

        self.warmup()
        t0 = time.perf_counter()
        use_fcl_mesh = obs.kind == ObservationKind.MESH and bool(obs.scene_meshes or obs.cuboids)
        mgr = None
        _fcl_keep: list[Any] = []
        tree = None
        centers = np.zeros((0, 3), dtype=np.float64)

        if use_fcl_mesh:
            mgr, _fcl_keep = self._build_fcl_scene(obs, include_goal_mesh=include_goal)
        else:
            obs_pts = concat_pts(obs.scene_xyz, obs.goal_xyz if include_goal else None)
            if len(obs_pts) > 0:
                vs = self.voxel_size_m
                keys = np.floor(obs_pts.astype(np.float64) / vs).astype(np.int64)
                centers = (np.unique(keys, axis=0).astype(np.float64) + 0.5) * vs
                tree = cKDTree(centers) if len(centers) > 0 else None

        # Carried object geometry in panda_hand frame (strictly from grasp_context -> zero GT leak).
        # The backend bakes the official +attach_z_offset_m world-Z lift into the q_post hand frame;
        # undo that q_post hand-frame shift when hand_pose_post is provided and apply world-Z lift
        # strictly ONCE per query state so collision geometry matches ExactMeshAuditor at all wrist
        # orientations (fixes both double +2.5 mm Z-lift and wrist-rotation drift).
        z_lift = float(attach_z_offset_m)
        baked_shift_hand = np.zeros(3, dtype=np.float64)
        world_z_lift = 0.0
        if hand_pose_post is not None and abs(z_lift) > 0.0:
            R_post = np.asarray(hand_pose_post, dtype=np.float64).reshape(4, 4)[:3, :3]
            baked_shift_hand = R_post.T @ np.array([0.0, 0.0, z_lift], dtype=np.float64)
            world_z_lift = z_lift

        goal_fcl_obj = None
        goal_self_fcl_obj = None
        goal_checker = None
        goal_tf_ee = np.eye(4, dtype=np.float64)
        if goal_mesh_in_hand is not None and len(goal_mesh_in_hand.vertices) > 0:
            gm = goal_mesh_in_hand
            verts = np.asarray(gm.vertices, dtype=np.float64).reshape(-1, 3)
            faces = np.asarray(gm.faces, dtype=np.int32).reshape(-1, 3)
            goal_tf_ee = np.asarray(gm.world_from_mesh, dtype=np.float64).reshape(4, 4).copy()
            goal_tf_ee[:3, 3] -= baked_shift_hand
            if len(faces) > 0:
                goal_self_fcl_obj = self._fcl.CollisionObject(_mesh_to_fcl_bvh(self._fcl, verts, faces))
                if use_fcl_mesh:
                    goal_fcl_obj = goal_self_fcl_obj
            if len(verts) >= 4:
                gch = trimesh.Trimesh(vertices=verts, faces=faces if len(faces) > 0 else None, process=False).convex_hull
                gv = np.asarray(gch.vertices, dtype=np.float64)
                gc = gv.mean(axis=0)
                gr = float(np.linalg.norm(gv - gc[None, :], axis=1).max())
                gfn = np.asarray(gch.face_normals, dtype=np.float64)
                gfd = np.einsum("ij,ij->i", gfn, np.asarray(gch.triangles_center, dtype=np.float64))
                goal_checker = (gc, gr, gfn, gfd)
                if goal_self_fcl_obj is None and len(gch.faces) > 0:
                    goal_self_fcl_obj = self._fcl.CollisionObject(
                        _mesh_to_fcl_bvh(self._fcl, np.asarray(gch.vertices, dtype=np.float64), np.asarray(gch.faces, dtype=np.int32))
                    )
        elif goal_xyz_in_hand is not None and len(goal_xyz_in_hand) >= 4:
            pts_h = np.asarray(goal_xyz_in_hand, dtype=np.float64).reshape(-1, 3) - baked_shift_hand[None, :]
            gch = trimesh.Trimesh(vertices=pts_h, process=False).convex_hull
            gv = np.asarray(gch.vertices, dtype=np.float64)
            gc = gv.mean(axis=0)
            gr = float(np.linalg.norm(gv - gc[None, :], axis=1).max())
            gfn = np.asarray(gch.face_normals, dtype=np.float64)
            gfd = np.einsum("ij,ij->i", gfn, np.asarray(gch.triangles_center, dtype=np.float64))
            goal_checker = (gc, gr, gfn, gfd)
            goal_tf_ee = np.eye(4, dtype=np.float64)
            if len(gch.faces) > 0:
                goal_self_fcl_obj = self._fcl.CollisionObject(
                    _mesh_to_fcl_bvh(self._fcl, np.asarray(gch.vertices, dtype=np.float64), np.asarray(gch.faces, dtype=np.int32))
                )

        bld_ms = (time.perf_counter() - t0) * 1e3

        fcl = self._fcl
        fcl_req = self._fcl_req
        half_vox = 0.5 * self.voxel_size_m
        f_arr = np.array([[float(finger_m), float(finger_m)]], dtype=np.float64)
        hand_bidx = 8  # panda_hand in _core.MOVING_BODY_NAMES

        def _is_valid(q7: np.ndarray) -> bool:
            if np.any(q7 < FR3_Q_MIN) or np.any(q7 > FR3_Q_MAX):
                return False
            T_all = _core.fk_batch(q7.reshape(1, 7), f_arr)[0]  # [11, 4, 4]
            for bi, co in self._all_link_fcl_by_idx.items():
                co.setTransform(fcl.Transform(T_all[bi, :3, :3], T_all[bi, :3, 3]))
            for ia, ib in _SELF_COLLISION_PAIRS:
                if fcl.collide(self._all_link_fcl_by_idx[ia], self._all_link_fcl_by_idx[ib], fcl_req, fcl.CollisionResult()) > 0:
                    return False

            T_g: Optional[np.ndarray] = None
            if goal_self_fcl_obj is not None or goal_checker is not None:
                T_g = (T_all[hand_bidx] @ goal_tf_ee).copy()
                if world_z_lift != 0.0:
                    T_g[2, 3] += world_z_lift
                if goal_self_fcl_obj is not None:
                    goal_self_fcl_obj.setTransform(fcl.Transform(T_g[:3, :3], T_g[:3, 3]))
                    for bi in _CARRIED_SELF_COLLISION_LINKS:
                        if fcl.collide(goal_self_fcl_obj, self._all_link_fcl_by_idx[bi], fcl_req, fcl.CollisionResult()) > 0:
                            return False

            if mgr is not None:
                for _bi, co in self._link_fcl_objs:
                    cdata = fcl.CollisionData(request=fcl_req)
                    mgr.collide(co, cdata, fcl.defaultCollisionCallback)
                    if cdata.result.is_collision:
                        return False
                if goal_fcl_obj is not None:
                    cdata = fcl.CollisionData(request=fcl_req)
                    mgr.collide(goal_fcl_obj, cdata, fcl.defaultCollisionCallback)
                    if cdata.result.is_collision:
                        return False
                return True

            if tree is None:
                return True
            for bidx, c_loc, rad, pieces in self._body_checkers:
                R_b = T_all[bidx, :3, :3]
                t_b = T_all[bidx, :3, 3]
                cw = R_b @ c_loc + t_b
                idxs = tree.query_ball_point(cw, rad + half_vox + 0.0005)
                if not idxs:
                    continue
                p_loc = (centers[idxs] - t_b[None, :]) @ R_b
                for pc, pr, fn, fd in pieces:
                    d2 = np.sum((p_loc - pc[None, :]) ** 2, axis=1)
                    sub = p_loc[d2 <= (pr + half_vox + 0.0005) ** 2]
                    if len(sub) == 0:
                        continue
                    sd = np.max(sub @ fn.T - fd[None, :], axis=1)
                    if float(np.min(sd)) <= half_vox:
                        return False
            if goal_checker is not None and T_g is not None:
                gc, gr, gfn, gfd = goal_checker
                gw = T_g[:3, :3] @ gc + T_g[:3, 3]
                idxs = tree.query_ball_point(gw, gr + half_vox + 0.0005)
                if idxs:
                    p_loc = (centers[idxs] - T_g[:3, 3][None, :]) @ T_g[:3, :3]
                    sd = np.max(p_loc @ gfn.T - gfd[None, :], axis=1)
                    if float(np.min(sd)) <= half_vox:
                        return False
            return True

        tp0 = time.perf_counter()
        deadline_t = tp0 + max(0.05, float(deadline_s) - bld_ms / 1000.0)
        q0 = np.asarray(q_start, dtype=np.float64).reshape(7)
        if not _is_valid(q0):
            return None, round(bld_ms, 3), 0.0, "ompl_start_invalid"

        t_ik0 = time.perf_counter()
        Q_cands = self._solve_ik_candidates(
            q_start=q_start,
            target_poses_pq7=target_poses_pq7,
            obs=obs,
            include_goal_pts=include_goal,
            finger_m=finger_m,
            Q_goals=Q_goals,
            deadline_t=deadline_t,
            attached_spheres_ee=attached_spheres_ee,
            valid_fn=_is_valid,
        )
        ik_ms = (time.perf_counter() - t_ik0) * 1e3
        if len(Q_cands) == 0:
            return None, round(bld_ms, 3), round(ik_ms, 3), "ompl_no_ik"

        order_g = np.argsort(np.linalg.norm(Q_cands - q0[None, :], axis=1))
        valid_g: list[np.ndarray] = []
        for gi in order_g:
            if time.perf_counter() >= deadline_t:
                break
            qg = Q_cands[int(gi)]
            if valid_g and min(float(np.linalg.norm(qg - u)) for u in valid_g) < 0.35:
                continue
            if _is_valid(qg):
                valid_g.append(qg)
                if len(valid_g) >= self.max_valid_goals:
                    break
        if not valid_g:
            return None, round(bld_ms, 3), round(ik_ms, 3), "ompl_endpoint_invalid"

        self._ompl_valid_fn = _is_valid
        path_np: Optional[np.ndarray] = None
        for g_cand in valid_g:
            rem = deadline_t - time.perf_counter()
            if rem <= 0.05:
                break
            self._ompl_planner.clear()
            self._ompl_pdef.clearStartStates()
            self._ompl_pdef.clearGoal()
            self._ompl_pdef.clearSolutionPaths()
            for i in range(7):
                self._ompl_st[i] = float(q0[i])
                self._ompl_gl[i] = float(g_cand[i])
            self._ompl_pdef.setStartAndGoalStates(self._ompl_st, self._ompl_gl)
            solved = self._ompl_planner.solve(min(rem, self.per_goal_timeout_s))
            if solved and self._ompl_pdef.hasExactSolution():
                sol = self._ompl_pdef.getSolutionPath()
                arr = np.array([[s[i] for i in range(7)] for s in sol.getStates()], dtype=np.float64)
                if len(arr) >= 2:
                    pts_s = [arr[i].copy() for i in range(len(arr))]

                    def _edge_ok(qa: np.ndarray, qb: np.ndarray) -> bool:
                        n_sub = max(1, int(math.ceil(float(np.linalg.norm(qb - qa)) / self.check_step_rad)))
                        for k in range(1, n_sub):
                            if not _is_valid(qa + (k / float(n_sub)) * (qb - qa)):
                                return False
                        return True

                    t_sc0 = time.perf_counter()
                    i_idx = 0
                    while i_idx + 2 < len(pts_s) and (time.perf_counter() - t_sc0) < self.shortcut_budget_s:
                        j_idx = len(pts_s) - 1
                        while j_idx > i_idx + 1 and (time.perf_counter() - t_sc0) < self.shortcut_budget_s:
                            if _edge_ok(pts_s[i_idx], pts_s[j_idx]):
                                del pts_s[i_idx + 1 : j_idx]
                                break
                            j_idx -= 1
                        i_idx += 1
                    path_np = _densify_polyline(np.asarray(pts_s, dtype=np.float64), max_step_rad=min(0.015, self.check_step_rad))
                    break

        return path_np, round(bld_ms, 3), round(ik_ms, 3), ("solved" if path_np is not None else "ompl_timeout")

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        grasps = np.asarray(req.permitted_goals, dtype=np.float64).reshape(-1, 7)
        if len(grasps) == 0:
            return ApproachResult(found=False, reason="no_grasp_candidates")
        pre_off = float(req.observation.pre_offset_m)
        has_scores = req.permitted_goal_scores is not None and len(req.permitted_goal_scores) == len(grasps)
        if has_scores:
            order = np.argsort(-np.asarray(req.permitted_goal_scores, dtype=np.float64), kind="stable")
            ordered = grasps[order]
        else:
            ordered = grasps
        if self._ik_helper is not None and hasattr(self._ik_helper, "_filter_grasps_esdf"):
            ordered = self._ik_helper._filter_grasps_esdf(
                ordered, pre_off, req.observation, preserve_score_order=has_scores
            )
        pre_pq7 = apply_local_offset_pq7(ordered, -pre_off)
        path_np, bld_ms, ik_ms, reason = self._plan_ompl(
            q_start=req.q_start,
            target_poses_pq7=pre_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal=True,
            finger_m=float(req.observation.finger_m),
            Q_goals=None,
        )
        if path_np is None:
            return ApproachResult(found=False, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)
        cand_idx = match_pose_goal_fallback(
            path_np[-1],
            grasps,
            pre_off,
            float(GOAL_MATCH_TOLERANCES["pose_pos_m"]),
            float(GOAL_MATCH_TOLERANCES["pose_rot_rad"]),
        )
        return ApproachResult(found=True, path=path_np, candidate_index=cand_idx, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        att_sph = self._ik_helper._fit_attached_spheres(req) if (self._ik_helper is not None and hasattr(self._ik_helper, "_fit_attached_spheres")) else None
        path_np, bld_ms, ik_ms, reason = self._plan_ompl(
            q_start=req.q_start,
            target_poses_pq7=req.goal_poses_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal=False,
            finger_m=float(req.grasp_context.finger_m),
            Q_goals=req.permitted_joint_goals,
            goal_mesh_in_hand=req.grasp_context.goal_mesh_in_hand,
            goal_xyz_in_hand=req.grasp_context.observed_goal_in_hand_xyz,
            attached_spheres_ee=att_sph,
            hand_pose_post=req.grasp_context.hand_pose_4x4,
            attach_z_offset_m=float(req.grasp_context.attach_z_offset_m),
        )
        if path_np is None:
            return RetrievalResult(found=False, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)
        goal_idx = match_pose_goal_fallback(
            path_np[-1],
            req.goal_poses_pq7,
            0.0,
            float(GOAL_MATCH_TOLERANCES["pose_pos_m"]),
            float(GOAL_MATCH_TOLERANCES["pose_rot_rad"]),
        )
        return RetrievalResult(found=True, path=path_np, goal_index=goal_idx, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)
