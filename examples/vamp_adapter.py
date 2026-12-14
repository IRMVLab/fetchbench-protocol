#!/usr/bin/env python3
"""KavrakiLab VAMP (SIMD + CAPT) Reference Adapter for FetchBench++ v2.0 (Track A: Motion Planning).

Reference VAMP baseline (`vamp.panda.rrtc` + `vamp.panda.simplify`
+ `vamp.filter_pointcloud` + `vamp.Attachment` with exact `-0.105 m` EEFK-to-panda_hand offset and
honest FR3-vs-Panda Joint-6 limit checking).

Usage:
    # Direct evaluation:
    python3 examples/vamp_adapter.py --observation mesh --assets-root /path/to/assets --robot-dir /path/to/franka_description
    # Or isolated RPC server:
    python3 examples/vamp_adapter.py --serve --port 18932
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np

import fetchbench_protocol as fb
from fetchbench_protocol.constants import GOAL_MATCH_TOLERANCES
from fetchbench_protocol.planners import (
    apply_local_offset_pq7 as _apply_local_offset_pq7,
    concat_pts as _concat_pts,
    fit_voronoi_surface_spheres as _fit_voronoi_surface_spheres,
    match_pose_goal_fallback as _match_pose_goal_fallback,
)
from fetchbench_protocol.runtime.orchestrator import _pq7_to_T, _solve_fr3_dls_ik
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    Observation,
    ObservationKind,
    RetrievalRequest,
    RetrievalResult,
)

# Official VAMP Franka Panda joint limits (note: Panda j6 max = 3.7525 rad vs FR3 4.5169 rad)
PANDA_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
PANDA_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)

# Diverse multi-seed CPU IK seeds (matching OMPLRRTConnectPlanner; all strictly inside Panda limits)
_DEFAULT_IK_SEEDS = (
    np.array([0.0, -0.45, 0.0, -2.05, 0.0, 1.60, 0.785], dtype=np.float64),
    np.array([0.8, -0.35, -0.4, -1.90, 0.2, 1.75, 0.40], dtype=np.float64),
    np.array([-0.8, -0.35, 0.4, -1.90, -0.2, 1.75, 1.15], dtype=np.float64),
    np.array([2.2, -0.40, 0.0, -1.90, 0.0, 1.60, 0.785], dtype=np.float64),
    np.array([-2.2, -0.40, 0.0, -1.90, 0.0, 1.60, 0.785], dtype=np.float64),
)


def _densify_polyline(path: np.ndarray, max_step_rad: float = 0.015) -> np.ndarray:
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


class VAMPPlannerAdapter(fb.Planner):
    """Thin adapter wrapping KavrakiLab VAMP SIMD + CAPT (`vamp.panda.rrtc` + `vamp.Attachment`)."""

    def __init__(
        self,
        *,
        max_iterations: int = 500000,
        point_radius_m: float = 0.005,
        filter_voxel_m: float = 0.010,
        seed: int = 0,
        ik_helper: Optional[Any] = None,
        use_curobo_ik: bool = False,
    ) -> None:
        self.max_iterations = int(max_iterations)
        self.point_radius_m = float(point_radius_m)
        self.filter_voxel_m = float(filter_voxel_m)
        self.seed = int(seed)
        self._ik_helper = ik_helper
        self._use_curobo_ik = bool(use_curobo_ik)
        self._vamp: Any = None
        self._call_idx = 0
        self._obs_surface_cache: dict[Any, np.ndarray] = {}

    def identity(self) -> dict[str, Any]:
        return {
            "name": "vamp_rrtc",
            "planner_id": "vamp_rrtc",
            "algorithm": "vamp_panda_rrtc_capt",
            "max_iterations": self.max_iterations,
            "point_radius_m": self.point_radius_m,
            "filter_voxel_m": self.filter_voxel_m,
            "note": "vamp.panda j6 <= 3.7525 rad vs FR3 4.5169 rad (honestly flagged)",
        }

    def warmup(self) -> None:
        if self._vamp is None:
            import vamp

            self._vamp = vamp
        if self._use_curobo_ik and self._ik_helper is None:
            try:
                from examples.curobo_v2_fast_adapter import CuRoboV2FastPlanner

                self._ik_helper = CuRoboV2FastPlanner(enable_graph=False)
                self._ik_helper.warmup()
            except Exception:
                self._ik_helper = None

    def _sample_obs_mesh_points(self, obs: Observation, *, include_goal_pts: bool) -> np.ndarray:
        """Sample dense surface points strictly from `obs` meshes/cuboids (zero GT leak)."""
        try:
            import trimesh
        except ImportError:
            return _concat_pts(obs.scene_xyz, obs.goal_xyz if include_goal_pts else None)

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
            return _concat_pts(obs.scene_xyz, obs.goal_xyz if include_goal_pts else None)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    def _obs_to_vamp_pts(self, obs: Observation, *, include_goal: bool) -> np.ndarray:
        if obs.kind == ObservationKind.MESH:
            if self._ik_helper is not None:
                return self._ik_helper._sample_obs_mesh_points(obs, include_goal_pts=include_goal)
            if obs.scene_meshes or obs.cuboids or (include_goal and obs.goal_mesh is not None):
                return self._sample_obs_mesh_points(obs, include_goal_pts=include_goal)
        return _concat_pts(obs.scene_xyz, obs.goal_xyz if include_goal else None)

    def _fit_attached_spheres(self, req: RetrievalRequest) -> Optional[np.ndarray]:
        if self._ik_helper is not None:
            return self._ik_helper._fit_attached_spheres(req)
        gctx = req.grasp_context
        if gctx.goal_mesh_in_hand is not None and len(gctx.goal_mesh_in_hand.vertices) > 0:
            gm = gctx.goal_mesh_in_hand
            v = np.asarray(gm.vertices, dtype=np.float64).reshape(-1, 3)
            f = np.asarray(gm.faces, dtype=np.int32).reshape(-1, 3)
            T = np.asarray(gm.world_from_mesh, dtype=np.float64).reshape(4, 4)
            vh = (T[:3, :3] @ v.T).T + T[:3, 3][None, :]
            sample_pts = vh
            if len(f) > 0:
                try:
                    import trimesh

                    tm = trimesh.Trimesh(vertices=vh, faces=f, process=False)
                    pts_s, _ = trimesh.sample.sample_surface(tm, 2000, seed=42)
                    if len(pts_s) > 0:
                        sample_pts = np.asarray(pts_s, dtype=np.float64)
                except Exception:
                    pass
            return _fit_voronoi_surface_spheres(sample_pts, max_spheres=128)
        if gctx.observed_goal_in_hand_xyz is not None and len(gctx.observed_goal_in_hand_xyz) > 0:
            return _fit_voronoi_surface_spheres(gctx.observed_goal_in_hand_xyz, max_spheres=128)
        return None

    def _solve_ik_candidates(
        self,
        *,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        obs: Observation,
        include_goal: bool,
        finger_m: float,
        Q_goals: Optional[np.ndarray],
        deadline_t: float,
        attached_spheres_ee: Optional[np.ndarray] = None,
        vamp_env: Optional[Any] = None,
    ) -> np.ndarray:
        cands: list[np.ndarray] = []
        fallback_cands: list[np.ndarray] = []
        tp_all = np.asarray(target_poses_pq7, dtype=np.float64).reshape(-1, 7)
        if self._ik_helper is not None and len(tp_all) > 0:
            js0, _ = self._ik_helper._prepare_world_state(
                q_start=q_start,
                obs=obs,
                include_goal_pts=include_goal,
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
            vamp = self._vamp
            for i in range(min(48, len(tp_all))):
                if time.perf_counter() >= ik_deadline:
                    break
                if vamp_env is not None and len(cands) >= 24 and i >= 12:
                    break
                T_goal = _pq7_to_T(tp_all[i], 0.0)
                for seed in seeds:
                    if time.perf_counter() >= ik_deadline:
                        break
                    q_sol = _solve_fr3_dls_ik(T_goal, seed)
                    if q_sol is None:
                        continue
                    in_panda = bool(np.all(q_sol >= PANDA_LO) and np.all(q_sol <= PANDA_HI))
                    if in_panda and (
                        vamp_env is None or vamp is None or vamp.panda.validate([float(v) for v in q_sol], vamp_env)
                    ):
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

    def _plan_vamp(
        self,
        *,
        q_start: np.ndarray,
        target_poses_pq7: np.ndarray,
        obs: Observation,
        deadline_s: float,
        include_goal: bool,
        finger_m: float,
        Q_goals: Optional[np.ndarray] = None,
        attached_spheres_ee: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], float, float, str]:
        self.warmup()
        vamp = self._vamp
        q0 = np.asarray(q_start, dtype=np.float64).reshape(7)

        # Honest FR3 vs Panda Joint-6 limit compatibility check
        if np.any(q0 < PANDA_LO) or np.any(q0 > PANDA_HI):
            return None, 0.0, 0.0, "vamp_fr3_j6_limit_incompatible"

        t0 = time.perf_counter()
        deadline_t = t0 + max(0.05, float(deadline_s))
        orig = vamp.ROBOT_FIRST_JOINT_LOCATIONS.get("panda", [0.0, 0.0, 0.0])
        cr = float(vamp.ROBOT_MAX_RADII.get("panda", 1.4))
        blo = (np.asarray(orig, np.float32) - cr).tolist()
        bhi = (np.asarray(orig, np.float32) + cr).tolist()

        pts32 = np.ascontiguousarray(self._obs_to_vamp_pts(obs, include_goal=include_goal), dtype=np.float32).reshape(-1, 3)
        if len(pts32) > 0:
            # Exclude robot's own mounting-pedestal footprint under link0 (matches ExactAuditor & cuRoboV2)
            keep_nb = ~((np.linalg.norm(pts32[:, :2], axis=1) < 0.16) & (pts32[:, 2] < 0.08))
            pts32 = pts32[keep_nb]
        fpc, _ = (
            vamp.filter_pointcloud(pts32, self.filter_voxel_m, cr, orig, blo, bhi, True)
            if len(pts32) > 0
            else ([], 0)
        )
        env = vamp.Environment()
        r_min, r_max = vamp.panda.min_max_radii()
        if fpc:
            env.add_pointcloud(fpc, float(r_min), float(r_max), self.point_radius_m)
        if attached_spheres_ee is not None and len(attached_spheres_ee) > 0:
            # vamp.Attachment attaches to vamp.panda.eefk = panda_hand + [0, 0, +0.105] -> shift back -0.105m along Z!
            T_eefk_hand = np.eye(4, dtype=np.float32, order="F")
            T_eefk_hand[2, 3] = -0.105
            att = vamp.Attachment(T_eefk_hand)
            att.add_spheres(
                [vamp.Sphere([float(s[0]), float(s[1]), float(s[2])], float(s[3])) for s in attached_spheres_ee]
            )
            env.attach(att)
        bld_ms = (time.perf_counter() - t0) * 1e3

        t_ik0 = time.perf_counter()
        Q_cands = self._solve_ik_candidates(
            q_start=q0,
            target_poses_pq7=target_poses_pq7,
            obs=obs,
            include_goal=include_goal,
            finger_m=finger_m,
            Q_goals=Q_goals,
            deadline_t=deadline_t,
            attached_spheres_ee=attached_spheres_ee,
            vamp_env=env,
        )
        ik_ms = (time.perf_counter() - t_ik0) * 1e3
        if len(Q_cands) == 0:
            return None, round(bld_ms, 3), round(ik_ms, 3), "vamp_no_ik"

        g_in = [g for g in Q_cands if np.all(g >= PANDA_LO) and np.all(g <= PANDA_HI)]
        if not g_in:
            return None, round(bld_ms, 3), round(ik_ms, 3), "vamp_fr3_j6_limit_incompatible"

        qs_l = [float(v) for v in q0]
        vg = [[float(v) for v in g] for g in g_in if vamp.panda.validate([float(v) for v in g], env)]
        if not vg or not vamp.panda.validate(qs_l, env):
            return None, round(bld_ms, 3), round(ik_ms, 3), "vamp_endpoint_invalid"

        self._call_idx += 1
        sett = vamp.RRTCSettings()
        if hasattr(sett, "max_iterations"):
            sett.max_iterations = self.max_iterations
        rng = vamp.panda.halton()
        rng.skip((self.seed + self._call_idx) * 17)
        res = vamp.panda.rrtc(qs_l, vg, env, sett, rng)
        path_np: Optional[np.ndarray] = None
        if res.solved:
            simp = vamp.panda.simplify(res.path, env, vamp.SimplifySettings(), rng)
            arr = np.asarray(simp.path.numpy(), dtype=np.float64)
            if arr.ndim == 2 and len(arr) >= 2:
                path_np = _densify_polyline(arr, max_step_rad=0.015)
        return path_np, round(bld_ms, 3), round(ik_ms, 3), ("solved" if path_np is not None else "vamp_timeout")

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
        if self._ik_helper is not None:
            ordered = self._ik_helper._filter_grasps_esdf(
                ordered, pre_off, req.observation, preserve_score_order=has_scores
            )
        pre_pq7 = _apply_local_offset_pq7(ordered, -pre_off)
        path_np, bld_ms, ik_ms, reason = self._plan_vamp(
            q_start=req.q_start,
            target_poses_pq7=pre_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal=True,
            finger_m=float(req.observation.finger_m),
            Q_goals=None,
            attached_spheres_ee=None,
        )
        if path_np is None:
            return ApproachResult(found=False, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)
        cand_idx = _match_pose_goal_fallback(
            path_np[-1],
            grasps,
            pre_off,
            float(GOAL_MATCH_TOLERANCES["pose_pos_m"]),
            float(GOAL_MATCH_TOLERANCES["pose_rot_rad"]),
        )
        return ApproachResult(found=True, path=path_np, candidate_index=cand_idx, reason=reason, build_ms=bld_ms, ik_ms=ik_ms)

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        att_sph = self._fit_attached_spheres(req)
        path_np, bld_ms, _ik_ms, reason = self._plan_vamp(
            q_start=req.q_start,
            target_poses_pq7=req.goal_poses_pq7,
            obs=req.observation,
            deadline_s=float(req.deadline_ms) / 1000.0,
            include_goal=False,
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
        return RetrievalResult(found=True, path=path_np, goal_index=goal_idx, reason=reason, build_ms=bld_ms)


def main() -> None:
    ap = argparse.ArgumentParser(description="KavrakiLab VAMP adapter for FetchBench++ v2.0")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18932)
    ap.add_argument("--observation", default="mesh", choices=["mesh", "full_pc", "partial_pc"])
    ap.add_argument("--scenes", default="public52")
    ap.add_argument("--assets-root", type=Path, default=None)
    ap.add_argument("--robot-dir", type=Path, default=None)
    args = ap.parse_args()

    adapter = VAMPPlannerAdapter()
    if args.serve:
        fb.serve(adapter, bind=args.bind, port=args.port)
    else:
        report = fb.evaluate(
            adapter,
            track="motion_planning",
            observation=args.observation,
            scenes=args.scenes,
            backend="mujoco",
            assets_root=args.assets_root,
            robot_description_dir=args.robot_dir,
            method_name=adapter.identity()["name"],
        )
        print(report.table())


if __name__ == "__main__":
    main()
