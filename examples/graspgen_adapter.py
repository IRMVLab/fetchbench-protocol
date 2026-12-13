#!/usr/bin/env python3
"""Production Track B (Grasp Planning) adapter for NVIDIA GraspGen on FetchBench++ v2.0.

Usage (one-line Track B evaluation with locked default `ompl_rrtconnect` planner):
    import fetchbench_protocol as fb
    from examples.graspgen_adapter import GraspGenPlanner

    report = fb.evaluate(
        GraspGenPlanner("/path/to/graspgen_franka_panda.yml"),
        track="grasp_planning",        # defaults automatically to locked `ompl_rrtconnect` (RRT-Connect)!
        observation="partial_pc",      # "mesh" | "full_pc" | "partial_pc"
        scenes="public52",
        backend="mujoco",
        assets_root="/path/to/FetchBench/assets",
        robot_description_dir="/path/to/franka_description",
        num_workers=8,
    )
    print(report.table())
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

import fetchbench_protocol as fb

# Official FetchBench ACRONYM -> panda_hand +90 deg Z transform (confirmed by frame calibration)
DEFAULT_GRASPGEN_TO_PANDA_HAND = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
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


def calibrate_graspgen_frame(gg_mats: np.ndarray, ga_pq7: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify exact SE(3) right-multiplied gripper-frame alignment from GraspGen to FetchBench `panda_hand`."""
    ga_pos = ga_pq7[:, :3].astype(np.float64)
    ga_R = np.stack([_quat_wxyz_to_mat(q) for q in ga_pq7[:, 3:7]], axis=0)

    best_score = 1e9
    best_T = np.eye(4, dtype=np.float64)
    best_info: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    for deg in (0, 90, 180, -90):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        for dz in (0.0, -0.0584, -0.1034, 0.0584, 0.1034):
            T_fix = np.eye(4, dtype=np.float64)
            T_fix[:3, :3] = Rz
            T_fix[2, 3] = dz
            Tf = gg_mats @ T_fix[None, :, :]
            pos_d = np.linalg.norm(Tf[:, None, :3, 3] - ga_pos[None, :, :3], axis=-1)
            traces = np.einsum("nij,mij->nm", Tf[:, :3, :3], ga_R)
            r_err = np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0))
            joint = pos_d + 0.04 * r_err
            j_min = joint.min(axis=1)
            j_idx = joint.argmin(axis=1)
            med_p_mm = float(np.median(pos_d[np.arange(len(Tf)), j_idx]) * 1e3)
            med_r_deg = float(np.degrees(np.median(r_err[np.arange(len(Tf)), j_idx])))
            score = float(np.median(j_min))
            rec = {
                "deg_z": deg,
                "dz_m": dz,
                "med_pos_mm": round(med_p_mm, 2),
                "med_rot_deg": round(med_r_deg, 2),
                "score": round(score, 5),
            }
            candidates.append(rec)
            if score < best_score:
                best_score = score
                best_T = T_fix
                best_info = rec
    candidates.sort(key=lambda x: x["score"])
    return best_T, {"best": best_info, "top5": candidates[:5]}


class GraspGenPlanner(fb.Planner):
    """Official NVIDIA GraspGen (`graspgen_franka_panda`) Track B grasp generator."""

    def __init__(
        self,
        gripper_cfg_path: str | Path,
        *,
        num_grasps: int = 200,
        grasp_threshold: float = -1.0,
        frame_fix_4x4: Optional[np.ndarray] = None,
        remove_outliers: bool = False,
        seed: int = 42,
    ) -> None:
        self.gripper_cfg_path = Path(gripper_cfg_path).resolve()
        self.num_grasps = int(num_grasps)
        self.grasp_threshold = float(grasp_threshold)
        self.frame_fix = (
            np.asarray(frame_fix_4x4, dtype=np.float64).reshape(4, 4)
            if frame_fix_4x4 is not None
            else DEFAULT_GRASPGEN_TO_PANDA_HAND.copy()
        )
        self.remove_outliers = bool(remove_outliers)
        self.seed = int(seed)
        self._sampler: Any = None

    def identity(self) -> dict[str, Any]:
        return {
            "name": "graspgen_franka_panda",
            "gripper_cfg": self.gripper_cfg_path.name,
            "num_grasps": self.num_grasps,
            "grasp_threshold": self.grasp_threshold,
        }

    def warmup(self) -> None:
        if self._sampler is not None:
            return
        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg

        cfg = load_grasp_cfg(str(self.gripper_cfg_path))
        self._sampler = GraspGenSampler(cfg)

    def infer_raw_matrices(self, pc_world: np.ndarray, *, max_grasps: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Run raw GraspGen diffusion + discriminator inference on an object point cloud `[N, 3]`."""
        from grasp_gen.grasp_server import GraspGenSampler

        self.warmup()
        n_req = int(max_grasps or self.num_grasps)
        pts = np.asarray(pc_world, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 16:
            return np.zeros((0, 4, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        if len(pts) > 2048:
            idx = np.random.default_rng(self.seed).choice(len(pts), 2048, replace=False)
            pts = pts[idx]
        mean = pts.mean(axis=0).astype(np.float64)
        pc_c = (pts.astype(np.float64) - mean[None, :]).astype(np.float32)
        g_t, s_t = GraspGenSampler.run_inference(
            pc_c,
            self._sampler,
            grasp_threshold=self.grasp_threshold,
            num_grasps=n_req,
            topk_num_grasps=n_req,
            remove_outliers=self.remove_outliers,
        )
        if g_t is None or len(g_t) == 0:
            return np.zeros((0, 4, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        gm = g_t.detach().cpu().numpy().astype(np.float64)
        sc = s_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
        gm[:, 3, 3] = 1.0
        gm[:, :3, 3] += mean[None, :]
        order = np.argsort(-sc, kind="stable")
        return gm[order], sc[order]

    def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
        n_lim = min(self.num_grasps, int(req.candidate_limit))
        gm, sc = self.infer_raw_matrices(req.observation.goal_xyz, max_grasps=n_lim)
        if len(gm) == 0:
            return fb.ProposeGraspsResult(candidates=[], scores=[], reason="empty_graspgen_output")
        gm_aligned = gm @ self.frame_fix[None, :, :]
        cands = [
            fb.GraspPose(translation_m=T[:3, 3].copy(), rotation=T[:3, :3].copy())
            for T in gm_aligned[:n_lim]
        ]
        return fb.ProposeGraspsResult(
            candidates=cands,
            scores=[float(v) for v in sc[:n_lim]],
            reason="ok",
        )
