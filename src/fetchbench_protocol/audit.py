"""Authoritative C++-accelerated FetchBench++ exact-mesh auditing, 7-bucket attribution & summary."""
from __future__ import annotations

from pathlib import Path
import statistics
from typing import Any, Optional

import numpy as np

from fetchbench_protocol.constants import (
    AUDIT_POLICY,
    AUDITOR_MESH_SHA256_BY_SOURCE,
    BUCKETS,
    CATEGORIES,
    COLLISION_COACD_DIR,
    CONTACT_POLICY,
    DEFAULT_AUDITOR_MESH_SOURCE,
    FR3_COACD_LINK_OBJ_FILES,
    FR3_LINK_OBJ_FILES,
    PUBLIC_TASKS,
    SCORE_MASKS,
    _core,
)
from fetchbench_protocol.types import PhaseAuditReport, Track


def resolve_robot_collision_meshes(
    robot_description_dir: Optional[str | Path] = None,
    *,
    mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
) -> dict[str, str]:
    """Resolve official FetchBench++ FR3 collision meshes (`collision_coacd` default, `collision_cvx` legacy)."""
    if mesh_source not in AUDITOR_MESH_SHA256_BY_SOURCE:
        raise ValueError(
            f"Unsupported auditor mesh_source={mesh_source!r}; expected one of {sorted(AUDITOR_MESH_SHA256_BY_SOURCE)}"
        )

    if mesh_source == "fetchbench_collision_coacd":
        if robot_description_dir is None:
            if (COLLISION_COACD_DIR / "link0.obj").is_file() and (COLLISION_COACD_DIR / "finger.obj").is_file():
                return {link: str(COLLISION_COACD_DIR / fname) for link, fname in FR3_COACD_LINK_OBJ_FILES.items()}
            raise FileNotFoundError(f"Bundled FetchBench++ collision_coacd/*.obj missing from {COLLISION_COACD_DIR}")
        root = Path(robot_description_dir).resolve()
        candidates = [root / "meshes" / "collision_coacd", root / "collision_coacd", root]
        coacd_dir = next((d for d in candidates if (d / "link0.obj").is_file() and (d / "finger.obj").is_file()), None)
        if coacd_dir is None:
            raise FileNotFoundError(
                f"Could not locate FetchBench++ collision_coacd/*.obj under {robot_description_dir}"
            )
        return {link: str(coacd_dir / fname) for link, fname in FR3_COACD_LINK_OBJ_FILES.items()}

    if robot_description_dir is None:
        raise FileNotFoundError(
            "Legacy mesh_source='fetchbench_collision_cvx' requires robot_description_dir pointing to "
            "upstream FetchBench franka_description/meshes/collision_cvx/."
        )
    root = Path(robot_description_dir).resolve()
    candidates = [root / "meshes" / "collision_cvx", root / "collision_cvx", root]
    cvx_dir = next((d for d in candidates if (d / "link0.obj").is_file() and (d / "finger_4part.obj").is_file()), None)
    if cvx_dir is None:
        raise FileNotFoundError(
            f"Could not locate legacy FetchBench collision_cvx/*.obj under {robot_description_dir}"
        )
    return {link: str(cvx_dir / fname) for link, fname in FR3_LINK_OBJ_FILES.items()}


class ExactAuditor:
    """Thin Python facade around C++ fetchbench_core::ExactMeshAuditor (OpenMP + FCL DynamicAABBTree)."""

    def __init__(
        self,
        robot_description_dir: Optional[str | Path | dict[str, str]] = None,
        *,
        mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
        contact_policy: Optional[dict[str, Any]] = None,
        verify_hashes: bool = True,
    ) -> None:
        if mesh_source not in AUDITOR_MESH_SHA256_BY_SOURCE:
            raise ValueError(
                f"Unsupported auditor mesh_source={mesh_source!r}; expected one of {sorted(AUDITOR_MESH_SHA256_BY_SOURCE)}"
            )
        self.mesh_source: str = str(mesh_source)
        if isinstance(robot_description_dir, dict):
            link_meshes = dict(robot_description_dir)
        else:
            link_meshes = resolve_robot_collision_meshes(robot_description_dir, mesh_source=self.mesh_source)
        self.policy = contact_policy if contact_policy is not None else CONTACT_POLICY
        expected_hashes = AUDITOR_MESH_SHA256_BY_SOURCE[self.mesh_source]
        self._cpp = _core.ExactMeshAuditor(link_meshes, expected_hashes, verify_hashes)

    def audit_phase(
        self,
        phase: str,
        q: np.ndarray,
        static_scene: list[dict[str, Any]],
        *,
        fingers: Optional[np.ndarray] = None,
        carried_mesh_path: str = "",
        carried_box_extents: Optional[tuple[float, float, float]] = None,
        hand_from_object: Optional[np.ndarray] = None,
        skip_first_frame: Optional[bool] = None,
        carried_z_lift_m: Optional[float] = None,
        check_self_collision: Optional[bool] = None,
        check_link0: Optional[bool] = None,
        densify_step_rad: float = 0.0,
        num_threads: int = 0,
    ) -> PhaseAuditReport:
        if phase not in ("approach", "retrieval"):
            raise ValueError(f"phase must be 'approach' or 'retrieval', got {phase!r}")
        q_arr = np.ascontiguousarray(q, dtype=np.float64).reshape(-1, 7)
        if len(q_arr) == 0:
            return PhaseAuditReport()

        is_ret = phase == "retrieval"
        f_arr = np.ascontiguousarray(fingers, dtype=np.float64).reshape(-1, 2) if fingers is not None else None
        raw = self._cpp.audit_trajectory(
            q_arr,
            static_scene,
            self.policy[phase],
            fingers=f_arr,
            is_retrieval=is_ret,
            skip_first_frame=bool(AUDIT_POLICY["retrieval_skip_first_frame"] if is_ret else False)
            if skip_first_frame is None
            else bool(skip_first_frame),
            carried_z_lift_m=float(AUDIT_POLICY["retrieval_carried_z_lift_m"] if is_ret else 0.0)
            if carried_z_lift_m is None
            else float(carried_z_lift_m),
            check_self_collision=bool(AUDIT_POLICY["check_self_collision"])
            if check_self_collision is None
            else bool(check_self_collision),
            check_link0=bool(AUDIT_POLICY["check_link0"]) if check_link0 is None else bool(check_link0),
            densify_step_rad=float(densify_step_rad),
            joint_limit_tol_rad=float(AUDIT_POLICY["joint_limit_tol_rad"]),
            num_threads=int(num_threads),
            carried_mesh_path=carried_mesh_path,
            carried_box_extents=carried_box_extents,
            hand_from_object=hand_from_object,
        )
        return PhaseAuditReport(
            audited_pts=int(raw["audited_pts"]),
            col_steps=int(raw["col_steps"]),
            col_step=int(raw["col_step"]),
            col_body=str(raw["col_body"]),
            col_partner=str(raw["col_partner"]),
            max_pen_mm=float(raw["max_pen_mm"]),
            self_col_steps=int(raw["self_col_steps"]),
            scene_col_steps=int(raw["scene_col_steps"]),
            carried_col_steps=int(raw["carried_col_steps"]),
            limit_violated=bool(raw["limit_violated"]),
            max_step_rad=float(raw["max_step_rad"]),
            dedup_frames_skipped=int(raw["dedup_frames_skipped"]),
        )


def classify_failure_bucket(
    *,
    evaluator_start_valid: bool,
    approach_found: bool,
    approach_collision: bool,
    approach_e_ok: bool,
    grasp_contact_ok: bool,
    retract_contact_ok: bool,
    retrieval_found: bool,
    retrieval_collision: bool,
    final_e_ok: bool,
    strict_cf_success: bool,
) -> str:
    """Authoritative chronological 7-bucket classifier (zero trust in planner reason strings).

    Causal order:
      1. start_invalid        (evaluator invalidated q_start or empty authorized GA goal set)
      2. approach_plan_fail   (valid approach query produced no path under budget)
      3. approach_collision   (approach GT mesh collision OR approach disturbance e_threshold failed)
      4. physical_grasp_slip  (true left&right finger contact failed at grasp close or retract lift)
      5. retrieval_plan_fail  (grasp held through retract, but retrieval produced no path)
      6. retrieval_collision  (retrieval GT mesh collision OR final disturbance e_threshold failed)
      7. success              (strict_cf_success == True)
      8. physical_grasp_slip  (object slipped during retrieval execution: z or x failed cleanly)
    """
    if strict_cf_success:
        return "success"
    if not evaluator_start_valid:
        return "start_invalid"
    if not approach_found:
        return "approach_plan_fail"
    if approach_collision or not approach_e_ok:
        return "approach_collision"
    if not (grasp_contact_ok and retract_contact_ok):
        return "physical_grasp_slip"
    if not retrieval_found:
        return "retrieval_plan_fail"
    if retrieval_collision or not final_e_ok:
        return "retrieval_collision"
    return "physical_grasp_slip"


def _rate(count: int, denom: int) -> dict[str, Any]:
    return {"count": int(count), "denominator": int(denom), "pct": (100.0 * count / denom) if denom > 0 else 0.0}


def summarize_tasks(tasks: list[dict[str, Any]], *, track: Track | str = Track.MOTION_PLANNING) -> dict[str, Any]:
    """Compute canonical FetchBench++ summary: official_zxe, fetch_zx, strict_cf, masks, buckets & timings."""
    track_e = Track(track) if isinstance(track, str) else track
    n = len(tasks)
    if n == 0:
        return {"n": 0, "metrics": {}, "failure_buckets": {b: 0 for b in BUCKETS}, "categories": {}, "timing_breakdown_ms": {}}

    metrics = {
        "official_zxe": _rate(sum(bool(t["official_zxe"]) for t in tasks), n),
        "fetch_zx": _rate(sum(bool(t["fetch_zx"]) for t in tasks), n),
        "strict_cf": _rate(sum(bool(t["strict_cf_success"]) for t in tasks), n),
        "pure_approach_ok": _rate(sum(bool(t["pure_approach_ok"]) for t in tasks), n),
        "pure_retrieval_ok": _rate(sum(bool(t["pure_retrieval_ok"]) for t in tasks), n),
        "grasp_contact_ok": _rate(sum(bool(t.get("grasp_contact_ok", False)) for t in tasks), n),
        "retract_contact_ok": _rate(sum(bool(t.get("retract_contact_ok", False)) for t in tasks), n),
        "app_gt_mesh_col": _rate(sum(bool(t["app_gt_mesh_col"]) for t in tasks), n),
        "ret_gt_mesh_col": _rate(sum(bool(t["ret_gt_mesh_col"]) for t in tasks), n),
    }

    # Physics-defect adjusted masks (fair across ALL tracks) + Track-A GA mask + legacy v1.2 masks
    phys_target = {(s, int(i)) for s, i in SCORE_MASKS["physics_defects"]["target_displacement"]}
    phys_disturb = {(s, int(i)) for s, i in SCORE_MASKS["physics_defects"]["non_target_settling_disturbance"]}
    ga_infeas = {(s, int(i)) for s, i in SCORE_MASKS["track_a_ga_infeasible"]}

    def _masked(metric_key: str, excl: set[tuple[str, int]]) -> dict[str, Any]:
        kept = [t for t in tasks if (t["scene_name"], int(t["task_id"])) not in excl]
        return _rate(sum(bool(t[metric_key]) for t in kept), len(kept))

    excl_zx = phys_target | (ga_infeas if track_e == Track.MOTION_PLANNING else set())
    excl_zxe = phys_target | phys_disturb | (ga_infeas if track_e == Track.MOTION_PLANNING else set())
    legacy_off_excl = {(s, int(i)) for s, i in SCORE_MASKS["legacy_v12_masks"]["official_success"]}
    legacy_scf_excl = {(s, int(i)) for s, i in SCORE_MASKS["legacy_v12_masks"]["strict_cf_success"]}

    adjusted = {
        "official_zxe": _masked("official_zxe", excl_zxe),
        "fetch_zx": _masked("fetch_zx", excl_zx),
        "strict_cf": _masked("strict_cf_success", excl_zxe),
        "legacy_v12_official_zx": _masked("fetch_zx", legacy_off_excl),
        "legacy_v12_strict_cf": _masked("strict_cf_success", legacy_scf_excl),
    }

    buckets = {b: sum(t["failure_bucket"] == b for t in tasks) for b in BUCKETS}
    if sum(buckets.values()) != n:
        raise ValueError(f"7-bucket counts must sum to n={n}, got {buckets}")

    categories = {}
    for cat in CATEGORIES:
        sub = [t for t in tasks if t["category"] == cat]
        if sub:
            categories[cat] = {
                "n": len(sub),
                "official_zxe": _rate(sum(bool(t["official_zxe"]) for t in sub), len(sub)),
                "fetch_zx": _rate(sum(bool(t["fetch_zx"]) for t in sub), len(sub)),
                "strict_cf": _rate(sum(bool(t["strict_cf_success"]) for t in sub), len(sub)),
            }

    timing = {
        "build_med_ms": statistics.median(float(t["build_ms"]) for t in tasks),
        "ik_med_ms": statistics.median(float(t["ik_ms"]) for t in tasks),
        "plan_med_ms": statistics.median(float(t["plan_ms"]) for t in tasks),
        "total_wall_med_ms": statistics.median(float(t["total_wall_ms"]) for t in tasks),
    }

    grasp_diag = None
    if track_e == Track.GRASP_PLANNING or any("grasp_diag" in t and t["grasp_diag"] is not None for t in tasks):
        g_rows = [t["grasp_diag"] for t in tasks if isinstance(t.get("grasp_diag"), dict)]
        if g_rows:
            n_prop = [int(r.get("n_proposed", 0)) for r in g_rows]
            n_so3 = [int(r.get("n_so3_valid", 0)) for r in g_rows]
            grasp_diag = {
                "mean_proposed": float(sum(n_prop) / len(n_prop)),
                "mean_so3_valid": float(sum(n_so3) / len(n_so3)),
                "so3_valid_pct": (100.0 * sum(n_so3) / max(sum(n_prop), 1)) if sum(n_prop) > 0 else 0.0,
                "empty_proposal_tasks": sum(1 for v in n_so3 if v == 0),
                "grasp_contact_rate_pct": metrics["grasp_contact_ok"]["pct"],
                "retract_hold_rate_pct": metrics["retract_contact_ok"]["pct"],
            }

    settle_diag = None
    s_rows = [
        (f"{t['scene_name']}__t{t['task_id']}", t["settle_diag"])
        for t in tasks
        if isinstance(t.get("settle_diag"), dict)
    ]
    if s_rows:
        dropped_tasks = [tk for tk, sd in s_rows if bool(sd.get("dropped", False))]
        settle_diag = {
            "n_checked": len(s_rows),
            "n_dropped": len(dropped_tasks),
            "dropped_tasks": dropped_tasks,
            "max_target_drop_z_m": max(float(sd.get("target_drop_z_m", 0.0)) for _, sd in s_rows),
            "max_target_disp_m": max(float(sd.get("target_disp_m", 0.0)) for _, sd in s_rows),
            "max_distractor_disp_m": max(float(sd.get("max_distractor_disp_m", 0.0)) for _, sd in s_rows),
        }

    out = {
        "n": n,
        "track": track_e.value,
        "metrics": metrics,
        "adjusted": adjusted,
        "failure_buckets": buckets,
        "categories": categories,
        "timing_breakdown_ms": timing,
    }
    if grasp_diag is not None:
        out["grasp_diagnostics"] = grasp_diag
    if settle_diag is not None:
        out["settle_diagnostics"] = settle_diag
    return out


def format_summary_table(summary: dict[str, Any], *, title: str = "FetchBench++ Evaluation Report") -> str:
    """Render a crisp terminal summary table for one-line `print(report.table())`."""
    m = summary.get("metrics", {})
    adj = summary.get("adjusted", {})
    tm = summary.get("timing_breakdown_ms", {})
    b = summary.get("failure_buckets", {})
    cats = summary.get("categories", {})

    def _fmt(entry: dict[str, Any]) -> str:
        return f"{entry['count']:2d}/{entry['denominator']:2d} ({entry['pct']:5.1f}%)"

    lines = [
        f"=== {title} (n={summary.get('n', 0)}, track={summary.get('track', '?')}) ===",
        f"  Official (z&x&e) : {_fmt(m['official_zxe'])}  | Physics-Adj: {_fmt(adj['official_zxe'])}",
        f"  Target   (z&x)   : {_fmt(m['fetch_zx'])}  | Legacy /50 : {_fmt(adj['legacy_v12_official_zx'])}",
        f"  StrictCF (zeroC) : {_fmt(m['strict_cf'])}  | Legacy /48 : {_fmt(adj['legacy_v12_strict_cf'])}",
        f"  Pure Plan (A/R)  : {m['pure_approach_ok']['pct']:5.1f}% / {m['pure_retrieval_ok']['pct']:5.1f}%"
        f"  | Grasp/Retract: {m.get('grasp_contact_ok', {'pct': 0.0})['pct']:5.1f}% / {m.get('retract_contact_ok', {'pct': 0.0})['pct']:5.1f}%"
        f"  | GT Col (A/R): {m['app_gt_mesh_col']['count']}/{m['ret_gt_mesh_col']['count']}",
        f"  Median Wall (ms) : total={tm.get('total_wall_med_ms', 0):.1f}"
        f" (build={tm.get('build_med_ms', 0):.1f}, ik={tm.get('ik_med_ms', 0):.1f}, plan={tm.get('plan_med_ms', 0):.1f})",
        "  7-Bucket Counts  : " + ", ".join(f"{k}={b.get(k, 0)}" for k in BUCKETS),
    ]
    if cats:
        cat_str = " | ".join(
            f"{k}: zxe={v['official_zxe']['pct']:.0f}% scf={v['strict_cf']['pct']:.0f}%"
            for k, v in cats.items()
        )
        lines.append(f"  By Category      : {cat_str}")
    sd = summary.get("settle_diagnostics")
    if isinstance(sd, dict):
        lines.append(
            f"  Settle Stability : {sd['n_dropped']}/{sd['n_checked']} dropped"
            f" (max tgt Δz={sd['max_target_drop_z_m']*1000:.2f}mm, max tgt Δ={sd['max_target_disp_m']*1000:.2f}mm,"
            f" max dist Δ={sd['max_distractor_disp_m']*1000:.2f}mm)"
        )
    return "\n".join(lines)
