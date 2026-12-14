"""Submission packaging, Ed25519 receipt signing, and end-to-end validation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Optional

import numpy as np
import yaml

from fetchbench_protocol.audit import summarize_tasks
from fetchbench_protocol.constants import AUDIT_POLICY, DEFAULT_AUDITOR_MESH_SOURCE, PROTOCOL_VERSION, _core
from fetchbench_protocol.crypto import sign_ed25519, verify_ed25519
from fetchbench_protocol.types import Track


def collect_hardware_info() -> dict[str, Any]:
    """Collect reproducible host hardware & GPU provenance automatically."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": platform.processor() or "unknown",
        "cpu_threads": int(os.cpu_count() or 1),
        "gpu": "none",
    }
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / (1024.0 * 1024.0), 1)
                    break
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        if out:
            info["gpu"] = out.splitlines()[0].strip()
    except Exception:
        pass
    return info


def build_receipt_payload(
    meta: dict[str, Any],
    tasks: list[dict[str, Any]],
    phases: dict[str, dict[str, Any]],
    key_id: str,
    *,
    partial_observation_sha256: Optional[str] = None,
) -> bytes:
    body: dict[str, Any] = {
        "type": "fetchbench.execution.v2",
        "protocol": PROTOCOL_VERSION,
        "meta": meta,
        "key_id": key_id,
        "tasks": tasks,
        "phases": phases,
    }
    if partial_observation_sha256 is not None:
        body["partial_observation_sha256"] = partial_observation_sha256
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_submission_bundle(
    output_dir: Path,
    *,
    meta: dict[str, Any],
    tasks: list[dict[str, Any]],
    trajectories: dict[str, np.ndarray],
    phases_evidence: dict[str, dict[str, Any]],
    sim_invariants: dict[str, Any],
    partial_egress_log: Optional[dict[str, Any]] = None,
    replay_bundle: Optional[dict[str, Any]] = None,
    sign_key: Optional[tuple[str, str | Path]] = None,
) -> dict[str, Any]:
    """Write a complete, verifiable FetchBench++ submission directory atomically."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    summary = summarize_tasks(tasks, track=Track(meta["track"]))
    meta_out = dict(meta)
    meta_out["protocol_version"] = PROTOCOL_VERSION
    meta_out["timing_breakdown_ms"] = summary["timing_breakdown_ms"]
    if "hardware" not in meta_out:
        meta_out["hardware"] = collect_hardware_info()

    (out / "meta.yaml").write_text(yaml.safe_dump(meta_out, sort_keys=False), encoding="utf-8")
    (out / "per_task.json").write_text(json.dumps(tasks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "sim_invariants.json").write_text(json.dumps(sim_invariants, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Save canonical little-endian float32 trajectories
    f32_trajs = {k: np.ascontiguousarray(v, dtype="<f4").reshape(-1, 7) for k, v in sorted(trajectories.items())}
    np.savez_compressed(out / "trajectories.npz", **f32_trajs)

    # Optional engine-agnostic offline replay archive (never alters signed trajectory digest)
    if replay_bundle is not None:
        r_arrays = replay_bundle.get("arrays", {})
        r_manifest = replay_bundle.get("manifest", {})
        if r_arrays:
            np.savez_compressed(out / "rollout_states.npz", **r_arrays)
        (out / "replay_manifest.json").write_text(json.dumps(r_manifest, indent=2) + "\n", encoding="utf-8")

    partial_hash: Optional[str] = None
    if partial_egress_log is not None:
        canonical = json.dumps(partial_egress_log, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        partial_hash = _core.sha256_bytes(canonical)
        (out / "partial_egress.json").write_text(json.dumps(partial_egress_log, indent=2) + "\n", encoding="utf-8")

    if sign_key is not None:
        key_id, private_key = sign_key
        payload = build_receipt_payload(
            meta_out, tasks, phases_evidence, key_id, partial_observation_sha256=partial_hash
        )
        receipt: dict[str, Any] = {
            "key_id": key_id,
            "phases": phases_evidence,
            "signature": sign_ed25519(private_key, payload),
        }
        if partial_hash is not None:
            receipt["partial_observation_sha256"] = partial_hash
        (out / "execution_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return summary


def export_leaderboard_v12_tasks(
    tasks: list[dict[str, Any]],
    *,
    auditor_mesh_source: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Convert FetchBench++ v2.0 per-task records into fetchbench-leaderboard compatible dicts."""
    default_source = str(auditor_mesh_source or DEFAULT_AUDITOR_MESH_SOURCE)
    out = []
    for t in tasks:
        def _five(au: Optional[dict[str, Any]]) -> dict[str, Any]:
            if not au:
                return {"audited_pts": 0, "col_steps": 0, "col_step": -1, "col_body": "", "max_pen_mm": 0.0}
            ap = int(au["audited_pts"])
            cs = int(au["col_steps"])
            if cs == 0:
                return {"audited_pts": ap, "col_steps": 0, "col_step": -1, "col_body": "", "max_pen_mm": 0.0}
            first = max(0, min(int(au["col_step"]), max(0, ap - 1)))
            cs = max(1, min(cs, max(1, ap - first)))
            return {
                "audited_pts": ap,
                "col_steps": cs,
                "col_step": first,
                "col_body": str(au["col_body"] or "unknown"),
                "max_pen_mm": round(max(0.0, float(au["max_pen_mm"])), 3),
            }

        mesh_src = str(t.get("auditor_mesh_source") or default_source)
        out.append({
            "scene_name": t["scene_name"],
            "task_id": int(t["task_id"]),
            "category": t["category"],
            "official_success": bool(t["fetch_zx"]),
            "official_zxe": bool(t["official_zxe"]),
            "strict_cf_success": bool(t["strict_cf_success"]),
            "pure_approach_ok": bool(t["pure_approach_ok"]),
            "pure_retrieval_ok": bool(t["pure_retrieval_ok"]),
            "app_gt_mesh_col": bool(t["app_gt_mesh_col"]),
            "ret_gt_mesh_col": bool(t["ret_gt_mesh_col"]),
            "eval_flags": dict(t["eval_flags"]),
            "failure_bucket": t["failure_bucket"],
            "build_ms": float(t["build_ms"]),
            "ik_ms": float(t["ik_ms"]),
            "plan_ms": float(t["plan_ms"]),
            "total_wall_ms": float(t["total_wall_ms"]),
            "exact_mesh_audit": {
                "auditor_mesh_source": mesh_src,
                "approach": _five(t.get("app_audit")),
                "retrieval": _five(t.get("ret_audit")),
            },
        })
    return out


def validate_submission(
    submission_dir: str | Path,
    *,
    evaluator_public_keys: Optional[dict[str, str | Path]] = None,
    max_step_rad: float = 0.02,
) -> dict[str, Any]:
    """Validate a FetchBench++ v2.0 submission bundle (metrics, C++ trajectory audit & Ed25519 receipt)."""
    folder = Path(submission_dir).resolve()
    meta = yaml.safe_load((folder / "meta.yaml").read_text(encoding="utf-8"))
    tasks = json.loads((folder / "per_task.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    recomputed = summarize_tasks(tasks, track=Track(meta["track"]))
    if recomputed["failure_buckets"] != summary["failure_buckets"]:
        raise ValueError("summary failure_buckets disagree with recomputed per_task records")
    for k in ("official_zxe", "fetch_zx", "strict_cf"):
        if recomputed["metrics"][k]["count"] != summary["metrics"][k]["count"]:
            raise ValueError(f"summary metric {k} count disagrees with per_task records")

    # Verify per-task internal invariants & timing conservation
    for t in tasks:
        wall = float(t["total_wall_ms"])
        parts_sum = float(t["build_ms"]) + float(t["ik_ms"]) + float(t["plan_ms"])
        if abs(wall - parts_sum) > 1e-3:
            raise ValueError(f"{t['scene_name']}/t{t['task_id']}: build+ik+plan ({parts_sum}) != total_wall ({wall})")
        if t["strict_cf_success"] and not (t["official_zxe"] and t.get("eval_flags", {}).get("approach_e", True)):
            raise ValueError(f"{t['scene_name']}/t{t['task_id']}: strict_cf requires official_zxe and approach_e")
        if (t["failure_bucket"] == "success") != bool(t["strict_cf_success"]):
            raise ValueError(f"{t['scene_name']}/t{t['task_id']}: success bucket disagrees with strict_cf")

    # Validate trajectories.npz via C++ validate_commands
    npz_path = folder / "trajectories.npz"
    receipt_path = folder / "execution_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None

    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as data:
            expected_keys = set()
            for t in tasks:
                if t["pure_approach_ok"]:
                    expected_keys.add(f"{t['scene_name']}__t{t['task_id']}__approach")
                if t["pure_retrieval_ok"]:
                    expected_keys.add(f"{t['scene_name']}__t{t['task_id']}__retrieval")
            if set(data.files) != expected_keys:
                raise ValueError(f"trajectories.npz keys mismatch: {set(data.files) ^ expected_keys}")
            for key in sorted(expected_keys):
                cmd = np.ascontiguousarray(data[key], dtype="<f4")
                v = _core.validate_commands(
                    cmd,
                    max_step_rad=max_step_rad,
                    limit_tol_rad=float(AUDIT_POLICY["joint_limit_tol_rad"]),
                    max_frames=int(AUDIT_POLICY["max_frames_per_phase"]),
                )
                if not v["ok"]:
                    raise ValueError(f"{key}: C++ trajectory validation failed: {v['error']}")
                if receipt is not None:
                    ref = receipt["phases"].get(key)
                    if ref is None:
                        raise ValueError(f"{key}: missing from execution_receipt.json")
                    if v["command_sha256"] != ref["command_sha256"]:
                        raise ValueError(f"{key}: trajectory SHA-256 differs from signed execution receipt")
                    if not np.allclose(cmd[0], ref["q_start"], atol=1e-3, rtol=0):
                        raise ValueError(f"{key}: start endpoint differs from execution receipt")
                    if not np.allclose(cmd[-1], ref["q_goal"], atol=1e-3, rtol=0):
                        raise ValueError(f"{key}: goal endpoint differs from execution receipt")

    receipt_verified = False
    if receipt is not None and evaluator_public_keys is not None:
        pub = evaluator_public_keys.get(receipt["key_id"])
        if pub is None:
            raise ValueError(f"unregistered evaluator key_id: {receipt['key_id']!r}")
        payload = build_receipt_payload(
            meta,
            tasks,
            receipt["phases"],
            receipt["key_id"],
            partial_observation_sha256=receipt.get("partial_observation_sha256"),
        )
        if not verify_ed25519(pub, receipt["signature"], payload):
            raise ValueError("Ed25519 execution receipt signature verification failed")
        receipt_verified = True

    return {
        "valid": True,
        "summary": recomputed,
        "receipt_verified": receipt_verified,
    }
