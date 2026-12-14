"""CLI entrypoint (`fetchbench-eval`) for FetchBench++ validation, calibration & offline visualization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

from fetchbench_protocol import _core
from fetchbench_protocol.constants import (
    AUDIT_POLICY,
    LOCKED_SIM_INVARIANTS,
    PROTOCOL_VERSION,
    PUBLIC_SCENES,
    TRACK_B_DEFAULT_PLANNER,
    UPSTREAM_COMMIT,
    resolve_core_shared_lib,
)
from fetchbench_protocol.runtime.mujoco_backend import MuJoCoSimBackend
from fetchbench_protocol.runtime.orchestrator import calibrate_backend, reaudit_submission
from fetchbench_protocol.submission import validate_submission
from fetchbench_protocol.viz import export_video, replay


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "protocol_version": PROTOCOL_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "core_module": str(_core.__file__),
        "core_c_abi_lib": str(resolve_core_shared_lib()),
        "public_scenes": len(PUBLIC_SCENES),
        "locked_sim_invariants": LOCKED_SIM_INVARIANTS,
        "audit_policy": AUDIT_POLICY,
        "track_b_default_planner": TRACK_B_DEFAULT_PLANNER,
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    pub_keys: Optional[dict[str, str | Path]] = None
    if args.public_key:
        pub_keys = {}
        for item in args.public_key:
            kid, path = item.split("=", 1)
            pub_keys[kid] = Path(path)
    res = validate_submission(args.submission_dir, evaluator_public_keys=pub_keys)
    print(json.dumps({"valid": res["valid"], "receipt_verified": res["receipt_verified"], "summary": res["summary"]}, indent=2))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    factory = MuJoCoSimBackend if args.backend == "mujoco" else None
    res = calibrate_backend(factory, robot_description_dir=args.robot_description_dir, observation=args.observation)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def _cmd_render(args: argparse.Namespace) -> int:
    out = export_video(
        args.submission_dir,
        task=args.task,
        output_path=args.output,
        camera=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        codec=args.codec,
        overlay_hud=not args.no_hud,
        robot_description_dir=args.robot_description_dir,
    )
    print(f"Exported video: {out}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    replay(
        args.submission_dir,
        task=args.task,
        fps=args.fps,
        loop=not args.once,
        robot_description_dir=args.robot_description_dir,
    )
    return 0


def _cmd_reaudit(args: argparse.Namespace) -> int:
    res = reaudit_submission(
        args.submission_dir,
        args.assets_root,
        trajectories_path=args.trajectories,
        robot_description_dir=args.robot_description_dir,
        auditor_mesh_source=args.mesh_source,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
    )
    out = {k: v for k, v in res.items() if k != "tasks"}
    print(json.dumps(out, indent=2))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="fetchbench-eval", description="FetchBench++ v2.0 protocol CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print protocol version, upstream lock & C++ core paths")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate", help="Validate a FetchBench++ submission bundle")
    p_val.add_argument("submission_dir", type=Path)
    p_val.add_argument("--public-key", action="append", default=[], help="key_id=/path/to/pub.pem")
    p_val.set_defaults(func=_cmd_validate)

    p_cal = sub.add_parser("calibrate", help="Run 11-scenario 7-bucket defect-exposure calibration suite")
    p_cal.add_argument("--backend", default="dryrun", choices=["dryrun", "mujoco"])
    p_cal.add_argument("--robot-description-dir", type=Path, default=None)
    p_cal.add_argument("--observation", default="mesh", choices=["mesh", "full_pc", "partial_pc"])
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ren = sub.add_parser("render", help="Offline EGL 1080P H.264 export of a saved task rollout to MP4 or GIF")
    p_ren.add_argument("submission_dir", type=Path)
    p_ren.add_argument("--task", default=None, help="Task key e.g. RigidObjBasket_0__t0")
    p_ren.add_argument("-o", "--output", type=Path, default=Path("replay.mp4"))
    p_ren.add_argument("--camera", default="cam_iso", choices=["cam_iso", "cam_iso_left", "cam_left", "cam_right", "cam_top"])
    p_ren.add_argument("--width", type=int, default=1920)
    p_ren.add_argument("--height", type=int, default=1080)
    p_ren.add_argument("--fps", type=float, default=30.0)
    p_ren.add_argument("--codec", default="avc1", help="OpenCV fourcc codec (default: avc1 / H.264)")
    p_ren.add_argument("--no-hud", action="store_true")
    p_ren.add_argument("--robot-description-dir", type=Path, default=None)
    p_ren.set_defaults(func=_cmd_render)

    p_rep = sub.add_parser("replay", help="Interactive 3D MuJoCo viewer replay of a saved task rollout")
    p_rep.add_argument("submission_dir", type=Path)
    p_rep.add_argument("--task", default=None)
    p_rep.add_argument("--fps", type=float, default=24.0)
    p_rep.add_argument("--once", action="store_true")
    p_rep.add_argument("--robot-description-dir", type=Path, default=None)
    p_rep.set_defaults(func=_cmd_replay)

    p_rea = sub.add_parser("reaudit", help="Re-audit saved trajectories offline with C++ ExactMeshAuditor (CoACD/CVX)")
    p_rea.add_argument("submission_dir", type=Path)
    p_rea.add_argument("--assets-root", type=Path, required=True)
    p_rea.add_argument("--trajectories", type=Path, default=None)
    p_rea.add_argument("--robot-description-dir", type=Path, default=None)
    p_rea.add_argument(
        "--mesh-source",
        default=AUDIT_POLICY["auditor_mesh_source"],
        choices=["fetchbench_collision_coacd", "fetchbench_collision_cvx"],
    )
    p_rea.add_argument("--num-workers", type=int, default=8)
    p_rea.add_argument("-o", "--output-dir", type=Path, default=None)
    p_rea.set_defaults(func=_cmd_reaudit)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
