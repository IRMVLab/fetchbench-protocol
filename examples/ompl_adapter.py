#!/usr/bin/env python3
"""Generic C++ OMPL Reference Adapter for FetchBench++ v2.0 (Track A: Motion Planning).

Thin CLI wrapper around `fetchbench_protocol.OMPLRRTConnectPlanner` supporting ANY
`ompl.geometric.*` planner via `--planner` (`RRTConnect`, `PRM`, `BITstar`, `RRTstar`, ...):

    # Direct evaluation:
    python3 examples/ompl_adapter.py --planner RRTConnect --observation mesh --robot-dir /path/to/franka_description
    # Or isolated RPC server:
    python3 examples/ompl_adapter.py --serve --port 18931 --planner BITstar --robot-dir /path/to/franka_description
"""
from __future__ import annotations

import argparse
from pathlib import Path

import fetchbench_protocol as fb
from fetchbench_protocol.planners.ompl_rrtconnect import _SELF_COLLISION_PAIRS, OMPLRRTConnectPlanner


class OMPLPlannerAdapter(OMPLRRTConnectPlanner):
    """Thin Track A adapter exposing any `ompl.geometric.<Planner>` algorithm."""


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic C++ OMPL adapter for FetchBench++ v2.0")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18931)
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--planner", default="RRTConnect", help="Any ompl.geometric.* class (RRTConnect, PRM, BITstar, ...)")
    ap.add_argument("--observation", default="mesh", choices=["mesh", "full_pc", "partial_pc"])
    ap.add_argument("--scenes", default="public52")
    ap.add_argument("--assets-root", type=Path, default=None)
    args = ap.parse_args()

    adapter = OMPLPlannerAdapter(robot_description_dir=args.robot_dir, planner_name=args.planner)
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
