#!/usr/bin/env python3
"""Minimal Track C (Joint Grasp + Motion / End-to-End Policy) Adapter Template for FetchBench++ v2.0.

Implement `plan_approach` (returning both `path` and your chosen SE(3) `grasp`) and `plan_retrieval`
to evaluate any joint grasp-motion optimizer, diffusion policy, or VLA model across all three
observation regimes (`mesh`, `full_pc`, `partial_pc`), either in-process or over isolated TCP RPC.

Usage:
    # Start as an isolated RPC server inside your policy's environment/container:
    python3 examples/e2e_policy_template.py --serve --bind 0.0.0.0 --port 18935
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, Optional

import numpy as np

import fetchbench_protocol as fb


class JointPolicyTemplate(fb.Planner):
    """Thin Track C adapter connecting a custom joint grasp-motion policy to FetchBench++ v2.0."""

    def __init__(
        self,
        approach_solver: Optional[Callable[[fb.ApproachRequest], fb.ApproachResult]] = None,
        retrieval_solver: Optional[Callable[[fb.RetrievalRequest], fb.RetrievalResult]] = None,
        *,
        name: str = "custom_joint_policy",
    ) -> None:
        self._approach_solver = approach_solver
        self._retrieval_solver = retrieval_solver
        self._name = str(name)

    def identity(self) -> dict[str, Any]:
        return {"name": self._name, "track": "joint_grasp_motion"}

    def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
        if self._approach_solver is None:
            raise RuntimeError("Wire your Track C approach solver callable returning ApproachResult(found, path, grasp).")
        res = self._approach_solver(req)
        if res.found and res.path is not None:
            res.path = np.asarray(res.path, dtype=np.float64).reshape(-1, 7)
        if res.grasp is not None:
            res.grasp = fb.GraspPose(
                translation_m=np.asarray(res.grasp.translation_m, dtype=np.float64).reshape(3),
                rotation=np.asarray(res.grasp.rotation, dtype=np.float64).reshape(3, 3),
            )
        return res

    def plan_retrieval(self, req: fb.RetrievalRequest) -> fb.RetrievalResult:
        if self._retrieval_solver is None:
            raise RuntimeError("Wire your Track C retrieval solver callable returning RetrievalResult(found, path).")
        res = self._retrieval_solver(req)
        if res.found and res.path is not None:
            res.path = np.asarray(res.path, dtype=np.float64).reshape(-1, 7)
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve a Track C joint grasp-motion policy over FetchBench++ v2.0 RPC")
    ap.add_argument("--serve", action="store_true", help="Run as an isolated TCP RPC server")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18935)
    ap.add_argument("--name", default="custom_joint_policy")
    args = ap.parse_args()

    planner = JointPolicyTemplate(name=args.name)
    if args.serve:
        fb.serve(planner, bind=args.bind, port=args.port)
    else:
        print("Instantiate JointPolicyTemplate(approach_solver=..., retrieval_solver=...) and call fb.evaluate(..., track='joint_grasp_motion').")


if __name__ == "__main__":
    main()
