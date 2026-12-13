#!/usr/bin/env python3
"""Minimal runnable one-line FetchBench++ quickstart (CPU DryRun + Subprocess RPC + Ed25519 Receipt)."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

import fetchbench_protocol as fb
from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner


def main() -> None:
    # 1. Any method implements just `plan_approach` & `plan_retrieval` on `fb.Planner`
    planner = _ReferenceCalibrationPlanner()

    # 2. Generate a demo Ed25519 evaluator signing keypair (in-memory, zero openssl CLI)
    priv_pem, pub_pem = fb.generate_ed25519_keypair()

    with tempfile.TemporaryDirectory(prefix="fb_quickstart_") as tmp:
        out_dir = Path(tmp) / "submission"

        # 3. ONE-LINE EVALUATION: subprocess isolation + Partial-PC zero-leakage gate + C++ exact-mesh audit
        report = fb.evaluate(
            planner,
            track="motion_planning",
            observation="partial_pc",
            scenes="smoke4",
            backend="dryrun",
            isolation="subprocess",
            output_dir=out_dir,
            sign_key=("demo-eval-v2", priv_pem),
            method_name="quickstart_demo",
        )
        print(report.table())

        # 4. Offline cryptographic + C++ trajectory validation of the generated submission bundle
        verdict = fb.validate_submission(out_dir, evaluator_public_keys={"demo-eval-v2": pub_pem})
        print(
            f"\nSubmission valid={verdict['valid']}, "
            f"receipt_verified={verdict['receipt_verified']}, "
            f"strict_cf={verdict['summary']['metrics']['strict_cf']['pct']:.1f}%"
        )


if __name__ == "__main__":
    main()
