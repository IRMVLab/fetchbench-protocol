"""fetchbench-protocol: Production FetchBench++ evaluation, zero-leakage isolation, MuJoCo/IsaacGym & C++ audit SDK.

Quickstart:
    import fetchbench_protocol as fb

    report = fb.evaluate(MyPlanner(), track="joint_grasp_motion", observation="partial_pc", backend="mujoco", num_workers=8)
    print(report.table())
    report.export_video("demo.mp4")
"""
from __future__ import annotations

from fetchbench_protocol import constants
from fetchbench_protocol.constants import _core
from fetchbench_protocol.audit import (
    ExactAuditor,
    classify_failure_bucket,
    format_summary_table,
    resolve_robot_collision_meshes,
    summarize_tasks,
)
from fetchbench_protocol.crypto import generate_ed25519_keypair, sign_ed25519, verify_ed25519
from fetchbench_protocol.planner import CallablePlanner, CombinedPipeline, Planner, RpcPlannerClient, RpcServer, serve
from fetchbench_protocol.planners import OMPLRRTConnectPlanner
from fetchbench_protocol.runtime.assets import FetchBenchAssetLoader, create_synthetic_fetchbench_assets
from fetchbench_protocol.runtime.backend import DryRunSimBackend, EvalFlags, GraspOutcome, SimBackend, TaskInitState
from fetchbench_protocol.runtime.mujoco_backend import MuJoCoSimBackend
from fetchbench_protocol.runtime.orchestrator import EvalReport, calibrate_backend, evaluate, reaudit_submission
from fetchbench_protocol.submission import (
    collect_hardware_info,
    export_leaderboard_v12_tasks,
    validate_submission,
    write_submission_bundle,
)
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    CuboidAsset,
    GraspContext,
    GraspPose,
    IsolationMode,
    MeshAsset,
    Observation,
    ObservationKind,
    PhaseAuditReport,
    ProposeGraspsRequest,
    ProposeGraspsResult,
    RetrievalRequest,
    RetrievalResult,
    RetimeProfile,
    Track,
)
from fetchbench_protocol.viz import export_video, replay
from fetchbench_protocol.wire import validate_partial_egress

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "_core",
    "constants",
    # One-line top-level entrypoints
    "evaluate",
    "reaudit_submission",
    "serve",
    "validate_submission",
    "calibrate_backend",
    "export_video",
    "replay",
    # Core interfaces & runtime
    "Planner",
    "CallablePlanner",
    "CombinedPipeline",
    "OMPLRRTConnectPlanner",
    "RpcServer",
    "RpcPlannerClient",
    "SimBackend",
    "DryRunSimBackend",
    "MuJoCoSimBackend",
    "FetchBenchAssetLoader",
    "create_synthetic_fetchbench_assets",
    "EvalReport",
    "EvalFlags",
    "GraspOutcome",
    "TaskInitState",
    # Auditing, provenance & crypto
    "ExactAuditor",
    "resolve_robot_collision_meshes",
    "PhaseAuditReport",
    "classify_failure_bucket",
    "summarize_tasks",
    "format_summary_table",
    "validate_partial_egress",
    "write_submission_bundle",
    "export_leaderboard_v12_tasks",
    "collect_hardware_info",
    "generate_ed25519_keypair",
    "sign_ed25519",
    "verify_ed25519",
    # Strongly typed protocol schema
    "Track",
    "ObservationKind",
    "IsolationMode",
    "RetimeProfile",
    "MeshAsset",
    "CuboidAsset",
    "GraspPose",
    "GraspContext",
    "Observation",
    "ProposeGraspsRequest",
    "ProposeGraspsResult",
    "ApproachRequest",
    "ApproachResult",
    "RetrievalRequest",
    "RetrievalResult",
]
