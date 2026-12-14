"""One-line FetchBench++ evaluation orchestrator (`fb.evaluate`), parallel scheduler & calibration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Optional, Sequence
import uuid

import numpy as np

from fetchbench_protocol.audit import (
    ExactAuditor,
    classify_failure_bucket,
    format_summary_table,
    resolve_robot_collision_meshes,
    summarize_tasks,
)
from fetchbench_protocol.constants import (
    AUDIT_POLICY,
    DEFAULT_AUDITOR_MESH_SOURCE,
    FREE_SPACE_GOAL_POSES,
    FR3_LINK_OBJ_FILES,
    FR3_Q_MAX,
    FR3_Q_MIN,
    FR3_V_MAX,
    GOAL_MATCH_TOLERANCES,
    LOCKED_SIM_INVARIANTS,
    PROTOCOL_VERSION,
    PUBLIC_SCENES,
    UPSTREAM_LOCK,
    _core,
    resolve_core_shared_lib,
)
from fetchbench_protocol.planner import CallablePlanner, Planner, RpcPlannerClient, RpcServer
from fetchbench_protocol.runtime.backend import DryRunSimBackend, SimBackend
from fetchbench_protocol.submission import collect_hardware_info, write_submission_bundle
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    GraspPose,
    IsolationMode,
    ObservationKind,
    ProposeGraspsRequest,
    ProposeGraspsResult,
    RetrievalRequest,
    RetrievalResult,
    RetimeProfile,
    Track,
    parse_observation_kind,
    parse_track,
)
from fetchbench_protocol.wire import (
    encode_approach_request,
    encode_propose_request,
    encode_retrieval_request,
    validate_partial_egress,
)

IG_WORKER_PATH = Path(__file__).resolve().parent / "ig_worker.py"


@dataclass
class EvalReport:
    """Structured result returned by `fetchbench_protocol.evaluate(...)`."""

    meta: dict[str, Any]
    tasks: list[dict[str, Any]]
    summary: dict[str, Any]
    sim_invariants: dict[str, Any]
    trajectories: dict[str, np.ndarray] = field(default_factory=dict)
    phases_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    partial_egress_log: Optional[dict[str, Any]] = None
    replay_bundle: Optional[dict[str, Any]] = None
    output_dir: Optional[Path] = None

    def table(self, title: Optional[str] = None) -> str:
        t = title or f"FetchBench++ {self.meta.get('method_name', 'method')} [{self.meta.get('observation', '?')}]"
        return format_summary_table(self.summary, title=t)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta,
            "summary": self.summary,
            "sim_invariants": self.sim_invariants,
            "tasks": self.tasks,
        }

    def save_submission(
        self,
        output_dir: str | Path,
        *,
        sign_key: Optional[tuple[str, str | Path]] = None,
    ) -> dict[str, Any]:
        out = Path(output_dir).resolve()
        summary = write_submission_bundle(
            out,
            meta=self.meta,
            tasks=self.tasks,
            trajectories=self.trajectories,
            phases_evidence=self.phases_evidence,
            sim_invariants=self.sim_invariants,
            partial_egress_log=self.partial_egress_log,
            replay_bundle=self.replay_bundle,
            sign_key=sign_key,
        )
        self.output_dir = out
        return summary

    def export_video(
        self,
        output_path: str | Path = "replay.mp4",
        *,
        task: Optional[str] = None,
        camera: str = "cam_iso",
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        codec: str = "avc1",
        overlay_hud: bool = True,
        robot_description_dir: Optional[str | Path] = None,
    ) -> Path:
        """Export a 1080P H.264 MP4 (or GIF) replay video directly from this EvalReport."""
        from fetchbench_protocol.viz import export_video as _export_video

        if self.output_dir is not None and (self.output_dir / "per_task.json").is_file():
            return _export_video(
                self.output_dir,
                task=task,
                output_path=output_path,
                camera=camera,
                width=width,
                height=height,
                fps=fps,
                codec=codec,
                overlay_hud=overlay_hud,
                robot_description_dir=robot_description_dir,
            )
        with tempfile.TemporaryDirectory(prefix="fb_vid_") as td:
            self.save_submission(td)
            return _export_video(
                td,
                task=task,
                output_path=output_path,
                camera=camera,
                width=width,
                height=height,
                fps=fps,
                codec=codec,
                overlay_hud=overlay_hud,
                robot_description_dir=robot_description_dir,
            )


# ---------------------------------------------------------------------------
# Internal helpers: scene plan, retiming, synthetic fallback meshes, endpoints
# ---------------------------------------------------------------------------

def _resolve_scene_plan(
    scenes: str | Sequence[str] | dict[str, Sequence[int]],
) -> list[tuple[str, list[int]]]:
    if isinstance(scenes, str):
        key = scenes.strip().lower()
        if key == "public52":
            return [(s, [0, 1, 2, 3]) for s in PUBLIC_SCENES]
        if key in ("smoke4", "dev4"):
            return [(PUBLIC_SCENES[0], [0, 1, 2, 3])]
        if key in ("smoke1", "dev1"):
            return [(PUBLIC_SCENES[0], [0])]
        return [(scenes, [0, 1, 2, 3])]
    if isinstance(scenes, dict):
        return [(str(s), [int(i) for i in tids]) for s, tids in scenes.items()]
    return [(str(s), [0, 1, 2, 3]) for s in scenes]


def _measured_parts(
    elapsed_ms: float,
    prep_ms: float,
    build_ms: float,
    ik_ms: float,
    remaining_ms: float,
) -> np.ndarray:
    wall = min(max(0.0, float(elapsed_ms)), max(0.0, float(remaining_ms)))
    b_tot = min(max(0.0, float(prep_ms) + max(0.0, float(build_ms))), wall)
    ik_tot = min(max(0.0, float(ik_ms)), max(0.0, wall - b_tot))
    plan_tot = max(0.0, wall - b_tot - ik_tot)
    return np.array([b_tot, ik_tot, plan_tot, wall], dtype=np.float64)


def _retime_path(path: np.ndarray, profile: RetimeProfile) -> np.ndarray:
    inv = LOCKED_SIM_INVARIANTS
    p = np.ascontiguousarray(path, dtype=np.float64).reshape(-1, 7)
    max_frames = int(AUDIT_POLICY["max_frames_per_phase"])
    if profile == RetimeProfile.COSINE_LEGACY:
        max_step = float(np.min(FR3_V_MAX)) * float(inv["velocity_scale"]) * float(inv["motion_interpolation_dt"])
        return np.ascontiguousarray(
            _core.retime_cosine_legacy(
                p,
                max_step_rad=max_step,
                num_step_repeat=int(inv["num_step_repeat_per_plan_dt"]),
                max_frames=max_frames,
            ),
            dtype="<f4",
        )
    return np.ascontiguousarray(
        _core.retime_official(
            p,
            velocity_scale=float(inv["velocity_scale"]),
            acceleration_scale=float(inv["acceleration_scale"]),
            dt=float(inv["motion_interpolation_dt"]),
            hold_steps=int(inv["stabilize_hold_steps"]),
            num_step_repeat=int(inv["num_step_repeat_per_plan_dt"]),
            max_frames=max_frames,
        ),
        dtype="<f4",
    )


def _write_box_obj(path: Path, extents: tuple[float, float, float], center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    hx, hy, hz = 0.5 * extents[0], 0.5 * extents[1], 0.5 * extents[2]
    cx, cy, cz = center
    verts = [
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ]
    faces = [
        (1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5), (3, 4, 8), (3, 8, 7),
        (1, 5, 8), (1, 8, 4), (2, 3, 7), (2, 7, 6),
    ]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_SYNTHETIC_MESH_DIR: Optional[Path] = None


def _get_synthetic_fr3_meshes() -> dict[str, str]:
    """Lightweight approximate FR3 link OBJs for zero-asset CI dry-runs ONLY (verify_hashes=False)."""
    global _SYNTHETIC_MESH_DIR
    if _SYNTHETIC_MESH_DIR is None or not (_SYNTHETIC_MESH_DIR / "link0.obj").is_file():
        d = Path(tempfile.mkdtemp(prefix="fb_synth_fr3_"))
        specs = {
            "link0.obj": ((0.12, 0.12, 0.12), (0.0, 0.0, 0.065)),
            "link1.obj": ((0.09, 0.09, 0.18), (0.0, 0.0, -0.09)),
            "link2.obj": ((0.09, 0.09, 0.16), (0.0, -0.08, 0.0)),
            "link3.obj": ((0.09, 0.09, 0.16), (0.02, 0.0, -0.08)),
            "link4.obj": ((0.09, 0.09, 0.14), (-0.02, 0.05, 0.0)),
            "link5.obj": ((0.08, 0.08, 0.22), (0.0, 0.03, -0.14)),
            "link6.obj": ((0.08, 0.08, 0.10), (0.04, 0.0, 0.0)),
            "link7.obj": ((0.07, 0.07, 0.08), (0.0, 0.0, 0.05)),
            "hand.obj": ((0.04, 0.18, 0.05), (0.0, 0.0, 0.03)),
            "finger_4part.obj": ((0.02, 0.015, 0.05), (0.0, 0.01, 0.028)),
        }
        for fname, (ext, ctr) in specs.items():
            _write_box_obj(d / fname, ext, ctr)
        _SYNTHETIC_MESH_DIR = d
    return {link: str(_SYNTHETIC_MESH_DIR / fname) for link, fname in FR3_LINK_OBJ_FILES.items()}


def _build_auditor(
    robot_description_dir: Optional[str | Path],
    evaluator_root: Optional[str | Path],
    *,
    mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
    allow_synthetic_fallback: bool = True,
) -> tuple[ExactAuditor, bool]:
    candidates: list[Path] = []
    if robot_description_dir is not None:
        candidates.append(Path(robot_description_dir))
    env_dir = os.environ.get("FETCHBENCH_ROBOT_DESCRIPTION_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if evaluator_root is not None:
        er = Path(evaluator_root)
        candidates.extend([
            er / "FetchBench" / "InfiniGym" / "assets" / "urdf" / "franka_description",
            er / "FetchBench" / "InfiniGym" / "assets" / "franka_description",
            er / "assets" / "urdf" / "franka_description",
            er / "assets" / "franka_description",
        ])

    for cand in candidates:
        try:
            mesh_map = resolve_robot_collision_meshes(cand, mesh_source=mesh_source)
            return ExactAuditor(mesh_map, mesh_source=mesh_source, verify_hashes=True), True
        except FileNotFoundError:
            continue

    if mesh_source == "fetchbench_collision_coacd":
        mesh_map = resolve_robot_collision_meshes(None, mesh_source=mesh_source)
        return ExactAuditor(mesh_map, mesh_source=mesh_source, verify_hashes=True), True

    if allow_synthetic_fallback:
        return ExactAuditor(_get_synthetic_fr3_meshes(), mesh_source=mesh_source, verify_hashes=False), False

    raise FileNotFoundError(
        f"Official FetchBench FR3 meshes for mesh_source={mesh_source!r} not found. "
        "Pass robot_description_dir=... or set FETCHBENCH_ROBOT_DESCRIPTION_DIR."
    )


def _fork_safe_for_subprocess() -> bool:
    """Return True if Linux fork() is safe (single-threaded enough & CUDA not yet initialized)."""
    if sys.platform != "linux":
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_initialized():
                return False
        except Exception:
            pass
    return True


def _serve_planner_in_child(
    planner: Planner,
    sock_path_str: str,
    cuda_visible_devices: Optional[str] = None,
) -> None:
    if cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    srv = RpcServer(planner, unix_socket=Path(sock_path_str), serialize_planning=True)
    srv.start(background=False)


def _parse_gpu_list(planner_gpus: Optional[str | Sequence[str | int]]) -> Optional[list[str]]:
    """Normalize GPU spec ('0,1,2', '0,0,0', [0, 1], None) into a list of GPU selector strings."""
    if planner_gpus is None:
        return None
    if isinstance(planner_gpus, str):
        parts = [p.strip() for p in planner_gpus.split(",") if p.strip()]
        return parts or None
    parts = [str(p).strip() for p in planner_gpus if str(p).strip()]
    return parts or None


def _is_spec_sequence(spec: Any) -> bool:
    """True when `spec` is a sequence of planner specs (excluding `(approach_fn, retrieval_fn)` pair)."""
    if not isinstance(spec, (list, tuple)):
        return False
    if isinstance(spec, tuple) and len(spec) == 2 and all(callable(x) for x in spec):
        return False
    return True


def _is_external_endpoint(spec: Any) -> bool:
    """True when `spec` refers to a single pre-running external RPC server (`host:port` or UDS)."""
    if isinstance(spec, Path):
        return True
    if isinstance(spec, str):
        if spec.startswith("unix://"):
            return True
        if ":" in spec and not spec.startswith("docker://"):
            _left, right = spec.rsplit(":", 1)
            return right.isdigit()
    return False


class _PlannerHandle:
    """Unified handle abstracting in-process Planner, real OS subprocess RPC, external TCP/UDS, or Docker."""

    def __init__(
        self,
        spec: Any,
        *,
        isolation: IsolationMode,
        require_rpc: bool,
        work_dir: Path,
        label: str = "planner",
        use_binary: bool = True,
        docker_gpus: Optional[str] = "all",
        cuda_visible_devices: Optional[str] = None,
    ) -> None:
        self.isolation = isolation
        self.isolation_effective = isolation.value
        self.label = label
        self.use_binary = use_binary
        self.cuda_visible_devices = str(cuda_visible_devices) if cuda_visible_devices is not None else None
        self._planner: Optional[Planner] = None
        self._server: Optional[RpcServer] = None
        self._mp_proc: Optional[multiprocessing.Process] = None
        self._popen: Optional[subprocess.Popen] = None
        self._sock_path: Optional[Path] = None
        self._client: Optional[RpcPlannerClient] = None
        self._docker_container: Optional[str] = None
        self._docker_network: Optional[str] = None
        self.endpoint_dict: Optional[dict[str, Any]] = None
        self.handshake: dict[str, Any] = {}

        if isinstance(spec, tuple) and len(spec) == 2 and all(callable(x) for x in spec):
            spec = CallablePlanner(approach=spec[0], retrieval=spec[1], name=label)

        if isinstance(spec, Planner):
            self._planner = spec
            if require_rpc or isolation == IsolationMode.SUBPROCESS:
                sock_path = work_dir / f"{label}_{uuid.uuid4().hex[:8]}.sock"
                self._sock_path = sock_path
                # Use a TRUE separate OS child process for isolation="subprocess" when safe!
                if isolation == IsolationMode.SUBPROCESS and _fork_safe_for_subprocess():
                    ctx = multiprocessing.get_context("fork")
                    self._mp_proc = ctx.Process(
                        target=_serve_planner_in_child,
                        args=(spec, str(sock_path), self.cuda_visible_devices),
                        daemon=True,
                    )
                    self._mp_proc.start()
                    self._wait_for_unix_socket(sock_path, timeout_s=30.0)
                    self._client = RpcPlannerClient(unix_socket=sock_path, use_binary=use_binary)
                    self.endpoint_dict = {"type": "unix", "path": str(sock_path)}
                    self.handshake = self._client.ping()
                    self.isolation_effective = "fork_process"
                else:
                    self._server = RpcServer(spec, unix_socket=sock_path, serialize_planning=True)
                    self._server.start(background=True)
                    self._client = RpcPlannerClient(unix_socket=sock_path, use_binary=use_binary)
                    self.endpoint_dict = {"type": "unix", "path": str(sock_path)}
                    self.handshake = self._client.ping()
                    self.isolation_effective = "thread_rpc"
            else:
                spec.warmup()
                self.handshake = {"protocol_version": PROTOCOL_VERSION, "readiness": True, "source": spec.identity()}
                self.isolation_effective = "in_process"
        elif isinstance(spec, Path) or (isinstance(spec, str) and spec.startswith("unix://")):
            p = Path(spec[7:]) if isinstance(spec, str) else spec
            self._client = RpcPlannerClient(unix_socket=p, use_binary=use_binary)
            self.endpoint_dict = {"type": "unix", "path": str(p)}
            self.handshake = self._client.ping()
            self.isolation_effective = "external_unix"
        elif isinstance(spec, str) and (spec.startswith("docker://") or isolation == IsolationMode.DOCKER):
            image = spec[len("docker://") :] if spec.startswith("docker://") else spec
            eff_docker_gpus = (
                f"device={self.cuda_visible_devices}" if self.cuda_visible_devices is not None else docker_gpus
            )
            self._start_docker(image, docker_gpus=eff_docker_gpus)
            self.isolation_effective = "docker"
        elif isinstance(spec, str) and ":" in spec:
            left, right = spec.rsplit(":", 1)
            if right.isdigit():
                port = int(right)
                self._client = RpcPlannerClient(host=left, port=port, use_binary=use_binary)
                self.endpoint_dict = {"type": "tcp", "host": left, "port": port}
                self.handshake = self._client.ping()
                self.isolation_effective = "external_tcp"
            else:
                # Module import path "pkg.mod:Factory" -> 100% clean OS subprocess!
                sock_path = work_dir / f"{label}_{uuid.uuid4().hex[:8]}.sock"
                self._sock_path = sock_path
                env = os.environ.copy()
                if self.cuda_visible_devices is not None:
                    env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
                self._popen = subprocess.Popen(
                    [sys.executable, "-m", "fetchbench_protocol._serve_worker", spec, str(sock_path)],
                    env=env,
                )
                self._wait_for_unix_socket(sock_path, timeout_s=30.0)
                self._client = RpcPlannerClient(unix_socket=sock_path, use_binary=use_binary)
                self.endpoint_dict = {"type": "unix", "path": str(sock_path)}
                self.handshake = self._client.ping()
                self.isolation_effective = "os_subprocess"
        else:
            raise TypeError(
                f"Unsupported planner specification for {label}: {type(spec).__name__!r}. "
                "Expected Planner, zero-arg factory, sequence of specs, (approach_fn, retrieval_fn), "
                "'pkg.mod:Class', 'host:port', unix Path, or 'docker://image'."
            )

    def _wait_for_unix_socket(self, sock_path: Path, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if sock_path.exists():
                return
            if self._mp_proc is not None and not self._mp_proc.is_alive():
                raise RuntimeError(f"Planner child process exited early with code {self._mp_proc.exitcode}")
            if self._popen is not None and self._popen.poll() is not None:
                raise RuntimeError(f"Planner subprocess exited early with code {self._popen.returncode}")
            time.sleep(0.02)
        raise TimeoutError(f"Planner worker did not open socket {sock_path} within {timeout_s}s")

    def _start_docker(self, image: str, *, docker_gpus: Optional[str] = "all") -> None:
        docker_bin = shutil.which("docker")
        if docker_bin is None:
            raise RuntimeError("isolation='docker' requested but 'docker' binary is not installed")
        tag = uuid.uuid4().hex[:10]
        net_name = f"fb_internal_{tag}"
        ctr_name = f"fb_planner_{tag}"
        # Zero-egress internal Docker network (blocks all outbound internet access!)
        subprocess.run([docker_bin, "network", "create", "--internal", net_name], check=True, capture_output=True)
        self._docker_network = net_name
        cmd = [
            docker_bin, "run", "-d", "--rm",
            "--name", ctr_name,
            "--network", net_name,
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=2g",
        ]
        if docker_gpus:
            cmd.extend(["--gpus", str(docker_gpus)])
        cmd.append(image)
        subprocess.run(cmd, check=True, capture_output=True)
        self._docker_container = ctr_name

        ctr_ip = subprocess.check_output(
            [docker_bin, "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", ctr_name],
            text=True,
        ).strip()
        if not ctr_ip:
            self.close()
            raise RuntimeError(f"Failed to obtain internal IP for Docker container {ctr_name}")
        self._client = RpcPlannerClient(host=ctr_ip, port=18901, use_binary=self.use_binary)
        self.endpoint_dict = {"type": "tcp", "host": ctr_ip, "port": 18901}

        deadline = time.monotonic() + 60.0
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            try:
                self.handshake = self._client.ping(timeout_s=3.0)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(0.5)
        self.close()
        raise RuntimeError(f"Docker planner container {image!r} did not pass ping handshake: {last_err}")

    def propose_grasps(self, req: ProposeGraspsRequest) -> tuple[ProposeGraspsResult, Optional[dict[str, Any]], float]:
        if self._client is not None:
            return self._client.propose_grasps(req)
        assert self._planner is not None
        t0 = time.perf_counter()
        egress = (
            validate_partial_egress("propose_grasps", encode_propose_request(req))
            if req.observation.kind == ObservationKind.PARTIAL_PC
            else None
        )
        res = self._planner.propose_grasps(req)
        return res, egress, (time.perf_counter() - t0) * 1000.0

    def plan_approach(self, req: ApproachRequest) -> tuple[ApproachResult, Optional[dict[str, Any]], float]:
        if self._client is not None:
            return self._client.plan_approach(req)
        assert self._planner is not None
        t0 = time.perf_counter()
        egress = (
            validate_partial_egress("approach", encode_approach_request(req))
            if req.observation.kind == ObservationKind.PARTIAL_PC
            else None
        )
        res = self._planner.plan_approach(req)
        return res, egress, (time.perf_counter() - t0) * 1000.0

    def plan_retrieval(self, req: RetrievalRequest) -> tuple[RetrievalResult, Optional[dict[str, Any]], float]:
        if self._client is not None:
            return self._client.plan_retrieval(req)
        assert self._planner is not None
        t0 = time.perf_counter()
        egress = (
            validate_partial_egress("retrieval", encode_retrieval_request(req))
            if req.observation.kind == ObservationKind.PARTIAL_PC
            else None
        )
        res = self._planner.plan_retrieval(req)
        return res, egress, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if self._client is not None and (self._mp_proc is not None or self._popen is not None):
            self._client.shutdown()
        if self._mp_proc is not None:
            self._mp_proc.join(timeout=3.0)
            if self._mp_proc.is_alive():
                self._mp_proc.terminate()
                self._mp_proc.join(timeout=2.0)
            self._mp_proc = None
        if self._popen is not None:
            try:
                self._popen.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._popen.terminate()
                self._popen.wait(timeout=2.0)
            self._popen = None
        if self._server is not None:
            self._server.stop()
            self._server = None
        elif self._planner is not None and self.isolation_effective == "in_process":
            try:
                self._planner.close()
            except Exception:
                pass
            self._planner = None
        if self._sock_path is not None and self._sock_path.exists():
            try:
                self._sock_path.unlink()
            except OSError:
                pass
        if self._docker_container is not None:
            subprocess.run(["docker", "rm", "-f", self._docker_container], capture_output=True)
            self._docker_container = None
        if self._docker_network is not None:
            subprocess.run(["docker", "network", "rm", self._docker_network], capture_output=True)
            self._docker_network = None


class _PlannerPool:
    """Thread-safe pool of independent `_PlannerHandle` slots eliminating global single-lock contention.

    Each handle is leased exclusively by at most one simulation worker thread at a time, preserving
    strict thread safety for stateful GPU planners (CUDA graphs, ESDF caches, single-threaded RPC servers)
    while allowing `N` independent planner workers (multi-GPU, multi-subprocess, or endpoint pools) to
    execute tail-latency planning calls concurrently.
    """

    def __init__(
        self,
        spec: Any,
        *,
        isolation: IsolationMode,
        require_rpc: bool,
        work_dir: Path,
        label: str = "planner",
        use_binary: bool = True,
        docker_gpus: Optional[str] = "all",
        planner_workers: Optional[int] = None,
        planner_gpus: Optional[str | Sequence[str | int]] = None,
    ) -> None:
        gpu_list = _parse_gpu_list(planner_gpus)
        specs: list[Any]

        if _is_spec_sequence(spec):
            specs = list(spec)
            if not specs:
                raise ValueError(f"{label} sequence must contain at least one planner specification")
            if planner_workers is not None and int(planner_workers) != len(specs):
                raise ValueError(
                    f"{label} received {len(specs)} explicit specs, which conflicts with planner_workers={planner_workers}"
                )
            n_slots = len(specs)
        else:
            if planner_workers is not None:
                n_slots = int(planner_workers)
                if n_slots < 1:
                    raise ValueError(f"planner_workers must be >= 1, got {planner_workers}")
            elif gpu_list is not None:
                n_slots = len(gpu_list)
            else:
                n_slots = 1

            if callable(spec) and not isinstance(spec, Planner):
                specs = [spec() for _ in range(n_slots)]
            elif isinstance(spec, Planner):
                if n_slots == 1:
                    specs = [spec]
                elif isolation == IsolationMode.SUBPROCESS and _fork_safe_for_subprocess():
                    specs = [spec] * n_slots
                else:
                    raise ValueError(
                        f"planner_workers={n_slots} (> 1) cannot safely share a single stateful {type(spec).__name__} "
                        "instance across threads. Pass one of:\n"
                        "  - a list of independent Planner instances or RPC endpoints (`['127.0.0.1:18921', ...]`),\n"
                        "  - a zero-arg factory (`lambda: MyPlanner(...)`),\n"
                        "  - a module spec (`'pkg.mod:MyPlanner'`) for isolated OS subprocesses, or\n"
                        "  - `isolation='subprocess'` (before CUDA initialization)."
                    )
            elif _is_external_endpoint(spec):
                if n_slots > 1:
                    raise ValueError(
                        f"planner_workers={n_slots} (> 1) with a single external endpoint {spec!r} will still serialize "
                        "at the remote server. Pass a list of distinct endpoints instead, e.g. "
                        "['127.0.0.1:18921', '127.0.0.1:18922', ...]."
                    )
                specs = [spec]
            else:
                # Module spec 'pkg.mod:Class', 'docker://image', or (approach_fn, retrieval_fn)
                specs = [spec] * n_slots

        gpu_assignments: list[Optional[str]]
        if gpu_list is None:
            gpu_assignments = [None] * len(specs)
        elif len(gpu_list) == 1:
            gpu_assignments = [gpu_list[0]] * len(specs)
        elif len(gpu_list) == len(specs):
            gpu_assignments = list(gpu_list)
        else:
            raise ValueError(
                f"planner_gpus length ({len(gpu_list)}) must be 1 or match {label} worker count ({len(specs)})"
            )

        self.gpu_assignments: Optional[list[str]] = (
            [g for g in gpu_assignments if g is not None] if gpu_list is not None else None
        )
        self.shared_gpu_concurrency: bool = (
            bool(self.gpu_assignments is not None and len(self.gpu_assignments) > len(set(self.gpu_assignments)))
        )

        self._handles: list[_PlannerHandle] = []
        self._queue: queue.Queue[_PlannerHandle] = queue.Queue()
        try:
            for idx, (slot_spec, gpu_id) in enumerate(zip(specs, gpu_assignments)):
                slot_label = label if len(specs) == 1 else f"{label}_w{idx}"
                h = _PlannerHandle(
                    slot_spec,
                    isolation=isolation,
                    require_rpc=require_rpc,
                    work_dir=work_dir,
                    label=slot_label,
                    use_binary=use_binary,
                    docker_gpus=docker_gpus,
                    cuda_visible_devices=gpu_id,
                )
                self._handles.append(h)
                self._queue.put(h)
        except Exception:
            self.close()
            raise

    @property
    def size(self) -> int:
        return len(self._handles)

    @property
    def primary_handle(self) -> _PlannerHandle:
        return self._handles[0]

    @property
    def handshake(self) -> dict[str, Any]:
        return self._handles[0].handshake

    @property
    def isolation_effective(self) -> str:
        return self._handles[0].isolation_effective

    @contextmanager
    def lease(self) -> Iterator[_PlannerHandle]:
        """Acquire exclusive access to one free planner slot and return it upon exit."""
        handle = self._queue.get()
        try:
            yield handle
        finally:
            self._queue.put(handle)

    def close(self) -> None:
        for h in self._handles:
            try:
                h.close()
            except Exception:
                pass
        self._handles.clear()


# ---------------------------------------------------------------------------
# Engine-agnostic Python SimBackend execution (single-scene worker for thread parallelism!)
# ---------------------------------------------------------------------------

def _run_one_scene_on_backend(
    sim: SimBackend,
    scene_name: str,
    task_ids: list[int],
    *,
    planner_pool: _PlannerPool,
    grasp_pool: Optional[_PlannerPool],
    auditor: ExactAuditor,
    track: Track,
    obs_kind: ObservationKind,
    budget_s: float,
    retime_profile: RetimeProfile,
    candidate_limit: int,
    permitted_joint_goals: Optional[np.ndarray],
    record_replay: bool,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    budget_ms = float(budget_s) * 1000.0
    pre_off = float(LOCKED_SIM_INVARIANTS["pre_grasp_offset"])
    pos_tol = float(GOAL_MATCH_TOLERANCES["pose_pos_m"])
    rot_tol = float(GOAL_MATCH_TOLERANCES["pose_rot_rad"])
    joint_tol = float(GOAL_MATCH_TOLERANCES["joint_rad"])
    limit_tol = float(AUDIT_POLICY["joint_limit_tol_rad"])

    tasks_out: list[dict[str, Any]] = []
    trajectories: dict[str, np.ndarray] = {}
    phases_evidence: dict[str, dict[str, Any]] = {}
    egress_tasks: dict[str, Any] = {}
    replay_arrays: dict[str, np.ndarray] = {}
    replay_manifest: dict[str, Any] = {}

    num_tasks = max(4, (max(task_ids) + 1) if task_ids else 4)
    sim.load_scene(scene_name, num_tasks, obs_kind)

    for task_id in task_ids:
        init_state = sim.reset_task(task_id)
        q_init = np.asarray(init_state.q_init, dtype=np.float64).reshape(7)
        query_id = uuid.uuid4().hex
        parts_acc = np.zeros(4, dtype=np.float64)
        task_egress: dict[str, Any] = {}
        grasp_diag: Optional[dict[str, Any]] = None
        permitted_goal_scores: Optional[np.ndarray] = None

        # --- Observe Approach ---
        t_began = time.perf_counter()
        obs_app = sim.observe_approach(obs_kind)
        prep_obs_ms = (time.perf_counter() - t_began) * 1000.0

        # --- Phase 0 (Track B): propose_grasps ---
        if track == Track.MOTION_PLANNING:
            permitted_goals = np.asarray(init_state.ga_grasps_pq7, dtype=np.float64).reshape(-1, 7)
        elif track == Track.GRASP_PLANNING:
            assert grasp_pool is not None
            rem0 = max(0.0, budget_ms - parts_acc[3])
            req0 = ProposeGraspsRequest(
                query_id=query_id,
                observation=obs_app,
                q_start=q_init.copy(),
                deadline_ms=max(0.0, rem0 - prep_obs_ms),
                candidate_limit=candidate_limit,
            )
            with grasp_pool.lease() as gh:
                res0, eg0, call0_ms = gh.propose_grasps(req0)
            if obs_kind == ObservationKind.PARTIAL_PC:
                task_egress["propose_grasps"] = eg0
            el0 = prep_obs_ms + call0_ms
            parts_acc += _measured_parts(el0, prep_obs_ms, res0.build_ms, 0.0, rem0)

            cands = res0.candidates[:candidate_limit] if (el0 <= rem0 and res0.candidates) else []
            raw_scores = res0.scores[: len(cands)] if (res0.scores is not None and cands) else None
            valid_pq, valid_sc = [], []
            for ci, g in enumerate(cands):
                R = np.asarray(g.rotation, dtype=np.float64).reshape(1, 3, 3)
                if _core.check_so3_batch(R, tol=1e-3)["ok"]:
                    valid_pq.append(g.to_pq7_wxyz())
                    if raw_scores is not None and ci < len(raw_scores):
                        valid_sc.append(float(raw_scores[ci]))
            grasp_diag = {"n_proposed": int(len(cands)), "n_so3_valid": int(len(valid_pq))}
            permitted_goals = np.asarray(valid_pq, dtype=np.float64).reshape(-1, 7) if valid_pq else np.zeros((0, 7), dtype=np.float64)
            if len(valid_sc) == len(valid_pq) and len(valid_sc) > 0:
                permitted_goal_scores = np.asarray(valid_sc, dtype=np.float64)
            prep_obs_ms = 0.0
        else:
            permitted_goals = np.zeros((0, 7), dtype=np.float64)

        # --- Phase 1: Approach ---
        start_valid = bool(_core.check_limits(q_init[None, :], tol=limit_tol))
        if track == Track.MOTION_PLANNING and len(permitted_goals) == 0:
            start_valid = False

        rem_app = max(0.0, budget_ms - parts_acc[3])
        observable_app = (obs_kind != ObservationKind.PARTIAL_PC) or (len(obs_app.scene_xyz) > 0)

        app_res = ApproachResult(found=False, reason="start_invalid" if not start_valid else "timeout")
        el_app = prep_obs_ms
        if obs_kind == ObservationKind.PARTIAL_PC:
            task_egress["approach"] = None

        if start_valid and observable_app and prep_obs_ms < rem_app:
            if track == Track.GRASP_PLANNING and len(permitted_goals) == 0:
                app_res = ApproachResult(found=False, reason="no_valid_grasps")
            else:
                req_app = ApproachRequest(
                    query_id=query_id,
                    track=track,
                    observation=obs_app,
                    q_start=q_init.copy(),
                    permitted_goals=permitted_goals,
                    deadline_ms=float(rem_app - prep_obs_ms),
                    permitted_goal_scores=permitted_goal_scores,
                )
                with planner_pool.lease() as ph:
                    app_res, eg_app, call_app_ms = ph.plan_approach(req_app)
                el_app = prep_obs_ms + call_app_ms
                if obs_kind == ObservationKind.PARTIAL_PC:
                    task_egress["approach"] = eg_app

        parts_acc += _measured_parts(el_app, prep_obs_ms, app_res.build_ms, app_res.ik_ms, rem_app)
        if el_app > rem_app:
            app_res = ApproachResult(found=False, reason="timeout")

        app_found = False
        app_audit_report = None
        cmds_app: Optional[np.ndarray] = None
        app_key = f"{scene_name}__t{task_id}__approach"

        if app_res.found and app_res.path is not None:
            path_a = np.asarray(app_res.path, dtype=np.float64).reshape(-1, 7)
            if (
                len(path_a) >= 2
                and _core.check_limits(path_a, tol=limit_tol)
                and np.allclose(path_a[0], q_init, atol=joint_tol, rtol=0.0)
            ):
                goal_ok = True
                if track in (Track.MOTION_PLANNING, Track.GRASP_PLANNING):
                    idx = app_res.candidate_index
                    goal_ok = (
                        type(idx) is int
                        and 0 <= idx < len(permitted_goals)
                        and _core.match_pose_goal(
                            path_a[-1], permitted_goals[idx : idx + 1], pre_off, pos_tol, rot_tol
                        )
                        == 0
                    )
                elif track == Track.JOINT_GRASP_MOTION and app_res.grasp is not None:
                    rot_ok = bool(_core.check_so3_batch(app_res.grasp.rotation[None, :, :], tol=1e-3)["ok"])
                    goal_ok = rot_ok and (
                        _core.match_pose_goal(
                            path_a[-1], app_res.grasp.to_pq7_wxyz()[None, :], pre_off, pos_tol, rot_tol
                        )
                        == 0
                    )
                if goal_ok:
                    cmds_app = _retime_path(path_a, retime_profile)
                    trajectories[app_key] = cmds_app
                    phases_evidence[app_key] = {
                        "q_start": q_init.tolist(),
                        "q_goal": cmds_app[-1].astype(float).tolist(),
                        "command_sha256": _core.command_sha256(cmds_app),
                    }
                    app_found = True

        # --- Execute Approach, Grasp, Retract & Retrieval (concurrent across workers!) ---
        app_e_ok = True
        grasp_ok = False
        retract_ok = False
        ret_found = False
        ret_reason = "not_reached"
        ret_audit_report = None
        ret_key = f"{scene_name}__t{task_id}__retrieval"

        if not app_found:
            ev_fin = sim.eval_state()
        else:
            assert cmds_app is not None
            fingers_app = sim.execute_arm(cmds_app, gripper_state=0)
            ev_mid = sim.eval_state()
            app_e_ok = bool(ev_mid.e)

            app_audit_report = auditor.audit_phase(
                "approach",
                cmds_app,
                init_state.gt_static_scene,
                fingers=fingers_app,
            )

            grasp_out = sim.execute_grasp_sequence()
            grasp_ok = grasp_out.grasp_contact_ok
            retract_ok = grasp_out.retract_contact_ok

            # --- Phase 2: Retrieval ---
            t_ret0 = time.perf_counter()
            obs_ret, gctx_ret = sim.observe_retrieval(obs_kind, grasp_out)
            prep_ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            q_post = np.asarray(grasp_out.q_post, dtype=np.float64).reshape(7)
            rem_ret = max(0.0, budget_ms - parts_acc[3])
            ret_start_valid = bool(_core.check_limits(q_post[None, :], tol=limit_tol))
            observable_ret = (obs_kind != ObservationKind.PARTIAL_PC) or (
                len(obs_ret.scene_xyz) > 0 and len(obs_ret.goal_xyz) >= 4
            )

            ret_res = RetrievalResult(
                found=False,
                reason="unobservable_attachment" if not observable_ret else "timeout",
            )
            el_ret = prep_ret_ms
            if obs_kind == ObservationKind.PARTIAL_PC:
                task_egress["retrieval"] = None

            if ret_start_valid and observable_ret and prep_ret_ms < rem_ret:
                req_ret = RetrievalRequest(
                    query_id=query_id,
                    track=track,
                    observation=obs_ret,
                    q_start=q_post.copy(),
                    goal_poses_pq7=FREE_SPACE_GOAL_POSES.copy(),
                    grasp_context=gctx_ret,
                    deadline_ms=float(rem_ret - prep_ret_ms),
                    permitted_joint_goals=permitted_joint_goals,
                )
                with planner_pool.lease() as ph:
                    ret_res, eg_ret, call_ret_ms = ph.plan_retrieval(req_ret)
                el_ret = prep_ret_ms + call_ret_ms
                if obs_kind == ObservationKind.PARTIAL_PC:
                    task_egress["retrieval"] = eg_ret

            parts_acc += _measured_parts(el_ret, prep_ret_ms, ret_res.build_ms, ret_res.ik_ms, rem_ret)
            if el_ret > rem_ret:
                ret_res = RetrievalResult(found=False, reason="timeout")

            ret_reason = ret_res.reason
            if ret_res.found and ret_res.path is not None:
                path_r = np.asarray(ret_res.path, dtype=np.float64).reshape(-1, 7)
                pose_ok = _core.match_pose_goal(path_r[-1], FREE_SPACE_GOAL_POSES, 0.0, pos_tol, rot_tol) is not None
                joint_ok = (
                    permitted_joint_goals is not None
                    and _core.match_joint_goal(path_r[-1], permitted_joint_goals, joint_tol) is not None
                )
                if (
                    len(path_r) >= 2
                    and _core.check_limits(path_r, tol=limit_tol)
                    and np.allclose(path_r[0], q_post, atol=joint_tol, rtol=0.0)
                    and (pose_ok or joint_ok)
                ):
                    cmds_ret = _retime_path(path_r, retime_profile)
                    trajectories[ret_key] = cmds_ret
                    phases_evidence[ret_key] = {
                        "q_start": q_post.tolist(),
                        "q_goal": cmds_ret[-1].astype(float).tolist(),
                        "command_sha256": _core.command_sha256(cmds_ret),
                    }
                    ret_found = True
                    fingers_ret = sim.execute_arm(cmds_ret, gripper_state=-1)
                    ret_audit_report = auditor.audit_phase(
                        "retrieval",
                        cmds_ret,
                        grasp_out.gt_static_scene_retrieval,
                        fingers=fingers_ret,
                        carried_mesh_path=grasp_out.carried_mesh_path,
                        carried_box_extents=grasp_out.carried_box_extents,
                        hand_from_object=grasp_out.hand_from_object_true,
                    )
                    ev_fin = sim.hold_and_eval()
                else:
                    ev_fin = sim.eval_state()
            else:
                ev_fin = sim.eval_state()

        app_col = bool(app_audit_report is not None and app_audit_report.col_steps > 0)
        ret_col = bool(ret_audit_report is not None and ret_audit_report.col_steps > 0)
        official_zxe = bool(ev_fin.official_zxe)
        fetch_zx = bool(ev_fin.fetch_zx)
        # FIX P0: StrictCF requires BOTH approach_e AND final e (consistent with 7-bucket classifier!)
        strict_cf = bool(official_zxe and app_e_ok and app_found and ret_found and (not app_col) and (not ret_col))

        bucket = classify_failure_bucket(
            evaluator_start_valid=start_valid,
            approach_found=app_found,
            approach_collision=app_col,
            approach_e_ok=app_e_ok,
            grasp_contact_ok=grasp_ok,
            retract_contact_ok=retract_ok,
            retrieval_found=ret_found,
            retrieval_collision=ret_col,
            final_e_ok=bool(ev_fin.e),
            strict_cf_success=strict_cf,
        )

        task_key = f"{scene_name}__t{task_id}"
        task_rec: dict[str, Any] = {
            "scene_name": scene_name,
            "task_id": int(task_id),
            "category": init_state.category,
            "official_zxe": official_zxe,
            "fetch_zx": fetch_zx,
            "strict_cf_success": strict_cf,
            "pure_approach_ok": bool(app_found),
            "pure_retrieval_ok": bool(ret_found),
            "app_gt_mesh_col": app_col,
            "ret_gt_mesh_col": ret_col,
            "auditor_mesh_source": auditor.mesh_source,
            "app_audit": app_audit_report.to_full_dict() if app_audit_report is not None else None,
            "ret_audit": ret_audit_report.to_full_dict() if ret_audit_report is not None else None,
            "eval_flags": {"z": bool(ev_fin.z), "x": bool(ev_fin.x), "e": bool(ev_fin.e), "approach_e": bool(app_e_ok)},
            "grasp_contact_ok": bool(grasp_ok),
            "retract_contact_ok": bool(retract_ok),
            "failure_bucket": bucket,
            "approach_reason": app_res.reason,
            "retrieval_reason": ret_reason,
            "build_ms": float(parts_acc[0]),
            "ik_ms": float(parts_acc[1]),
            "plan_ms": float(parts_acc[2]),
            "total_wall_ms": float(parts_acc[3]),
        }
        if grasp_diag is not None:
            task_rec["grasp_diag"] = grasp_diag
        if isinstance(init_state.gt_world_meta, dict) and "settle_diag" in init_state.gt_world_meta:
            task_rec["settle_diag"] = init_state.gt_world_meta["settle_diag"]
        tasks_out.append(task_rec)

        if obs_kind == ObservationKind.PARTIAL_PC:
            egress_tasks[task_key] = task_egress

        if record_replay:
            tr = sim.get_replay_trace()
            if tr is not None:
                replay_arrays[f"{task_key}__q"] = tr["q_actual"]
                if "obj_poses" in tr and tr["obj_poses"] is not None:
                    replay_arrays[f"{task_key}__obj"] = tr["obj_poses"]
                replay_arrays[f"{task_key}__phase"] = tr["phase_id"]
                replay_manifest[task_key] = {
                    k: v for k, v in tr.items() if k not in ("q_actual", "obj_poses", "phase_id")
                }

    return tasks_out, trajectories, phases_evidence, egress_tasks, replay_arrays, replay_manifest


def _run_sim_backend(
    sim_factory: Callable[[], SimBackend],
    *,
    shared_sim: Optional[SimBackend],
    planner_pool: _PlannerPool,
    grasp_pool: Optional[_PlannerPool],
    auditor: ExactAuditor,
    audit_verified: bool,
    scene_plan: list[tuple[str, list[int]]],
    track: Track,
    obs_kind: ObservationKind,
    budget_s: float,
    retime_profile: RetimeProfile,
    num_workers: int,
    candidate_limit: int,
    permitted_joint_goals: Optional[np.ndarray],
    record_replay: bool,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, dict[str, Any]], Optional[dict[str, Any]], Optional[dict[str, Any]], dict[str, Any]]:
    effective_workers = 1 if shared_sim is not None else max(1, min(int(num_workers), len(scene_plan)))
    sim_inv_ref: dict[str, Any] = {}

    def _worker(item: tuple[str, list[int]]):
        scene_name, tids = item
        sim = shared_sim if shared_sim is not None else sim_factory()
        try:
            res = _run_one_scene_on_backend(
                sim,
                scene_name,
                tids,
                planner_pool=planner_pool,
                grasp_pool=grasp_pool,
                auditor=auditor,
                track=track,
                obs_kind=obs_kind,
                budget_s=budget_s,
                retime_profile=retime_profile,
                candidate_limit=candidate_limit,
                permitted_joint_goals=permitted_joint_goals,
                record_replay=record_replay,
            )
            inv_local = dict(sim.sim_invariants())
            return res, inv_local
        finally:
            if shared_sim is None:
                sim.close()

    if effective_workers == 1:
        ordered_results = [_worker(item) for item in scene_plan]
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            ordered_results = list(pool.map(_worker, scene_plan))

    tasks_out: list[dict[str, Any]] = []
    trajectories: dict[str, np.ndarray] = {}
    phases_evidence: dict[str, dict[str, Any]] = {}
    partial_egress_log: Optional[dict[str, Any]] = {"policy": "partial-camera-fk-v2", "tasks": {}} if obs_kind == ObservationKind.PARTIAL_PC else None
    replay_arrays: dict[str, np.ndarray] = {}
    replay_manifest: dict[str, Any] = {}

    for (t_list, trajs, p_ev, eg_map, r_arr, r_man), inv_local in ordered_results:
        if not sim_inv_ref:
            sim_inv_ref = inv_local
        tasks_out.extend(t_list)
        trajectories.update(trajs)
        phases_evidence.update(p_ev)
        if partial_egress_log is not None:
            partial_egress_log["tasks"].update(eg_map)
        replay_arrays.update(r_arr)
        replay_manifest.update(r_man)

    sim_inv_ref["audit_robot_meshes_verified"] = bool(audit_verified)
    sim_inv_ref["auditor_mesh_source"] = str(auditor.mesh_source)
    sim_inv_ref["retime_profile"] = retime_profile.value
    sim_inv_ref["num_workers"] = int(effective_workers)
    sim_inv_ref["planner_workers"] = int(grasp_pool.size if grasp_pool is not None else planner_pool.size)
    if grasp_pool is not None:
        sim_inv_ref["motion_planner_workers"] = int(planner_pool.size)
    replay_bundle = {"arrays": replay_arrays, "manifest": replay_manifest} if (record_replay and replay_manifest) else None
    return tasks_out, trajectories, phases_evidence, partial_egress_log, replay_bundle, sim_inv_ref


# ---------------------------------------------------------------------------
# Official FetchBench Isaac Gym backend runner (multi-scene concurrent subprocesses!)
# ---------------------------------------------------------------------------

def _run_isaacgym_backend(
    *,
    evaluator_root: Path,
    ig_python: Path,
    planner_handle: _PlannerHandle,
    grasp_handle: Optional[_PlannerHandle],
    auditor: ExactAuditor,
    scene_plan: list[tuple[str, list[int]]],
    track: Track,
    obs_kind: ObservationKind,
    budget_s: float,
    retime_profile: RetimeProfile,
    work_dir: Path,
    ipc_dir: Path,
    strict_upstream_hash: bool,
    num_workers: int,
    candidate_limit: int,
    permitted_joint_goals: Optional[np.ndarray],
    record_replay: bool,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, dict[str, Any]], Optional[dict[str, Any]], Optional[dict[str, Any]], dict[str, Any]]:
    if not ig_python.is_file():
        raise FileNotFoundError(f"Isaac Gym Python interpreter not found: {ig_python}")
    if not (evaluator_root / "FetchBench" / "InfiniGym").is_dir():
        raise FileNotFoundError(f"Official FetchBench/InfiniGym directory not found under {evaluator_root}")

    core_so = str(resolve_core_shared_lib())
    effective_workers = max(1, min(int(num_workers), len(scene_plan)))
    planner_lock_path = str(ipc_dir / "planner.lock") if effective_workers > 1 else None

    def _run_scene_subproc(item: tuple[str, list[int]]) -> None:
        scene_name, task_ids = item
        job_cfg: dict[str, Any] = {
            "core_so_path": core_so,
            "upstream_lock": UPSTREAM_LOCK,
            "evaluator_root": str(evaluator_root.resolve()),
            "run_dir": str(work_dir.resolve()),
            "scene_name": scene_name,
            "num_tasks": max(4, (max(task_ids) + 1) if task_ids else 4),
            "task_indices": task_ids,
            "track": track.value,
            "observation_kind": obs_kind.value,
            "budget_s": float(budget_s),
            "retime_profile": retime_profile.value,
            "planner_endpoint": planner_handle.endpoint_dict,
            "grasp_endpoint": grasp_handle.endpoint_dict if grasp_handle is not None else None,
            "planner_lock_path": planner_lock_path,
            "strict_upstream_hash": bool(strict_upstream_hash),
            "candidate_limit": int(candidate_limit),
            "record_replay": bool(record_replay),
            "use_binary": True,
        }
        if permitted_joint_goals is not None:
            job_cfg["permitted_joint_goals"] = np.asarray(permitted_joint_goals, dtype=np.float64).reshape(-1, 7).tolist()
        job_path = work_dir / f"job_{scene_name}.json"
        job_path.write_text(json.dumps(job_cfg, indent=2) + "\n", encoding="utf-8")
        subprocess.run([str(ig_python), str(IG_WORKER_PATH), "--config", str(job_path)], check=True)

    if effective_workers == 1:
        for item in scene_plan:
            _run_scene_subproc(item)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            list(pool.map(_run_scene_subproc, scene_plan))

    inv_path = work_dir / "sim_invariants.json"
    sim_invariants: dict[str, Any] = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.is_file() else {}
    sim_invariants["audit_robot_meshes_verified"] = True
    sim_invariants["auditor_mesh_source"] = str(auditor.mesh_source)
    sim_invariants["num_workers"] = int(effective_workers)

    tasks_out: list[dict[str, Any]] = []
    trajectories: dict[str, np.ndarray] = {}
    phases_evidence: dict[str, dict[str, Any]] = {}
    partial_egress_log: Optional[dict[str, Any]] = {"policy": "partial-camera-fk-v2", "tasks": {}} if obs_kind == ObservationKind.PARTIAL_PC else None
    replay_arrays: dict[str, np.ndarray] = {}
    replay_manifest: dict[str, Any] = {}

    for scene_name, task_ids in scene_plan:
        for tid in task_ids:
            tdir = work_dir / "captures" / scene_name / f"t{tid}"
            rec = json.loads((tdir / "record.json").read_text(encoding="utf-8"))
            task_key = f"{scene_name}__t{tid}"
            app_key = f"{task_key}__approach"
            ret_key = f"{task_key}__retrieval"

            app_audit_report = None
            ret_audit_report = None
            with np.load(tdir / "commands.npz", allow_pickle=False) as cmd_npz, np.load(
                tdir / "gripper.npz", allow_pickle=False
            ) as grp_npz:
                if "approach" in cmd_npz.files:
                    cmds_a = np.ascontiguousarray(cmd_npz["approach"], dtype="<f4")
                    f_a = grp_npz["approach"] if "approach" in grp_npz.files else None
                    trajectories[app_key] = cmds_a
                    phases_evidence[app_key] = rec["phases"]["approach"]
                    app_audit_report = auditor.audit_phase("approach", cmds_a, rec["gt_static_approach"], fingers=f_a)
                if "retrieval" in cmd_npz.files:
                    cmds_r = np.ascontiguousarray(cmd_npz["retrieval"], dtype="<f4")
                    f_r = grp_npz["retrieval"] if "retrieval" in grp_npz.files else None
                    trajectories[ret_key] = cmds_r
                    phases_evidence[ret_key] = rec["phases"]["retrieval"]
                    ret_audit_report = auditor.audit_phase(
                        "retrieval",
                        cmds_r,
                        rec["gt_static_retrieval"],
                        fingers=f_r,
                        carried_mesh_path=str(rec.get("carried_mesh_path", "")),
                        hand_from_object=np.asarray(rec["hand_from_object_true"], dtype=np.float64)
                        if rec.get("hand_from_object_true") is not None
                        else None,
                    )

            if record_replay and (tdir / "rollout.npz").is_file():
                with np.load(tdir / "rollout.npz", allow_pickle=False) as rn:
                    replay_arrays[f"{task_key}__q"] = rn["q_actual"]
                    replay_arrays[f"{task_key}__obj"] = rn["obj_poses"]
                    replay_arrays[f"{task_key}__phase"] = rn["phase_id"]
                replay_manifest[task_key] = {
                    "scene_boxes": [s for s in rec.get("gt_static_retrieval", []) if "box_extents" in s],
                }

            app_col = bool(app_audit_report is not None and app_audit_report.col_steps > 0)
            ret_col = bool(ret_audit_report is not None and ret_audit_report.col_steps > 0)
            ef = rec["eval_flags"]
            app_e_ok = bool(ef["approach_e"])
            official_zxe = bool(ef["z"] and ef["x"] and ef["e"])
            fetch_zx = bool(ef["z"] and ef["x"])
            app_found = bool(rec["pure_approach_ok"])
            ret_found = bool(rec["pure_retrieval_ok"])
            strict_cf = bool(official_zxe and app_e_ok and app_found and ret_found and (not app_col) and (not ret_col))
            grasp_ok = bool(rec["grasp_contact_left"] and rec["grasp_contact_right"])
            retract_ok = bool(rec["retract_contact_left"] and rec["retract_contact_right"])

            bucket = classify_failure_bucket(
                evaluator_start_valid=bool(rec["evaluator_start_valid"]),
                approach_found=app_found,
                approach_collision=app_col,
                approach_e_ok=app_e_ok,
                grasp_contact_ok=grasp_ok,
                retract_contact_ok=retract_ok,
                retrieval_found=ret_found,
                retrieval_collision=ret_col,
                final_e_ok=bool(ef["e"]),
                strict_cf_success=strict_cf,
            )

            tm = rec["timing_ms"]
            t_out: dict[str, Any] = {
                "scene_name": scene_name,
                "task_id": int(tid),
                "category": rec["category"],
                "official_zxe": official_zxe,
                "fetch_zx": fetch_zx,
                "strict_cf_success": strict_cf,
                "pure_approach_ok": app_found,
                "pure_retrieval_ok": ret_found,
                "app_gt_mesh_col": app_col,
                "ret_gt_mesh_col": ret_col,
                "auditor_mesh_source": auditor.mesh_source,
                "app_audit": app_audit_report.to_full_dict() if app_audit_report is not None else None,
                "ret_audit": ret_audit_report.to_full_dict() if ret_audit_report is not None else None,
                "eval_flags": ef,
                "grasp_contact_ok": grasp_ok,
                "retract_contact_ok": retract_ok,
                "failure_bucket": bucket,
                "approach_reason": rec["approach_reason"],
                "retrieval_reason": rec["retrieval_reason"],
                "build_ms": float(tm[0]),
                "ik_ms": float(tm[1]),
                "plan_ms": float(tm[2]),
                "total_wall_ms": float(tm[3]),
            }
            if "grasp_diag" in rec:
                t_out["grasp_diag"] = rec["grasp_diag"]
            tasks_out.append(t_out)
            if partial_egress_log is not None and "partial_rpc" in rec:
                partial_egress_log["tasks"][task_key] = rec["partial_rpc"]

    replay_bundle = {"arrays": replay_arrays, "manifest": replay_manifest} if (record_replay and replay_manifest) else None
    return tasks_out, trajectories, phases_evidence, partial_egress_log, replay_bundle, sim_invariants


# ---------------------------------------------------------------------------
# Public One-Line Entrypoint: `fb.evaluate(...)`
# ---------------------------------------------------------------------------

def evaluate(
    planner: Any,
    *,
    track: str | Track = Track.MOTION_PLANNING,
    observation: str | ObservationKind = ObservationKind.MESH,
    budget_s: float = 60.0,
    scenes: str | Sequence[str] | dict[str, Sequence[int]] = "public52",
    backend: str | SimBackend = "mujoco",
    isolation: str | IsolationMode = IsolationMode.IN_PROCESS,
    retime_profile: str | RetimeProfile = RetimeProfile.OFFICIAL,
    motion_planner: Optional[Any] = None,
    num_workers: int = 1,
    planner_workers: Optional[int] = None,
    planner_gpus: Optional[str | Sequence[str | int]] = None,
    motion_planner_workers: Optional[int] = None,
    motion_planner_gpus: Optional[str | Sequence[str | int]] = None,
    record_replay: bool = False,
    render_mode: str = "none",  # "none" | "replay" | "live"
    assets_root: Optional[str | Path] = None,
    robot_description_dir: Optional[str | Path] = None,
    auditor_mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
    evaluator_root: Optional[str | Path] = None,
    ig_python: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    sign_key: Optional[tuple[str, str | Path]] = None,
    method_name: Optional[str] = None,
    submission_id: Optional[str] = None,
    strict_upstream_hash: bool = False,
    candidate_limit: int = 200,
    permitted_joint_goals: Optional[np.ndarray] = None,
    docker_gpus: Optional[str] = "all",
) -> EvalReport:
    """One-line FetchBench++ evaluation across all tracks, observation regimes, and backends.

    Concurrency & Multi-GPU Planner Pooling:
      - `num_workers`: parallel MuJoCo simulation worker threads (1 per scene).
      - `planner_workers` / `planner_gpus`: breaks single-lock planner serialization by maintaining a
        thread-safe pool of `K` independent planner slots (1 exclusive lease per slot). Works with:
          1) an explicit list of RPC endpoints or Planner instances: `planner=['127.0.0.1:18921', ...]`,
          2) a zero-arg factory `planner=lambda: MyPlanner()`,
          3) an isolated OS subprocess spec `planner='pkg.mod:MyPlanner'` with `planner_gpus='0,1,2,3'`
             (exclusive multi-GPU) or `planner_gpus='0,0,0'` (single-GPU dev sharding), or
          4) `isolation='subprocess'` (forked OS children before CUDA init).
      - Note on leaderboard timing fairness: exclusive 1-GPU-per-worker (`planner_gpus='0,1,2,3'`)
        gives linear wall-clock speedup with zero GPU contention; shared-GPU multi-worker
        (`planner_gpus='0,0,0'`) is flagged via `meta['shared_gpu_concurrency'] = True` for dev sweeps.

    Backends:
      - `"mujoco"`:   default MuJoCo 3.x/4.x C++ rigid-body backend (35 N official-aligned gripper, 0/52 drops, multi-worker CPU)
      - `"isaacgym"`: official FetchBench Isaac Gym anchor (`@ 2ed02606`)
      - `"dryrun"`:   deterministic zero-physics CI/smoke backend
      - `SimBackend`: any user-provided custom physics backend

    Visualization:
      - `render_mode="none"` (default): fastest headless evaluation
      - `render_mode="replay"` (or `record_replay=True`): zero-render rollout state capture for
        offline `report.export_video(...)` / `fb.replay(...)`
      - `render_mode="live"`: interactive live MuJoCo viewer (forces `num_workers=1`)
    """
    track_e = parse_track(track)
    obs_e = parse_observation_kind(observation)
    iso_e = IsolationMode(isolation) if isinstance(isolation, str) else isolation
    retime_e = RetimeProfile(retime_profile) if isinstance(retime_profile, str) else retime_profile
    scene_plan = _resolve_scene_plan(scenes)
    want_replay = bool(record_replay or render_mode == "replay")
    eff_workers = 1 if render_mode == "live" else max(1, int(num_workers))

    resolved_motion_planner: Any = motion_planner
    if track_e == Track.GRASP_PLANNING:
        if resolved_motion_planner is None:
            env_ep = os.environ.get("FETCHBENCH_TRACK_B_PLANNER_ENDPOINT", "").strip()
            resolved_motion_planner = env_ep if env_ep else "ompl_rrtconnect"
        if isinstance(resolved_motion_planner, str) and resolved_motion_planner.strip().lower() in (
            "ompl_rrtconnect",
            "rrt_connect",
            "rrtconnect",
        ):
            from fetchbench_protocol.planners.ompl_rrtconnect import OMPLRRTConnectPlanner

            _rob_dir = robot_description_dir
            _mesh_src = auditor_mesh_source
            resolved_motion_planner = lambda: OMPLRRTConnectPlanner(
                robot_description_dir=_rob_dir,
                mesh_source=_mesh_src,
            )

    b_str = backend.strip().lower() if isinstance(backend, str) else ""
    use_isaacgym = b_str == "isaacgym"
    is_mujoco = b_str == "mujoco"
    is_dryrun = b_str == "dryrun"
    if not (use_isaacgym or is_mujoco or is_dryrun or isinstance(backend, SimBackend)):
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'isaacgym', 'mujoco', 'dryrun', or SimBackend)")

    eval_root_p = Path(evaluator_root).resolve() if evaluator_root is not None else (
        Path(os.environ["FETCHBENCH_EVALUATOR_ROOT"]).resolve()
        if "FETCHBENCH_EVALUATOR_ROOT" in os.environ
        else None
    )
    ig_py_p = Path(ig_python).resolve() if ig_python is not None else (
        Path(os.environ["FETCHBENCH_IG_PYTHON"]).resolve()
        if "FETCHBENCH_IG_PYTHON" in os.environ
        else Path.home() / ".conda" / "envs" / "ig_py38" / "bin" / "python"
    )

    auditor, audit_verified = _build_auditor(
        robot_description_dir,
        eval_root_p,
        mesh_source=auditor_mesh_source,
        allow_synthetic_fallback=(not use_isaacgym),
    )

    tmp_ctx = tempfile.TemporaryDirectory(prefix="fb_eval_")
    ipc_dir = Path(tmp_ctx.name)
    work_dir = Path(output_dir).resolve() if output_dir is not None else ipc_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    main_pool: Optional[_PlannerPool] = None
    grasp_pool: Optional[_PlannerPool] = None

    try:
        if track_e == Track.GRASP_PLANNING:
            grasp_pool = _PlannerPool(
                planner,
                isolation=iso_e,
                require_rpc=use_isaacgym,
                work_dir=ipc_dir,
                label="grasp_planner",
                docker_gpus=docker_gpus,
                planner_workers=planner_workers,
                planner_gpus=planner_gpus,
            )
            main_pool = _PlannerPool(
                resolved_motion_planner,
                isolation=iso_e,
                require_rpc=use_isaacgym,
                work_dir=ipc_dir,
                label="motion_planner",
                docker_gpus=docker_gpus,
                planner_workers=motion_planner_workers,
                planner_gpus=motion_planner_gpus,
            )
        else:
            main_pool = _PlannerPool(
                planner,
                isolation=iso_e,
                require_rpc=use_isaacgym,
                work_dir=ipc_dir,
                label="planner",
                docker_gpus=docker_gpus,
                planner_workers=planner_workers,
                planner_gpus=planner_gpus,
            )

        if use_isaacgym:
            if eval_root_p is None:
                raise ValueError(
                    "backend='isaacgym' requires `evaluator_root=...` (or env FETCHBENCH_EVALUATOR_ROOT) "
                    "pointing to the FetchBench installation root."
                )
            tasks, trajectories, phases_ev, partial_log, replay_bundle, sim_inv = _run_isaacgym_backend(
                evaluator_root=eval_root_p,
                ig_python=ig_py_p,
                planner_handle=main_pool.primary_handle,
                grasp_handle=grasp_pool.primary_handle if grasp_pool is not None else None,
                auditor=auditor,
                scene_plan=scene_plan,
                track=track_e,
                obs_kind=obs_e,
                budget_s=budget_s,
                retime_profile=retime_e,
                work_dir=work_dir,
                ipc_dir=ipc_dir,
                strict_upstream_hash=strict_upstream_hash,
                num_workers=eff_workers,
                candidate_limit=candidate_limit,
                permitted_joint_goals=permitted_joint_goals,
                record_replay=want_replay,
            )
        else:
            shared_sim: Optional[SimBackend] = None
            if is_dryrun:
                def _factory() -> SimBackend:
                    return DryRunSimBackend(record_replay=want_replay)
            elif is_mujoco:
                from fetchbench_protocol.runtime.mujoco_backend import MuJoCoSimBackend

                def _factory() -> SimBackend:
                    return MuJoCoSimBackend(
                        assets_root=assets_root,
                        robot_description_dir=robot_description_dir,
                        record_replay=want_replay,
                        render_mode=render_mode,
                    )
            else:
                assert isinstance(backend, SimBackend)
                shared_sim = backend
                def _factory() -> SimBackend:
                    return backend

            tasks, trajectories, phases_ev, partial_log, replay_bundle, sim_inv = _run_sim_backend(
                _factory,
                shared_sim=shared_sim,
                planner_pool=main_pool,
                grasp_pool=grasp_pool,
                auditor=auditor,
                audit_verified=audit_verified,
                scene_plan=scene_plan,
                track=track_e,
                obs_kind=obs_e,
                budget_s=budget_s,
                retime_profile=retime_e,
                num_workers=eff_workers,
                candidate_limit=candidate_limit,
                permitted_joint_goals=permitted_joint_goals,
                record_replay=want_replay,
            )

        summary = summarize_tasks(tasks, track=track_e)
        primary_pool = grasp_pool if grasp_pool is not None else main_pool
        resolved_name = method_name or (
            primary_pool.handshake.get("source", {}).get("name")
            or primary_pool.handshake.get("source", {}).get("class")
            or "unnamed_method"
        )
        shared_gpu = bool(
            primary_pool.shared_gpu_concurrency
            or (main_pool is not None and main_pool.shared_gpu_concurrency)
        )
        meta: dict[str, Any] = {
            "submission_id": submission_id or f"{resolved_name}_{obs_e.value}_{uuid.uuid4().hex[:6]}",
            "method_name": str(resolved_name),
            "track": track_e.value,
            "observation": obs_e.value,
            "budget_s": float(budget_s),
            "isolation": iso_e.value,
            "isolation_effective": primary_pool.isolation_effective,
            "planner_workers": int(primary_pool.size),
            "shared_gpu_concurrency": shared_gpu,
            "retime_profile": retime_e.value,
            "backend": sim_inv.get("backend", str(backend)),
            "audit_robot_meshes_verified": bool(audit_verified),
            "auditor_mesh_source": auditor.mesh_source,
            "protocol_version": PROTOCOL_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": collect_hardware_info(),
            "planner_handshake": primary_pool.handshake,
        }
        if primary_pool.gpu_assignments is not None:
            meta["planner_gpus"] = list(primary_pool.gpu_assignments)
        if track_e == Track.GRASP_PLANNING:
            meta["fixed_motion_planner"] = main_pool.handshake.get("source", {})
            meta["motion_planner_workers"] = int(main_pool.size)
            if main_pool.gpu_assignments is not None:
                meta["motion_planner_gpus"] = list(main_pool.gpu_assignments)

        report = EvalReport(
            meta=meta,
            tasks=tasks,
            summary=summary,
            sim_invariants=sim_inv,
            trajectories=trajectories,
            phases_evidence=phases_ev,
            partial_egress_log=partial_log,
            replay_bundle=replay_bundle,
            output_dir=Path(output_dir).resolve() if output_dir is not None else None,
        )

        if output_dir is not None:
            report.save_submission(output_dir, sign_key=sign_key)
        return report
    finally:
        if main_pool is not None:
            main_pool.close()
        if grasp_pool is not None:
            grasp_pool.close()
        tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Defect-Exposure Calibration Suite (`fb.calibrate_backend`)
# ---------------------------------------------------------------------------

def _solve_fr3_dls_ik(
    target_T: np.ndarray,
    q_seed: np.ndarray,
    *,
    max_iters: int = 80,
    pos_tol: float = 5e-4,
    rot_tol: float = 5e-3,
) -> Optional[np.ndarray]:
    """Fast deterministic damped-least-squares FR3 IK built on C++ `_core.hand_pose`."""
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), FR3_Q_MIN + 1e-3, FR3_Q_MAX - 1e-3)
    eps = 1e-5
    lam = 0.04
    t_des = target_T[:3, 3]
    R_des = target_T[:3, :3]

    for _ in range(max_iters):
        T = np.asarray(_core.hand_pose(q), dtype=np.float64)
        e_pos = t_des - T[:3, 3]
        R_err = R_des @ T[:3, :3].T
        tr = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
        ang = math.acos(tr)
        if ang < 1e-7:
            e_rot = np.zeros(3, dtype=np.float64)
        else:
            axis = np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ]) / (2.0 * math.sin(ang))
            e_rot = ang * axis
        if float(np.linalg.norm(e_pos)) <= pos_tol and ang <= rot_tol:
            return q

        err = np.concatenate([e_pos, e_rot])
        J = np.zeros((6, 7), dtype=np.float64)
        for j in range(7):
            qp = q.copy()
            qp[j] += eps
            Tp = np.asarray(_core.hand_pose(qp), dtype=np.float64)
            J[:3, j] = (Tp[:3, 3] - T[:3, 3]) / eps
            dR = Tp[:3, :3] @ T[:3, :3].T
            J[3:, j] = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / eps

        dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), err)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.35:
            dq *= 0.35 / step_norm
        q = np.clip(q + dq, FR3_Q_MIN + 1e-3, FR3_Q_MAX - 1e-3)
    return None


def _pq7_to_T(pq7: np.ndarray, pre_offset_m: float = 0.0) -> np.ndarray:
    g = GraspPose.from_pq7_wxyz(pq7)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = g.rotation
    T[:3, 3] = g.translation_m - pre_offset_m * g.rotation[:, 2]
    return T


class _ReferenceCalibrationPlanner(Planner):
    """Exact kinematic planner used by `calibrate_backend()` to verify all 7 defect buckets."""

    def __init__(self, *, fail_approach: bool = False, fail_retrieval: bool = False, sleep_s: float = 0.0) -> None:
        self.fail_approach = fail_approach
        self.fail_retrieval = fail_retrieval
        self.sleep_s = sleep_s

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.fail_approach or len(req.permitted_goals) == 0:
            return ApproachResult(found=False, reason="injected_approach_fail")
        # Respect Track B ranking scores if provided (highest score first)
        order = (
            np.argsort(-req.permitted_goal_scores).tolist()
            if req.permitted_goal_scores is not None and len(req.permitted_goal_scores) == len(req.permitted_goals)
            else list(range(len(req.permitted_goals)))
        )
        seeds = [
            DryRunSimBackend.DEFAULT_APPROACH_Q,
            req.q_start,
            np.array([0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.8], dtype=np.float64),
        ]
        for ci in order:
            T_goal = _pq7_to_T(req.permitted_goals[ci], req.observation.pre_offset_m)
            for seed in seeds:
                q_sol = _solve_fr3_dls_ik(T_goal, seed)
                if q_sol is not None:
                    path = np.linspace(req.q_start, q_sol, 8)
                    return ApproachResult(found=True, path=path, candidate_index=int(ci), reason="ok", ik_ms=1.0)
        return ApproachResult(found=False, reason="ik_fail")

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.fail_retrieval:
            return RetrievalResult(found=False, reason="injected_retrieval_fail")
        seeds = [
            np.array([2.2, -0.4, 0.0, -1.9, 0.0, 1.6, 0.785], dtype=np.float64),
            np.array([-2.2, -0.4, 0.0, -1.9, 0.0, 1.6, 0.785], dtype=np.float64),
            req.q_start,
        ]
        for gi, pq7 in enumerate(req.goal_poses_pq7):
            T_goal = _pq7_to_T(pq7, 0.0)
            for seed in seeds:
                q_sol = _solve_fr3_dls_ik(T_goal, seed)
                if q_sol is not None:
                    path = np.linspace(req.q_start, q_sol, 10)
                    return RetrievalResult(found=True, path=path, goal_index=gi, reason="ok", ik_ms=1.0)
        return RetrievalResult(found=False, reason="ret_ik_fail")


def calibrate_backend(
    backend_factory: Optional[Callable[..., SimBackend]] = None,
    *,
    robot_description_dir: Optional[str | Path] = None,
    observation: str | ObservationKind = ObservationKind.MESH,
) -> dict[str, Any]:
    """Verify that the protocol & backend expose ALL 7 FetchBench++ defect buckets accurately."""
    obs_e = parse_observation_kind(observation)
    factory = backend_factory or DryRunSimBackend

    q_mid = 0.5 * (DryRunSimBackend.DEFAULT_HOME + DryRunSimBackend.DEFAULT_APPROACH_Q)
    T_mid = np.asarray(_core.hand_pose(q_mid), dtype=np.float64)
    obs_pos = tuple(float(v) for v in T_mid[:3, 3])

    scenarios: list[tuple[str, dict[str, Any], Planner, float, ObservationKind, str]] = [
        ("clean_pass", {}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "success"),
        ("start_invalid", {"inject_start_invalid": True}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "start_invalid"),
        ("approach_plan_fail", {}, _ReferenceCalibrationPlanner(fail_approach=True), 10.0, obs_e, "approach_plan_fail"),
        ("approach_budget_timeout", {}, _ReferenceCalibrationPlanner(sleep_s=0.08), 0.02, obs_e, "approach_plan_fail"),
        ("approach_gt_mesh_collision", {"inject_obstacle_pos": obs_pos}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "approach_collision"),
        ("approach_disturbance_e_fail", {"inject_approach_e_fail": True}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "approach_collision"),
        ("physical_grasp_slip", {"inject_slip": True}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "physical_grasp_slip"),
        ("physical_retract_slip", {"inject_retract_slip": True}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "physical_grasp_slip"),
        ("retrieval_plan_fail", {}, _ReferenceCalibrationPlanner(fail_retrieval=True), 10.0, obs_e, "retrieval_plan_fail"),
        ("partial_pc_unobservable_retrieval", {"inject_empty_partial_retrieval_goal": True}, _ReferenceCalibrationPlanner(), 10.0, ObservationKind.PARTIAL_PC, "retrieval_plan_fail"),
        ("retrieval_disturbance_e_fail", {"inject_final_e_fail": True}, _ReferenceCalibrationPlanner(), 10.0, obs_e, "retrieval_collision"),
    ]

    checks: list[dict[str, Any]] = []
    audit_verified_flag = False
    for name, b_kwargs, planner, bud_s, sc_obs, expected_bucket in scenarios:
        sim = factory(**b_kwargs)
        try:
            rep = evaluate(
                planner,
                track=Track.MOTION_PLANNING,
                observation=sc_obs,
                budget_s=bud_s,
                scenes={PUBLIC_SCENES[0]: [0]},
                backend=sim,
                robot_description_dir=robot_description_dir,
                method_name=f"calib_{name}",
            )
            audit_verified_flag = bool(rep.sim_invariants.get("audit_robot_meshes_verified", False))
            got = rep.tasks[0]["failure_bucket"]
            extra_ok = True
            if name == "approach_gt_mesh_collision":
                extra_ok = bool(rep.tasks[0]["app_gt_mesh_col"])
            elif name == "clean_pass":
                extra_ok = bool(rep.tasks[0]["strict_cf_success"] and not rep.tasks[0]["app_gt_mesh_col"] and not rep.tasks[0]["ret_gt_mesh_col"])
            checks.append({
                "scenario": name,
                "expected_bucket": expected_bucket,
                "got_bucket": got,
                "passed": (got == expected_bucket) and extra_ok,
                "app_gt_mesh_col": bool(rep.tasks[0]["app_gt_mesh_col"]),
                "ret_gt_mesh_col": bool(rep.tasks[0]["ret_gt_mesh_col"]),
            })
        finally:
            sim.close()

    return {
        "passed": all(c["passed"] for c in checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "n_total": len(checks),
        "audit_robot_meshes_verified": audit_verified_flag,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Offline Deterministic Trajectory Re-Audit (`fb.reaudit_submission`)
# ---------------------------------------------------------------------------

def reaudit_submission(
    submission_dir: str | Path,
    assets_root: str | Path,
    *,
    trajectories_path: Optional[str | Path] = None,
    robot_description_dir: Optional[str | Path] = None,
    auditor_mesh_source: str = DEFAULT_AUDITOR_MESH_SOURCE,
    num_workers: int = 8,
    output_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Deterministically re-audit saved trajectories with C++ ExactMeshAuditor (e.g. CoACD vs CVX).

    Replays each scene's initial settle, approach execution, grasp/retract sequence, and retrieval
    execution on `MuJoCoSimBackend` (skipping the 600-step final hold since original physics
    `eval_flags` are preserved) and recomputes exact-mesh collision reports, `StrictCF`, and
    chronological 7-bucket failure attribution. Works on both `fetchbench-protocol` bundles and
    `fetchbench-leaderboard` submission directories.
    """
    import yaml
    from fetchbench_protocol.runtime.mujoco_backend import MuJoCoSimBackend

    folder = Path(submission_dir).resolve()
    raw_tasks = json.loads((folder / "per_task.json").read_text(encoding="utf-8"))
    meta_path = folder / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    npz_path = Path(trajectories_path).resolve() if trajectories_path is not None else (folder / "trajectories.npz")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Trajectory archive not found: {npz_path}")

    auditor, verified = _build_auditor(
        robot_description_dir,
        None,
        mesh_source=auditor_mesh_source,
        allow_synthetic_fallback=False,
    )
    with np.load(npz_path, allow_pickle=False) as archive:
        traj_map = {k: np.ascontiguousarray(archive[k], dtype="<f4") for k in archive.files}

    scenes_order: list[str] = list(dict.fromkeys(str(t["scene_name"]) for t in raw_tasks))
    tasks_by_scene: dict[str, list[dict[str, Any]]] = {s: [] for s in scenes_order}
    for t in raw_tasks:
        tasks_by_scene[str(t["scene_name"])].append(t)

    def _audit_scene(scene_name: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        sim = MuJoCoSimBackend(
            assets_root=assets_root,
            robot_description_dir=robot_description_dir,
            record_replay=False,
        )
        scene_tasks = tasks_by_scene[scene_name]
        num_t = max(4, max(int(t["task_id"]) for t in scene_tasks) + 1)
        out_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        try:
            sim.load_scene(scene_name, num_t, ObservationKind.MESH)
            for orig in scene_tasks:
                tid = int(orig["task_id"])
                init_state = sim.reset_task(tid)
                app_key = f"{scene_name}__t{tid}__approach"
                ret_key = f"{scene_name}__t{tid}__retrieval"
                app_rep = None
                ret_rep = None
                if app_key in traj_map:
                    cmds_app = traj_map[app_key]
                    fingers_app = sim.execute_arm(cmds_app, gripper_state=0)
                    app_rep = auditor.audit_phase("approach", cmds_app, init_state.gt_static_scene, fingers=fingers_app)
                    if ret_key in traj_map:
                        grasp_out = sim.execute_grasp_sequence()
                        cmds_ret = traj_map[ret_key]
                        fingers_ret = sim.execute_arm(cmds_ret, gripper_state=-1)
                        ret_rep = auditor.audit_phase(
                            "retrieval",
                            cmds_ret,
                            grasp_out.gt_static_scene_retrieval,
                            fingers=fingers_ret,
                            carried_mesh_path=grasp_out.carried_mesh_path,
                            carried_box_extents=grasp_out.carried_box_extents,
                            hand_from_object=grasp_out.hand_from_object_true,
                        )

                upd = dict(orig)
                app_col = bool(app_rep is not None and app_rep.col_steps > 0)
                ret_col = bool(ret_rep is not None and ret_rep.col_steps > 0)
                ef = orig["eval_flags"]
                app_found = bool(orig["pure_approach_ok"])
                ret_found = bool(orig["pure_retrieval_ok"])
                official_zxe = bool(ef["z"] and ef["x"] and ef["e"])
                strict_cf = bool(
                    official_zxe
                    and bool(ef["approach_e"])
                    and app_found
                    and ret_found
                    and (not app_col)
                    and (not ret_col)
                )
                upd["app_gt_mesh_col"] = app_col
                upd["ret_gt_mesh_col"] = ret_col
                upd["strict_cf_success"] = strict_cf

                is_leaderboard_fmt = "exact_mesh_audit" in orig
                if is_leaderboard_fmt:
                    def _five(rep: Any) -> dict[str, Any]:
                        if rep is None:
                            return {"audited_pts": 0, "col_steps": 0, "col_step": -1, "col_body": "", "max_pen_mm": 0.0}
                        ap = int(rep.audited_pts)
                        cs = int(rep.col_steps)
                        if cs == 0:
                            return {"audited_pts": ap, "col_steps": 0, "col_step": -1, "col_body": "", "max_pen_mm": 0.0}
                        first = max(0, min(int(rep.col_step), max(0, ap - 1)))
                        cs = max(1, min(cs, max(1, ap - first)))
                        return {
                            "audited_pts": ap,
                            "col_steps": cs,
                            "col_step": first,
                            "col_body": str(rep.col_body or "unknown"),
                            "max_pen_mm": round(max(0.0, float(rep.max_pen_mm)), 3),
                        }

                    upd["exact_mesh_audit"] = {
                        "auditor_mesh_source": auditor.mesh_source,
                        "approach": _five(app_rep),
                        "retrieval": _five(ret_rep),
                    }
                    # Leaderboard canonical bucket rule
                    if strict_cf:
                        bucket = "success"
                    elif not app_found:
                        bucket = "start_invalid" if orig.get("failure_bucket") == "start_invalid" else "approach_plan_fail"
                    elif app_col or not bool(ef["approach_e"]):
                        bucket = "approach_collision"
                    elif ret_found and (ret_col or not bool(ef["e"])):
                        bucket = "retrieval_collision"
                    elif not ret_found and bool(orig.get("grasp_contact_ok")) and bool(orig.get("retract_contact_ok")):
                        bucket = "retrieval_plan_fail"
                    else:
                        bucket = "physical_grasp_slip"
                    upd["failure_bucket"] = bucket
                else:
                    upd["auditor_mesh_source"] = auditor.mesh_source
                    upd["app_audit"] = app_rep.to_full_dict() if app_rep is not None else None
                    upd["ret_audit"] = ret_rep.to_full_dict() if ret_rep is not None else None
                    start_valid = orig.get("failure_bucket") != "start_invalid"
                    upd["failure_bucket"] = classify_failure_bucket(
                        evaluator_start_valid=start_valid,
                        approach_found=app_found,
                        approach_collision=app_col,
                        approach_e_ok=bool(ef["approach_e"]),
                        grasp_contact_ok=bool(orig.get("grasp_contact_ok", False)),
                        retract_contact_ok=bool(orig.get("retract_contact_ok", False)),
                        retrieval_found=ret_found,
                        retrieval_collision=ret_col,
                        final_e_ok=bool(ef["e"]),
                        strict_cf_success=strict_cf,
                    )
                out_pairs.append((orig, upd))
        finally:
            sim.close()
        return out_pairs

    eff_workers = max(1, min(int(num_workers), len(scenes_order)))
    if eff_workers == 1:
        nested = [_audit_scene(s) for s in scenes_order]
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            nested = list(pool.map(_audit_scene, scenes_order))

    updated_tasks: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []
    for sub in nested:
        for orig, upd in sub:
            updated_tasks.append(upd)
            if (
                bool(orig["strict_cf_success"]) != bool(upd["strict_cf_success"])
                or bool(orig["app_gt_mesh_col"]) != bool(upd["app_gt_mesh_col"])
                or bool(orig["ret_gt_mesh_col"]) != bool(upd["ret_gt_mesh_col"])
            ):
                deltas.append({
                    "task": f"{orig['scene_name']}__t{orig['task_id']}",
                    "strict_cf": [bool(orig["strict_cf_success"]), bool(upd["strict_cf_success"])],
                    "app_col": [bool(orig["app_gt_mesh_col"]), bool(upd["app_gt_mesh_col"])],
                    "ret_col": [bool(orig["ret_gt_mesh_col"]), bool(upd["ret_gt_mesh_col"])],
                    "bucket": [orig["failure_bucket"], upd["failure_bucket"]],
                })

    if output_dir is not None:
        out_p = Path(output_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "per_task.json").write_text(json.dumps(updated_tasks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if "fetch_zx" in updated_tasks[0]:
            track_e = Track(meta.get("track", "motion_planning"))
            summary = summarize_tasks(updated_tasks, track=track_e)
            (out_p / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {
        "auditor_mesh_source": auditor.mesh_source,
        "audit_robot_meshes_verified": bool(verified),
        "n_tasks": len(updated_tasks),
        "before_strict_cf": sum(bool(t["strict_cf_success"]) for t in raw_tasks),
        "after_strict_cf": sum(bool(t["strict_cf_success"]) for t in updated_tasks),
        "before_app_col": sum(bool(t["app_gt_mesh_col"]) for t in raw_tasks),
        "after_app_col": sum(bool(t["app_gt_mesh_col"]) for t in updated_tasks),
        "before_ret_col": sum(bool(t["ret_gt_mesh_col"]) for t in raw_tasks),
        "after_ret_col": sum(bool(t["ret_gt_mesh_col"]) for t in updated_tasks),
        "deltas": deltas,
        "tasks": updated_tasks,
    }
