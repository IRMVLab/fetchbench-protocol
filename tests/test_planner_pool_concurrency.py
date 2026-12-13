"""Tests for `_PlannerPool`, `planner_workers`, `planner_gpus`, and Track B pool decoupling."""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol.constants import FREE_SPACE_GOAL_POSES, PUBLIC_SCENES
from fetchbench_protocol.runtime.orchestrator import _solve_fr3_dls_ik


class _SlowExclusivePlanner(fb.Planner):
    """Test planner that sleeps during approach/retrieval and asserts strict single-thread access per instance."""

    def __init__(self, delay_s: float = 0.15, *, tracker: dict | None = None, slot_id: int = 0) -> None:
        self.delay_s = float(delay_s)
        self.tracker = tracker
        self.slot_id = int(slot_id)
        self._in_use = threading.Lock()
        self.overlap_detected = False

    def identity(self) -> dict:
        return {
            "name": f"slow_slot_{self.slot_id}",
            "pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        }

    def _enter(self) -> None:
        if not self._in_use.acquire(blocking=False):
            self.overlap_detected = True
            raise RuntimeError(f"Concurrent re-entry detected on slot {self.slot_id}!")
        if self.tracker is not None:
            with self.tracker["lock"]:
                self.tracker["active"] += 1
                self.tracker["max_active"] = max(self.tracker["max_active"], self.tracker["active"])

    def _exit(self) -> None:
        if self.tracker is not None:
            with self.tracker["lock"]:
                self.tracker["active"] -= 1
        self._in_use.release()

    def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
        self._enter()
        try:
            time.sleep(self.delay_s)
            return fb.ApproachResult(found=False, reason="intentional_slow_noop")
        finally:
            self._exit()

    def plan_retrieval(self, req: fb.RetrievalRequest) -> fb.RetrievalResult:
        self._enter()
        try:
            time.sleep(self.delay_s)
            return fb.RetrievalResult(found=False, reason="intentional_slow_noop")
        finally:
            self._exit()


class _SlowGraspPlanner(fb.Planner):
    """Track B grasp generator that sleeps and tracks overlap with the motion planner."""

    def __init__(self, delay_s: float, overlap_state: dict) -> None:
        self.delay_s = float(delay_s)
        self.overlap_state = overlap_state

    def identity(self) -> dict:
        return {"name": "slow_grasp"}

    def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
        with self.overlap_state["lock"]:
            self.overlap_state["grasp_active"] += 1
            if self.overlap_state["motion_active"] > 0:
                self.overlap_state["saw_overlap"] = True
        try:
            time.sleep(self.delay_s)
            cand = fb.GraspPose(
                translation_m=np.array([0.45, 0.0, 0.25], dtype=np.float64),
                rotation=np.eye(3, dtype=np.float64),
            )
            return fb.ProposeGraspsResult(candidates=[cand], scores=[1.0], reason="ok")
        finally:
            with self.overlap_state["lock"]:
                self.overlap_state["grasp_active"] -= 1


class _SlowMotionPlanner(fb.Planner):
    """Track B motion planner that sleeps and records whether it overlapped with grasp generation."""

    def __init__(self, delay_s: float, overlap_state: dict) -> None:
        self.delay_s = float(delay_s)
        self.overlap_state = overlap_state

    def identity(self) -> dict:
        return {"name": "slow_motion"}

    def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
        with self.overlap_state["lock"]:
            self.overlap_state["motion_active"] += 1
            if self.overlap_state["grasp_active"] > 0:
                self.overlap_state["saw_overlap"] = True
        try:
            time.sleep(self.delay_s)
            return fb.ApproachResult(found=False, reason="noop")
        finally:
            with self.overlap_state["lock"]:
                self.overlap_state["motion_active"] -= 1

    def plan_retrieval(self, req: fb.RetrievalRequest) -> fb.RetrievalResult:
        return fb.RetrievalResult(found=False, reason="noop")


def make_env_probe_planner() -> fb.Planner:
    """Module-level factory for OS subprocess `pkg.mod:Factory` + `planner_gpus` tests."""
    return _SlowExclusivePlanner(delay_s=0.05)


def test_planner_pool_breaks_single_lock_and_preserves_order_and_timing():
    scenes = {s: [0] for s in PUBLIC_SCENES[:4]}

    # Baseline serial: 1 planner slot across 4 sim threads -> 4 * 0.18s >= 0.70s
    t0 = time.perf_counter()
    rep1 = fb.evaluate(
        _SlowExclusivePlanner(delay_s=0.18),
        track="motion_planning",
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=4,
    )
    dt_serial = time.perf_counter() - t0
    assert dt_serial >= 0.68
    assert rep1.meta["planner_workers"] == 1
    assert rep1.meta["shared_gpu_concurrency"] is False

    # Parallel pool: 4 planner slots via zero-arg factory -> all 4 run concurrently (~0.20s)
    tracker = {"lock": threading.Lock(), "active": 0, "max_active": 0}
    idx_counter = [0]

    def _factory():
        i = idx_counter[0]
        idx_counter[0] += 1
        return _SlowExclusivePlanner(delay_s=0.18, tracker=tracker, slot_id=i)

    t1 = time.perf_counter()
    rep4 = fb.evaluate(
        _factory,
        track="motion_planning",
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=4,
        planner_workers=4,
    )
    dt_par = time.perf_counter() - t1

    assert dt_par < dt_serial * 0.65, f"Expected parallel speedup: serial={dt_serial:.3f}s par={dt_par:.3f}s"
    assert tracker["max_active"] >= 3, f"Expected >=3 concurrent planners, got {tracker['max_active']}"
    assert rep4.meta["planner_workers"] == 4
    assert rep4.sim_invariants["planner_workers"] == 4

    # Canonical scene order preserved identically
    assert [t["scene_name"] for t in rep4.tasks] == list(PUBLIC_SCENES[:4])
    # Per-task plan_ms reflects actual planner call (~180ms), NOT queue wait time
    for t in rep4.tasks:
        assert 150.0 <= t["plan_ms"] <= 400.0


def test_planner_pool_enforces_per_slot_exclusivity_under_oversubscription():
    scenes = {s: [0] for s in PUBLIC_SCENES[:6]}
    tracker = {"lock": threading.Lock(), "active": 0, "max_active": 0}
    planners = [_SlowExclusivePlanner(delay_s=0.10, tracker=tracker, slot_id=i) for i in range(2)]

    rep = fb.evaluate(
        planners,
        track="motion_planning",
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=6,
    )
    assert len(rep.tasks) == 6
    assert rep.meta["planner_workers"] == 2
    assert tracker["max_active"] == 2
    assert all(not p.overlap_detected for p in planners)


def test_planner_pool_multi_tcp_endpoints():
    scenes = {s: [0] for s in PUBLIC_SCENES[:4]}
    servers = []
    endpoints = []
    try:
        for i in range(2):
            srv = fb.RpcServer(_SlowExclusivePlanner(delay_s=0.12, slot_id=i), bind="127.0.0.1", port=0)
            srv.start(background=True)
            servers.append(srv)
            endpoints.append(f"127.0.0.1:{srv.port}")

        t0 = time.perf_counter()
        rep = fb.evaluate(
            endpoints,
            track="motion_planning",
            observation="mesh",
            scenes=scenes,
            backend="dryrun",
            num_workers=4,
        )
        dt = time.perf_counter() - t0
        assert len(rep.tasks) == 4
        assert rep.meta["planner_workers"] == 2
        assert rep.meta["isolation_effective"] == "external_tcp"
        # 4 tasks * 0.12s across 2 RPC servers => ~0.24s (strictly faster than 0.48s serial)
        assert dt < 0.42, f"Expected 2-server TCP concurrency, took {dt:.3f}s"
    finally:
        for srv in servers:
            srv.stop()


def test_planner_gpus_env_assignment_and_shared_gpu_flag(monkeypatch):
    tests_dir = str(Path(__file__).resolve().parent)
    prev_py = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{tests_dir}{os.pathsep}{prev_py}" if prev_py else tests_dir)
    scenes = {s: [0] for s in PUBLIC_SCENES[:2]}
    spec = "test_planner_pool_concurrency:make_env_probe_planner"

    # Exclusive multi-GPU: inferred planner_workers=2, shared_gpu_concurrency=False
    rep_excl = fb.evaluate(
        spec,
        track="motion_planning",
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=2,
        planner_gpus="0,1",
    )
    assert rep_excl.meta["planner_workers"] == 2
    assert rep_excl.meta["planner_gpus"] == ["0", "1"]
    assert rep_excl.meta["shared_gpu_concurrency"] is False
    assert rep_excl.meta["isolation_effective"] == "os_subprocess"
    assert rep_excl.meta["planner_handshake"]["source"]["cuda_visible_devices"] == "0"

    # Shared-GPU dev sharding: planner_gpus="0,0" -> shared_gpu_concurrency=True
    rep_shared = fb.evaluate(
        spec,
        track="motion_planning",
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=2,
        planner_gpus="0,0",
    )
    assert rep_shared.meta["planner_workers"] == 2
    assert rep_shared.meta["planner_gpus"] == ["0", "0"]
    assert rep_shared.meta["shared_gpu_concurrency"] is True


def test_track_b_grasp_and_motion_pools_decoupled():
    scenes = {s: [0, 1] for s in PUBLIC_SCENES[:3]}
    overlap = {"lock": threading.Lock(), "grasp_active": 0, "motion_active": 0, "saw_overlap": False}
    rep = fb.evaluate(
        _SlowGraspPlanner(0.08, overlap),
        track="grasp_planning",
        motion_planner=_SlowMotionPlanner(0.08, overlap),
        observation="mesh",
        scenes=scenes,
        backend="dryrun",
        num_workers=3,
    )
    assert len(rep.tasks) == 6
    assert overlap["saw_overlap"] is True, "Grasp and motion pools should pipeline concurrently!"
    assert rep.meta["planner_workers"] == 1
    assert rep.meta["motion_planner_workers"] == 1


def test_safety_guards_reject_unsafe_single_instance_or_endpoint_fanout():
    scenes = {PUBLIC_SCENES[0]: [0]}
    with pytest.raises(ValueError, match="cannot safely share"):
        fb.evaluate(
            _SlowExclusivePlanner(delay_s=0.01),
            scenes=scenes,
            backend="dryrun",
            isolation="in_process",
            planner_workers=2,
        )

    with pytest.raises(ValueError, match="single external endpoint"):
        fb.evaluate(
            "127.0.0.1:18999",
            scenes=scenes,
            backend="dryrun",
            planner_workers=2,
        )
