"""Planner interface, production TCP/UDS RPC server (`fb.serve`), and strict deadline RPC client."""
from __future__ import annotations

from abc import ABC
import os
from pathlib import Path
import socket
import socketserver
import threading
import time
from typing import Any, Callable, Optional
import uuid

import numpy as np

from fetchbench_protocol.constants import PROTOCOL_VERSION, _core
from fetchbench_protocol.types import (
    ApproachRequest,
    ApproachResult,
    ObservationKind,
    ProposeGraspsRequest,
    ProposeGraspsResult,
    RetrievalRequest,
    RetrievalResult,
    Track,
)
from fetchbench_protocol.wire import (
    decode_approach_request,
    decode_approach_result,
    decode_propose_request,
    decode_propose_result,
    decode_retrieval_request,
    decode_retrieval_result,
    encode_approach_request,
    encode_approach_result,
    encode_propose_request,
    encode_propose_result,
    encode_retrieval_request,
    encode_retrieval_result,
    protocol_handshake_payload,
    read_frame,
    validate_partial_egress,
    write_frame,
)


class Planner(ABC):
    """Base interface for all FetchBench++ methods (Track A, B, or C).

    Implement only the methods needed by your track:
      - Track A (motion_planning):     `plan_approach`, `plan_retrieval`
      - Track B (grasp_planning):      `propose_grasps`
      - Track C (joint_grasp_motion):  `plan_approach`, `plan_retrieval`
    """

    def warmup(self) -> None:
        """Optional one-time initialization before the evaluation clock starts."""

    def close(self) -> None:
        """Optional cleanup when evaluation finishes."""

    def identity(self) -> dict[str, Any]:
        """Optional provenance metadata returned in ping handshake."""
        return {"class": f"{type(self).__module__}.{type(self).__qualname__}"}

    def propose_grasps(self, req: ProposeGraspsRequest) -> ProposeGraspsResult:
        raise NotImplementedError(f"{type(self).__name__} does not implement propose_grasps()")

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        raise NotImplementedError(f"{type(self).__name__} does not implement plan_approach()")

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        raise NotImplementedError(f"{type(self).__name__} does not implement plan_retrieval()")


class CallablePlanner(Planner):
    """Wrap plain Python callables into a `Planner` for minimal boilerplate."""

    def __init__(
        self,
        *,
        approach: Optional[Callable[[ApproachRequest], ApproachResult]] = None,
        retrieval: Optional[Callable[[RetrievalRequest], RetrievalResult]] = None,
        propose_grasps: Optional[Callable[[ProposeGraspsRequest], ProposeGraspsResult]] = None,
        name: str = "callable_planner",
    ) -> None:
        self._approach = approach
        self._retrieval = retrieval
        self._propose = propose_grasps
        self._name = name

    def identity(self) -> dict[str, Any]:
        return {"name": self._name}

    def propose_grasps(self, req: ProposeGraspsRequest) -> ProposeGraspsResult:
        if self._propose is None:
            raise NotImplementedError("propose_grasps callable not supplied")
        return self._propose(req)

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        if self._approach is None:
            raise NotImplementedError("approach callable not supplied")
        return self._approach(req)

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        if self._retrieval is None:
            raise NotImplementedError("retrieval callable not supplied")
        return self._retrieval(req)


class CombinedPipeline(Planner):
    """One-line Track C combiner: pairs any Track B grasp proposer with any Track A motion planner.

    Example:
        fb.evaluate(fb.CombinedPipeline(GraspGen(), CuRobo()), track="joint_grasp_motion")
    """

    def __init__(
        self,
        grasp_planner: Planner,
        motion_planner: Planner,
        *,
        candidate_limit: int = 200,
        name: Optional[str] = None,
    ) -> None:
        self.grasp_planner = grasp_planner
        self.motion_planner = motion_planner
        self.candidate_limit = int(candidate_limit)
        self._name = name or f"{type(grasp_planner).__name__}+{type(motion_planner).__name__}"

    def warmup(self) -> None:
        self.grasp_planner.warmup()
        self.motion_planner.warmup()

    def close(self) -> None:
        try:
            self.grasp_planner.close()
        finally:
            self.motion_planner.close()

    def identity(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "grasp_planner": self.grasp_planner.identity(),
            "motion_planner": self.motion_planner.identity(),
        }

    def plan_approach(self, req: ApproachRequest) -> ApproachResult:
        t0 = time.perf_counter()
        prop_req = ProposeGraspsRequest(
            query_id=req.query_id,
            observation=req.observation,
            q_start=req.q_start,
            deadline_ms=req.deadline_ms,
            candidate_limit=self.candidate_limit,
        )
        prop_res = self.grasp_planner.propose_grasps(prop_req)
        elapsed_g = (time.perf_counter() - t0) * 1000.0
        rem_ms = max(0.0, req.deadline_ms - elapsed_g)
        if not prop_res.candidates or rem_ms <= 0.0:
            return ApproachResult(
                found=False,
                reason="no_grasps_proposed" if not prop_res.candidates else "timeout",
                build_ms=float(prop_res.build_ms),
            )

        cands = prop_res.candidates[: self.candidate_limit]
        raw_scores = prop_res.scores[: len(cands)] if prop_res.scores is not None else None
        valid_grasps = []
        valid_pq = []
        valid_scores = []
        for i, g in enumerate(cands):
            R = np.asarray(g.rotation, dtype=np.float64).reshape(1, 3, 3)
            ok = (
                bool(_core.check_so3_batch(R, tol=1e-3)["ok"])
                if _core is not None
                else (np.max(np.abs(R[0].T @ R[0] - np.eye(3))) <= 1e-3 and abs(float(np.linalg.det(R[0])) - 1.0) <= 1e-3)
            )
            if ok:
                valid_grasps.append(g)
                valid_pq.append(g.to_pq7_wxyz())
                if raw_scores is not None and i < len(raw_scores):
                    valid_scores.append(float(raw_scores[i]))

        if not valid_pq:
            return ApproachResult(found=False, reason="no_so3_valid_grasps", build_ms=float(prop_res.build_ms))

        sub_req = ApproachRequest(
            query_id=req.query_id,
            track=Track.GRASP_PLANNING,
            observation=req.observation,
            q_start=req.q_start,
            permitted_goals=np.asarray(valid_pq, dtype=np.float64).reshape(-1, 7),
            deadline_ms=rem_ms,
            permitted_goal_scores=np.asarray(valid_scores, dtype=np.float64) if len(valid_scores) == len(valid_pq) else None,
        )
        m_res = self.motion_planner.plan_approach(sub_req)
        sel_grasp = None
        if m_res.found and m_res.candidate_index is not None and 0 <= m_res.candidate_index < len(valid_grasps):
            sel_grasp = valid_grasps[m_res.candidate_index]
        return ApproachResult(
            found=bool(m_res.found),
            path=m_res.path,
            candidate_index=None,
            grasp=sel_grasp,
            reason=m_res.reason,
            build_ms=float(prop_res.build_ms) + float(m_res.build_ms),
            ik_ms=float(m_res.ik_ms),
        )

    def plan_retrieval(self, req: RetrievalRequest) -> RetrievalResult:
        return self.motion_planner.plan_retrieval(req)


class _ReuseTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _ReuseUnixServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads = True


class RpcServer:
    """Production-grade FetchBench++ v2.0 RPC server (auto-detects FBV2 binary & JSON-RPC 2.0).

    When `serialize_planning=True` (default), concurrent simulation workers queue cleanly on
    a server-side lock during inference so GPU/CPU planner timings are never distorted.
    """

    def __init__(
        self,
        planner: Planner,
        *,
        bind: str = "127.0.0.1",
        port: int = 18901,
        unix_socket: Optional[Path] = None,
        serialize_planning: bool = True,
    ) -> None:
        self.planner = planner
        self.bind = bind
        self.port = int(port)
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self.serialize_planning = bool(serialize_planning)
        self._plan_lock = threading.Lock()
        self._server: Optional[socketserver.BaseServer] = None
        self._thread: Optional[threading.Thread] = None

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "ping":
            return protocol_handshake_payload(self.planner.identity())
        if method in ("propose_grasps", "plan_approach", "plan_retrieval"):
            def _run() -> dict[str, Any]:
                t0 = time.perf_counter()
                if method == "propose_grasps":
                    out = encode_propose_result(self.planner.propose_grasps(decode_propose_request(params)))
                elif method == "plan_approach":
                    out = encode_approach_result(self.planner.plan_approach(decode_approach_request(params)))
                else:
                    out = encode_retrieval_result(self.planner.plan_retrieval(decode_retrieval_request(params)))
                out["server_exec_ms"] = (time.perf_counter() - t0) * 1000.0
                return out

            if self.serialize_planning:
                with self._plan_lock:
                    return _run()
            return _run()
        raise ValueError(f"unsupported RPC method: {method!r}")

    def _make_handler(self):
        parent = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                req_id = None
                is_binary = False
                try:
                    msg, is_binary = read_frame(self.rfile)
                    req_id = msg.get("id")
                    if msg.get("jsonrpc") != "2.0" or "method" not in msg or "params" not in msg:
                        raise ValueError("invalid JSON-RPC 2.0 envelope")
                    method = str(msg["method"])
                    if method == "shutdown":
                        write_frame(
                            self.wfile,
                            {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}},
                            binary=is_binary,
                        )
                        threading.Thread(target=self.server.shutdown, daemon=True).start()
                        return
                    result = parent._dispatch(method, msg["params"])
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
                except (ValueError, KeyError, TypeError) as exc:
                    resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
                except EOFError:
                    return
                except Exception as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
                    }
                write_frame(self.wfile, resp, binary=is_binary)

        return _Handler

    def start(self, *, background: bool = False) -> tuple[str, int] | Path:
        self.planner.warmup()
        handler = self._make_handler()
        if self.unix_socket is not None:
            if self.unix_socket.exists():
                self.unix_socket.unlink()
            self.unix_socket.parent.mkdir(parents=True, exist_ok=True)
            self._server = _ReuseUnixServer(str(self.unix_socket), handler)
            endpoint: tuple[str, int] | Path = self.unix_socket
        else:
            self._server = _ReuseTCPServer((self.bind, self.port), handler)
            host, actual_port = self._server.server_address[:2]
            self.port = int(actual_port)
            endpoint = (str(host), self.port)

        if background:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        else:
            try:
                self._server.serve_forever()
            finally:
                self.stop()
        return endpoint

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.unix_socket is not None and self.unix_socket.exists():
            try:
                self.unix_socket.unlink()
            except OSError:
                pass
        self.planner.close()


def serve(
    planner: Planner,
    *,
    bind: str = "0.0.0.0",
    port: int = 18901,
    unix_socket: Optional[Path] = None,
) -> None:
    """One-line entrypoint to serve any FetchBench++ Planner over TCP or Unix Domain Socket."""
    srv = RpcServer(planner, bind=bind, port=port, unix_socket=unix_socket)
    srv.start(background=False)


class RpcPlannerClient:
    """Evaluator-side strict client enforcing deadlines, Partial-PC egress audit & clock accounting."""

    def __init__(
        self,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        unix_socket: Optional[Path] = None,
        use_binary: bool = True,
        drain_grace_s: float = 30.0,
    ) -> None:
        if unix_socket is None and (host is None or port is None):
            raise ValueError("specify either unix_socket or (host, port)")
        self.host = host
        self.port = port
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self.use_binary = bool(use_binary)
        self.drain_grace_s = float(drain_grace_s)

    def _connect(self, timeout_s: float) -> socket.socket:
        if self.unix_socket is not None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(timeout_s)
            s.connect(str(self.unix_socket))
            return s
        return socket.create_connection((str(self.host), int(self.port)), timeout=timeout_s)

    def call_raw(self, method: str, params: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        req_id = uuid.uuid4().hex
        envelope = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        with self._connect(min(15.0, max(2.0, timeout_s))) as sock:
            sock.settimeout(max(1.0, timeout_s + self.drain_grace_s))
            with sock.makefile("rwb") as stream:
                write_frame(stream, envelope, binary=self.use_binary)
                reply, _ = read_frame(stream)
        if reply.get("jsonrpc") != "2.0" or reply.get("id") != req_id:
            raise ValueError(f"protocol envelope mismatch on {method}")
        if "error" in reply:
            raise RuntimeError(f"planner RPC error on {method}: {reply['error']}")
        return reply["result"]

    def ping(self, timeout_s: float = 15.0) -> dict[str, Any]:
        res = self.call_raw("ping", {"protocol_version": PROTOCOL_VERSION}, timeout_s=timeout_s)
        if not res.get("readiness"):
            raise RuntimeError(f"planner not ready: {res}")
        return res

    def shutdown(self) -> None:
        try:
            self.call_raw("shutdown", {}, timeout_s=3.0)
        except Exception:
            pass

    def propose_grasps(self, req: ProposeGraspsRequest) -> tuple[ProposeGraspsResult, Optional[dict[str, Any]], float]:
        t0 = time.perf_counter()
        params = encode_propose_request(req)
        egress = validate_partial_egress("propose_grasps", params) if req.observation.kind == ObservationKind.PARTIAL_PC else None
        raw = self.call_raw("propose_grasps", params, timeout_s=req.deadline_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return decode_propose_result(raw), egress, elapsed_ms

    def plan_approach(self, req: ApproachRequest) -> tuple[ApproachResult, Optional[dict[str, Any]], float]:
        t0 = time.perf_counter()
        params = encode_approach_request(req)
        egress = validate_partial_egress("approach", params) if req.observation.kind == ObservationKind.PARTIAL_PC else None
        raw = self.call_raw("plan_approach", params, timeout_s=req.deadline_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return decode_approach_result(raw), egress, elapsed_ms

    def plan_retrieval(self, req: RetrievalRequest) -> tuple[RetrievalResult, Optional[dict[str, Any]], float]:
        t0 = time.perf_counter()
        params = encode_retrieval_request(req)
        egress = validate_partial_egress("retrieval", params) if req.observation.kind == ObservationKind.PARTIAL_PC else None
        raw = self.call_raw("plan_retrieval", params, timeout_s=req.deadline_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return decode_retrieval_result(raw), egress, elapsed_ms
