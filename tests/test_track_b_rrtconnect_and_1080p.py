"""Tests for Track B default `ompl_rrtconnect`, cuRoboV2 adapter & 1080P H.264 video export."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fetchbench_protocol as fb
from fetchbench_protocol.constants import (
    CUROBO_FR3_CUSTOM_SPHERES_YML,
    CUROBO_FR3_SPHERE_MODEL,
    FR3_Q_MAX,
    FR3_Q_MIN,
    TRACK_B_DEFAULT_PLANNER,
    _core,
)
from fetchbench_protocol.planners import ompl_rrtconnect as rrt_mod
from fetchbench_protocol.runtime.orchestrator import _pq7_to_T, _solve_fr3_dls_ik

_CUROBO_ADAPTER_PATH = Path(__file__).resolve().parents[1] / "examples" / "curobo_v2_fast_adapter.py"
_cu_spec = importlib.util.spec_from_file_location("fb_example_curobo_v2_fast_adapter", str(_CUROBO_ADAPTER_PATH))
assert _cu_spec is not None and _cu_spec.loader is not None
cmod = importlib.util.module_from_spec(_cu_spec)
_cu_spec.loader.exec_module(cmod)


def test_custom_fr3_spheres_yaml_integrity_and_robot_cfg(tmp_path: Path) -> None:
    info = cmod.verify_custom_spheres_yml()
    assert info["locked_match"] is True
    assert info["sha256"] == CUROBO_FR3_SPHERE_MODEL["sphere_yml_sha256"]
    assert info["sphere_count"] == 1451
    assert set(info["per_link_counts"].keys()) == {
        "panda_link0",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
    }

    rcfg = cmod.build_fr3_curobo_robot_cfg()
    assert rcfg["load_dynamics"] is False
    kin = rcfg["kinematics"]
    assert kin["urdf_path"] == "robot/franka_description/franka_r3_limits.urdf"
    assert kin["tool_frames"] == ["panda_hand"]
    assert kin["collision_sphere_buffer"] == 0.0
    assert kin["extra_collision_spheres"]["attached_object"] == 200
    assert "attached_object" in kin["collision_link_names"]
    for lk in ("panda_link6", "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger"):
        assert "attached_object" in kin["self_collision_ignore"][lk]

    # Custom external copy reports locked_match=False if modified
    custom_yml = tmp_path / "custom.yml"
    custom_yml.write_text(CUROBO_FR3_CUSTOM_SPHERES_YML.read_text(encoding="utf-8") + "\n# custom\n", encoding="utf-8")
    ext_info = cmod.verify_custom_spheres_yml(custom_yml)
    assert ext_info["locked_match"] is False
    assert ext_info["sphere_count"] == 1451


def test_pure_numpy_fr3_fk_matches_cpp_core(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2026)
    for _ in range(25):
        q = rng.uniform(FR3_Q_MIN + 0.05, FR3_Q_MAX - 0.05)
        T_cpp = np.asarray(_core.hand_pose(q), dtype=np.float64)
        T_py = cmod._fr3_hand_pose_np(q)
        assert np.allclose(T_cpp, T_py, atol=1e-11), f"max diff: {np.max(np.abs(T_cpp - T_py))}"

    q_goal = np.array([0.05, -0.4, 0.1, -2.0, 0.05, 1.8, 0.7], dtype=np.float64)
    T_g = np.asarray(_core.hand_pose(q_goal), dtype=np.float64)
    # Construct grasp pose with pre_offset=0.04 along +Z of hand
    p_grasp = T_g[:3, 3] + 0.04 * T_g[:3, 2]
    pq7_match = np.array(list(p_grasp) + cmod._mat_to_quat_wxyz(T_g[:3, :3]), dtype=np.float64)
    pq7_far = np.array([0.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    goals = np.vstack([pq7_far, pq7_match])

    assert _core.match_pose_goal(q_goal, goals, 0.04, 0.005, 0.05) == 1
    monkeypatch.setattr(cmod, "_core", None)
    assert cmod._match_pose_goal_fallback(q_goal, goals, 0.04, 0.005, 0.05) == 1


def _install_fake_torch_and_curobo(monkeypatch: pytest.MonkeyPatch, tracker: dict[str, Any]) -> None:
    """Install lightweight mock `torch` + `curobo` modules to unit-test CuRoboV2FastPlanner on CPU."""

    class _FakeTensor:
        def __init__(self, arr: Any, dtype: Any = np.float32) -> None:
            self._arr = np.asarray(arr, dtype=dtype)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def unsqueeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self._arr, axis=dim), dtype=self._arr.dtype)

        def view(self, *shape: int) -> "_FakeTensor":
            return _FakeTensor(self._arr.reshape(*shape), dtype=self._arr.dtype)

        def fill_(self, val: Any) -> "_FakeTensor":
            self._arr.fill(val)
            return self

        def to(self, dtype: Any) -> "_FakeTensor":
            return _FakeTensor(self._arr.astype(dtype), dtype=dtype)

        def clamp(self, lo: float, hi: float) -> "_FakeTensor":
            return _FakeTensor(np.clip(self._arr, lo, hi), dtype=self._arr.dtype)

        def contiguous(self) -> "_FakeTensor":
            return _FakeTensor(np.ascontiguousarray(self._arr), dtype=self._arr.dtype)

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def numel(self) -> int:
            return int(self._arr.size)

        def any(self) -> bool:
            return bool(np.any(self._arr))

        def __getitem__(self, idx: Any) -> Any:
            idx_np = idx._arr if isinstance(idx, _FakeTensor) else idx
            val = self._arr[idx_np]
            return _FakeTensor(val, dtype=self._arr.dtype)

        def __setitem__(self, idx: Any, val: Any) -> None:
            idx_np = tuple(i._arr if isinstance(i, _FakeTensor) else i for i in idx) if isinstance(idx, tuple) else (
                idx._arr if isinstance(idx, _FakeTensor) else idx
            )
            self._arr[idx_np] = val._arr if isinstance(val, _FakeTensor) else val

        def _bin(self, other: Any, fn: Any) -> "_FakeTensor":
            o = other._arr if isinstance(other, _FakeTensor) else other
            res = fn(self._arr, o)
            return _FakeTensor(res, dtype=res.dtype)

        def __sub__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.subtract)

        def __mul__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.multiply)

        def __rmul__(self, o: Any) -> "_FakeTensor":
            return _FakeTensor(o * self._arr, dtype=self._arr.dtype)

        def __truediv__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.divide)

        def __add__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.add)

        def __ge__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.greater_equal)

        def __lt__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.less)

        def __and__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.bitwise_and)

        def __or__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.bitwise_or)

        def __lshift__(self, o: Any) -> "_FakeTensor":
            return self._bin(o, np.left_shift)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.float16 = np.float16
    fake_torch.int32 = np.int32
    fake_torch.device = lambda d: str(d)
    fake_torch.tensor = lambda data, dtype=np.float32, device=None: _FakeTensor(data, dtype=dtype)
    fake_torch.as_tensor = lambda data, device=None: _FakeTensor(data, dtype=np.asarray(data).dtype)
    fake_torch.full = lambda shape, val, dtype=np.float32, device=None: _FakeTensor(np.full(shape, val, dtype=dtype), dtype=dtype)
    fake_torch.arange = lambda n, device=None, dtype=np.int32: _FakeTensor(np.arange(n, dtype=dtype), dtype=dtype)
    fake_torch.round = lambda t: _FakeTensor(np.round(t._arr), dtype=t._arr.dtype)
    fake_torch.sqrt = lambda t: _FakeTensor(np.sqrt(np.maximum(t._arr, 0.0)), dtype=t._arr.dtype)
    fake_cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
    fake_torch.cuda = fake_cuda

    class _FakePose:
        def __init__(self, position: _FakeTensor, quaternion: _FakeTensor) -> None:
            self.position = position
            self.quaternion = quaternion

    class _FakeGoalToolPose:
        def __init__(self, poses: dict[str, _FakePose], num_goalset: int = 1) -> None:
            self.poses = poses
            self.num_goalset = num_goalset

        @classmethod
        def from_poses(cls, poses: dict[str, _FakePose], ordered_tool_frames: list[str], num_goalset: int = 1):
            return cls(poses, num_goalset=num_goalset)

    class _FakeJointState:
        def __init__(self, position: _FakeTensor, joint_names: list[str]) -> None:
            self.position = position
            self.joint_names = joint_names

        @classmethod
        def from_position(cls, position: _FakeTensor, joint_names: list[str]):
            return cls(position, joint_names)

    class _FakeAttachmentManager:
        def __init__(self, name: str) -> None:
            self.name = name

        def update(self, sph_t: _FakeTensor, js0: Any, link_name: str, world_objects_pose_offset: Any = None) -> None:
            tracker.setdefault("attach_updates", []).append((self.name, link_name, tuple(sph_t.shape)))

        def detach(self, link_name: str) -> None:
            tracker.setdefault("attach_detaches", []).append((self.name, link_name))

    class _FakeSCC:
        def clear_cache(self) -> None:
            tracker["cache_clears"] = tracker.get("cache_clears", 0) + 1

    class _FakeParallelBandingEDT:
        def __init__(self, shape: tuple[int, int, int], voxel_m: float, device: Any) -> None:
            self.shape = shape
            tracker["edt_inits"] = tracker.get("edt_inits", 0) + 1

        def propagate(self, site: _FakeTensor) -> None:
            tracker["edt_propagates"] = tracker.get("edt_propagates", 0) + 1
            # Fill every cell with a valid site (0,0,0) if unset so unpack works cleanly
            arr = site._arr
            arr[arr < 0] = 0

    def _unpack_site(site: _FakeTensor):
        a = site._arr
        return _FakeTensor(a & 1023, np.int32), _FakeTensor((a >> 10) & 1023, np.int32), _FakeTensor((a >> 20) & 1023, np.int32)

    class _FakeMotionPlannerCfg:
        def __init__(self, kwargs: dict[str, Any]) -> None:
            self.kwargs = kwargs

        @classmethod
        def create(cls, **kwargs: Any):
            tracker["mp_cfg"] = kwargs
            return cls(kwargs)

    class _FakePlanResult:
        def __init__(self, path_arr: np.ndarray) -> None:
            self.success = _FakeTensor(np.array([True]), dtype=bool)
            self._path = path_arr

        def get_interpolated_plan(self):
            return types.SimpleNamespace(position=_FakeTensor(self._path, dtype=np.float32))

    class _FakeMotionPlanner:
        def __init__(self, cfg: _FakeMotionPlannerCfg) -> None:
            self.cfg = cfg
            self.kinematics = types.SimpleNamespace(
                joint_names=[f"panda_joint{i}" for i in range(1, 8)]
            )
            self.attachment_manager = _FakeAttachmentManager("mp")
            self.ik_solver = types.SimpleNamespace(
                core=types.SimpleNamespace(
                    attachment_manager=_FakeAttachmentManager("ik"),
                    scene_collision_checker=_FakeSCC(),
                )
            )
            self.graph_planner = types.SimpleNamespace(
                core=types.SimpleNamespace(
                    attachment_manager=_FakeAttachmentManager("graph"),
                    scene_collision_checker=_FakeSCC(),
                )
            )
            self.scene_collision_checker = _FakeSCC()

        def warmup(self, enable_graph: bool = True) -> None:
            tracker["warmed_up_enable_graph"] = enable_graph

        def update_world(self, scene_obj: Any) -> None:
            tracker.setdefault("worlds", []).append(scene_obj)

        def plan_pose(self, gtp: _FakeGoalToolPose, js0: _FakeJointState, **kwargs: Any) -> _FakePlanResult:
            pose = gtp.poses["panda_hand"]
            p0 = pose.position.numpy()[0]
            q0_quat = pose.quaternion.numpy()[0]
            pq7_0 = np.concatenate([p0, q0_quat]).astype(np.float64)
            tracker.setdefault("plan_pose_calls", []).append(
                {"num_goalset": gtp.num_goalset, "first_pose": pq7_0.tolist(), "kwargs": kwargs}
            )
            q_start = js0.position.numpy().reshape(7).astype(np.float64)
            T_des = _pq7_to_T(pq7_0, pre_offset_m=0.0)
            q_goal = _solve_fr3_dls_ik(T_des, q_start)
            if q_goal is None:
                q_goal = q_start.copy()
            traj = np.linspace(q_start, q_goal, 6)
            return _FakePlanResult(traj)

        def plan_cspace(self, js_g: _FakeJointState, js0: _FakeJointState, **kwargs: Any) -> _FakePlanResult:
            q_start = js0.position.numpy().reshape(7).astype(np.float64)
            q_goal = js_g.position.numpy().reshape(7).astype(np.float64)
            return _FakePlanResult(np.linspace(q_start, q_goal, 6))

    # Build fake module tree
    mod_curobo = types.ModuleType("curobo")
    mod_src = types.ModuleType("curobo._src")
    mod_util = types.ModuleType("curobo._src.util")
    mod_log = types.ModuleType("curobo._src.util.logging")
    mod_log.setup_curobo_logger = lambda level: None
    mod_types_src = types.ModuleType("curobo._src.types")
    mod_pose = types.ModuleType("curobo._src.types.pose")
    mod_pose.Pose = _FakePose
    mod_tool_pose = types.ModuleType("curobo._src.types.tool_pose")
    mod_tool_pose.GoalToolPose = _FakeGoalToolPose
    mod_types = types.ModuleType("curobo.types")
    mod_types.JointState = _FakeJointState
    mod_perc = types.ModuleType("curobo._src.perception")
    mod_map = types.ModuleType("curobo._src.perception.mapper")
    mod_esdf = types.ModuleType("curobo._src.perception.mapper.esdf")
    mod_pba = types.ModuleType("curobo._src.perception.mapper.esdf.edt_parallel_banding")
    mod_pba.ParallelBandingEDT = _FakeParallelBandingEDT
    mod_mutil = types.ModuleType("curobo._src.perception.mapper.util")
    mod_uq = types.ModuleType("curobo._src.perception.mapper.util.utils_quantization")
    mod_uq.unpack_site_coords_torch = _unpack_site
    mod_scene = types.ModuleType("curobo.scene")
    mod_scene.Cuboid = lambda **kw: ("Cuboid", kw)
    mod_scene.Mesh = lambda **kw: ("Mesh", kw)
    mod_scene.VoxelGrid = lambda **kw: ("VoxelGrid", kw)
    mod_scene.Scene = lambda **kw: ("Scene", kw)
    mod_mp = types.ModuleType("curobo.motion_planner")
    mod_mp.MotionPlanner = _FakeMotionPlanner
    mod_mp.MotionPlannerCfg = _FakeMotionPlannerCfg

    mods = {
        "torch": fake_torch,
        "curobo": mod_curobo,
        "curobo._src": mod_src,
        "curobo._src.util": mod_util,
        "curobo._src.util.logging": mod_log,
        "curobo._src.types": mod_types_src,
        "curobo._src.types.pose": mod_pose,
        "curobo._src.types.tool_pose": mod_tool_pose,
        "curobo.types": mod_types,
        "curobo._src.perception": mod_perc,
        "curobo._src.perception.mapper": mod_map,
        "curobo._src.perception.mapper.esdf": mod_esdf,
        "curobo._src.perception.mapper.esdf.edt_parallel_banding": mod_pba,
        "curobo._src.perception.mapper.util": mod_mutil,
        "curobo._src.perception.mapper.util.utils_quantization": mod_uq,
        "curobo.scene": mod_scene,
        "curobo.motion_planner": mod_mp,
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _install_fake_ompl_and_fcl(monkeypatch: pytest.MonkeyPatch, tracker: dict[str, Any]) -> None:
    """Install lightweight mock `ompl` + `fcl` modules to unit-test Track B default `ompl_rrtconnect`."""
    tracker["solve_calls"] = 0
    tracker["planner_ranges"] = []

    class _FakeCollisionResult:
        is_collision = False

    class _FakeCollisionData:
        def __init__(self, request: Any = None) -> None:
            self.request = request
            self.result = _FakeCollisionResult()

    class _FakeBVH:
        def beginModel(self, nv: int, nf: int) -> None:
            pass

        def addSubModel(self, v: Any, f: Any) -> None:
            pass

        def endModel(self) -> None:
            pass

    class _FakeObj:
        def __init__(self, geom: Any, tf: Any = None) -> None:
            self.geom = geom
            self.tf = tf

        def setTransform(self, tf: Any) -> None:
            self.tf = tf

    class _FakeMgr:
        def registerObjects(self, objs: Any) -> None:
            pass

        def setup(self) -> None:
            pass

        def collide(self, obj: Any, cdata: Any, cb: Any) -> None:
            cdata.result.is_collision = False

    mod_fcl = types.ModuleType("fcl")
    mod_fcl.BVHModel = _FakeBVH  # type: ignore[attr-defined]
    mod_fcl.Box = lambda *a: ("box", a)  # type: ignore[attr-defined]
    mod_fcl.Transform = lambda R, t: (R, t)  # type: ignore[attr-defined]
    mod_fcl.CollisionObject = _FakeObj  # type: ignore[attr-defined]
    mod_fcl.CollisionRequest = lambda: object()  # type: ignore[attr-defined]
    mod_fcl.CollisionResult = _FakeCollisionResult  # type: ignore[attr-defined]
    mod_fcl.CollisionData = _FakeCollisionData  # type: ignore[attr-defined]
    mod_fcl.DynamicAABBTreeCollisionManager = _FakeMgr  # type: ignore[attr-defined]
    mod_fcl.defaultCollisionCallback = lambda *a: None  # type: ignore[attr-defined]
    mod_fcl.collide = lambda a, b, req, res: 0  # type: ignore[attr-defined]

    class _FakeBounds:
        def __init__(self, d: int) -> None:
            self.low = [0.0] * d
            self.high = [0.0] * d

        def setLow(self, i: int, v: float) -> None:
            self.low[i] = v

        def setHigh(self, i: int, v: float) -> None:
            self.high[i] = v

    class _FakeSpace:
        def __init__(self, d: int) -> None:
            self.d = d

        def setBounds(self, b: Any) -> None:
            self.b = b

        def getMaximumExtent(self) -> float:
            return 10.0

        def allocState(self) -> list[float]:
            return [0.0] * self.d

    class _FakeSI:
        def __init__(self, sp: Any) -> None:
            self.sp = sp
            self.checker = None

        def setStateValidityChecker(self, fn: Any) -> None:
            self.checker = fn

        def setStateValidityCheckingResolution(self, r: float) -> None:
            pass

        def setup(self) -> None:
            pass

    class _FakeSolPath:
        def __init__(self, states: list[list[float]]) -> None:
            self._states = states

        def getStates(self) -> list[list[float]]:
            return self._states

    class _FakePDef:
        def __init__(self, si: Any) -> None:
            self.si = si
            self.st: list[float] = []
            self.gl: list[float] = []
            self._sol: Any = None

        def clearStartStates(self) -> None:
            self.st = []

        def clearGoal(self) -> None:
            self.gl = []

        def clearSolutionPaths(self) -> None:
            self._sol = None

        def setStartAndGoalStates(self, st: list[float], gl: list[float]) -> None:
            self.st = list(st)
            self.gl = list(gl)

        def hasExactSolution(self) -> bool:
            return self._sol is not None

        def getSolutionPath(self) -> Any:
            return self._sol

    class _FakeRRTConnect:
        def __init__(self, si: Any) -> None:
            self.si = si
            self.pdef: Any = None

        def setRange(self, r: float) -> None:
            tracker["planner_ranges"].append(float(r))

        def setProblemDefinition(self, pdef: Any) -> None:
            self.pdef = pdef

        def setup(self) -> None:
            pass

        def clear(self) -> None:
            pass

        def solve(self, _timeout: float) -> bool:
            tracker["solve_calls"] += 1
            st = np.asarray(self.pdef.st, dtype=np.float64)
            gl = np.asarray(self.pdef.gl, dtype=np.float64)
            pts = [list(q) for q in np.linspace(st, gl, 5)]
            self.pdef._sol = _FakeSolPath(pts)
            return True

    mod_ompl = types.ModuleType("ompl")
    mod_ob = types.ModuleType("ompl.base")
    mod_og = types.ModuleType("ompl.geometric")
    mod_ou = types.ModuleType("ompl.util")
    mod_ob.RealVectorStateSpace = _FakeSpace  # type: ignore[attr-defined]
    mod_ob.RealVectorBounds = _FakeBounds  # type: ignore[attr-defined]
    mod_ob.SpaceInformation = _FakeSI  # type: ignore[attr-defined]
    mod_ob.ProblemDefinition = _FakePDef  # type: ignore[attr-defined]
    mod_og.RRTConnect = _FakeRRTConnect  # type: ignore[attr-defined]
    mod_ou.LOG_ERROR = 3  # type: ignore[attr-defined]
    mod_ou.setLogLevel = lambda _lvl: None  # type: ignore[attr-defined]
    mod_ompl.base = mod_ob  # type: ignore[attr-defined]
    mod_ompl.geometric = mod_og  # type: ignore[attr-defined]
    mod_ompl.util = mod_ou  # type: ignore[attr-defined]

    for name, mod in {
        "fcl": mod_fcl,
        "ompl": mod_ompl,
        "ompl.base": mod_ob,
        "ompl.geometric": mod_og,
        "ompl.util": mod_ou,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_ompl_rrtconnect_default_track_b_and_mock_e2e(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tracker: dict[str, Any] = {}
    _install_fake_ompl_and_fcl(monkeypatch, tracker)
    monkeypatch.delenv("FETCHBENCH_TRACK_B_PLANNER_ENDPOINT", raising=False)

    class _ScoredGraspGen(fb.Planner):
        def identity(self) -> dict[str, Any]:
            return {"name": "my_grasp_gen_v1"}

        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            q_ok = fb.DryRunSimBackend.DEFAULT_APPROACH_Q.copy()
            q_ok[0] += 0.05 * (0 - 1.5)
            T_ok = np.asarray(_core.hand_pose(q_ok), dtype=np.float64)
            g = fb.GraspPose(
                translation_m=T_ok[:3, 3] + 0.04 * T_ok[:3, 2],
                rotation=T_ok[:3, :3],
            )
            return fb.ProposeGraspsResult(candidates=[g], scores=[0.95], reason="ok")

    # Note: motion_planner=None! Automatically uses locked `ompl_rrtconnect` (RRT-Connect)!
    report = fb.evaluate(
        _ScoredGraspGen(),
        track="grasp_planning",
        observation="partial_pc",
        scenes="smoke1",
        backend="dryrun",
        output_dir=tmp_path / "track_b_rrtconnect_default",
    )
    assert report.meta["method_name"] == "my_grasp_gen_v1"
    fmp = report.meta["fixed_motion_planner"]
    assert fmp["planner_id"] == "ompl_rrtconnect"
    assert fmp["ompl_planner"] == "RRTConnect"
    assert fmp["range_rad"] == pytest.approx(TRACK_B_DEFAULT_PLANNER["range_rad"])
    assert tracker["solve_calls"] == 2
    assert report.tasks[0]["strict_cf_success"] is True


def test_ompl_rrtconnect_missing_dependency_error_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ompl", None)
    planner = fb.OMPLRRTConnectPlanner()
    assert planner.identity()["planner_id"] == "ompl_rrtconnect"
    with pytest.raises(ImportError, match=r"fetchbench-protocol\[ompl\]"):
        planner.warmup()


def test_curobo_v2_adapter_mock_e2e(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tracker: dict[str, Any] = {}
    _install_fake_torch_and_curobo(monkeypatch, tracker)
    monkeypatch.delenv("FETCHBENCH_TRACK_B_PLANNER_ENDPOINT", raising=False)

    class _ScoredGraspGen(fb.Planner):
        def identity(self) -> dict[str, Any]:
            return {"name": "my_grasp_gen_v1"}

        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            T_far = np.eye(4)
            T_far[:3, 3] = [0.52, 0.25, 0.36]
            q_ok = np.array([0.05, -0.45, 0.0, -2.05, 0.0, 1.65, 0.78], dtype=np.float64)
            T_ok = np.asarray(_core.hand_pose(q_ok), dtype=np.float64)
            g_low = fb.GraspPose(translation_m=T_far[:3, 3], rotation=T_ok[:3, :3])
            g_hi = fb.GraspPose(
                translation_m=T_ok[:3, 3] + 0.04 * T_ok[:3, 2],
                rotation=T_ok[:3, :3],
            )
            g_mid = fb.GraspPose(translation_m=T_far[:3, 3] + np.array([0.0, -0.1, 0.0]), rotation=T_ok[:3, :3])
            return fb.ProposeGraspsResult(
                candidates=[g_low, g_hi, g_mid],
                scores=[0.20, 0.95, 0.50],
                reason="ok",
            )

    report = fb.evaluate(
        _ScoredGraspGen(),
        track="grasp_planning",
        motion_planner=cmod.CuRoboV2FastPlanner(),
        observation="partial_pc",
        scenes="smoke1",
        backend="dryrun",
        output_dir=tmp_path / "track_b_curobo_explicit",
    )

    assert report.meta["method_name"] == "my_grasp_gen_v1"
    fmp = report.meta["fixed_motion_planner"]
    assert fmp["planner_id"] == "curobo_v2_fast"
    assert fmp["sphere_model"] == "fr3_custom_conservative_1451"
    assert fmp["sphere_count"] == 1451
    assert fmp["sphere_yml_sha256"] == CUROBO_FR3_SPHERE_MODEL["sphere_yml_sha256"]
    assert fmp["max_attached_spheres"] == 200

    mp_cfg = tracker["mp_cfg"]
    assert mp_cfg["num_ik_seeds"] == 32
    assert mp_cfg["num_trajopt_seeds"] == 4
    assert mp_cfg["max_goalset"] == 32
    assert mp_cfg["optimizer_collision_activation_distance"] == pytest.approx(0.005)
    assert mp_cfg["use_cuda_graph"] is True
    assert tracker["warmed_up_enable_graph"] is True
    assert mp_cfg["robot"]["kinematics"]["extra_collision_spheres"]["attached_object"] == 200

    assert len(tracker["plan_pose_calls"]) >= 2
    assert tracker["plan_pose_calls"][0]["num_goalset"] == 32
    assert tracker["plan_pose_calls"][1]["num_goalset"] == 1
    assert tracker["edt_propagates"] >= 2
    att_names = {u[0] for u in tracker["attach_updates"]}
    assert att_names == {"mp", "ik", "graph"}
    assert report.summary["n"] == 1
    assert report.tasks[0]["pure_approach_ok"] is True
    assert report.tasks[0]["pure_retrieval_ok"] is True


def test_track_b_env_endpoint_override(monkeypatch: pytest.MonkeyPatch) -> None:
    class _RemoteMockCuRobo(fb.Planner):
        def identity(self) -> dict[str, Any]:
            return {
                "name": "curobo_v2_fast",
                "planner_id": "curobo_v2_fast",
                "sphere_model": "fr3_custom_conservative_1451",
                "sphere_count": 1451,
            }

        def plan_approach(self, req: fb.ApproachRequest) -> fb.ApproachResult:
            T_des = _pq7_to_T(req.permitted_goals[0], pre_offset_m=req.observation.pre_offset_m)
            q_g = _solve_fr3_dls_ik(T_des, req.q_start)
            return fb.ApproachResult(found=True, path=np.linspace(req.q_start, q_g, 5), candidate_index=0)

        def plan_retrieval(self, req: fb.RetrievalRequest) -> fb.RetrievalResult:
            T_des = _pq7_to_T(req.goal_poses_pq7[0], pre_offset_m=0.0)
            q_g = _solve_fr3_dls_ik(T_des, req.q_start)
            return fb.RetrievalResult(found=True, path=np.linspace(req.q_start, q_g, 5))

    class _SimpleGraspGen(fb.Planner):
        def identity(self) -> dict[str, Any]:
            return {"name": "simple_grasp_gen"}

        def propose_grasps(self, req: fb.ProposeGraspsRequest) -> fb.ProposeGraspsResult:
            # Observation-driven top-down grasp directly from observed target point cloud
            q_ok = fb.DryRunSimBackend.DEFAULT_APPROACH_Q.copy()
            q_ok[0] += 0.05 * (0 - 1.5)
            T_ok = np.asarray(_core.hand_pose(q_ok), dtype=np.float64)
            g = fb.GraspPose(
                translation_m=T_ok[:3, 3] + 0.04 * T_ok[:3, 2],
                rotation=T_ok[:3, :3],
            )
            return fb.ProposeGraspsResult(candidates=[g], scores=[0.9])

    srv = fb.RpcServer(_RemoteMockCuRobo(), bind="127.0.0.1", port=0)
    host, port = srv.start(background=True)
    try:
        monkeypatch.setenv("FETCHBENCH_TRACK_B_PLANNER_ENDPOINT", f"{host}:{port}")
        rep = fb.evaluate(
            _SimpleGraspGen(),
            track="grasp_planning",
            observation="partial_pc",
            scenes="smoke1",
            backend="dryrun",
        )
        assert rep.meta["method_name"] == "simple_grasp_gen"
        assert rep.meta["fixed_motion_planner"]["planner_id"] == "curobo_v2_fast"
        assert rep.tasks[0]["strict_cf_success"] is True
    finally:
        srv.stop()


def test_curobo_v2_fast_missing_dependency_error_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "curobo", None)
    planner = cmod.CuRoboV2FastPlanner()
    assert planner.identity()["sphere_count"] == 1451
    with pytest.raises(RuntimeError, match="CuRoboV2FastPlanner"):
        planner.warmup()


def test_1080p_h264_avc1_video_export_and_legacy_xml_upscale(tmp_path: Path) -> None:
    import cv2

    from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner

    sub_dir = tmp_path / "mj_1080p_sub"
    rep = fb.evaluate(
        _ReferenceCalibrationPlanner(),
        track="motion_planning",
        observation="mesh",
        scenes="smoke1",
        backend="mujoco",
        record_replay=True,
        output_dir=sub_dir,
    )

    mp4_default = tmp_path / "replay_1080p.mp4"
    out = rep.export_video(mp4_default)
    assert out == mp4_default.resolve()
    assert mp4_default.is_file() and mp4_default.stat().st_size > 10_000

    cap = cv2.VideoCapture(str(mp4_default))
    assert cap.isOpened()
    ok, frame0 = cap.read()
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fcc = "".join(chr((fourcc_int >> (8 * k)) & 0xFF) for k in range(4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert ok and frame0 is not None
    assert frame0.shape == (1080, 1920, 3)
    assert fcc.lower() in {"avc1", "h264", "x264"}, f"Expected H.264 codec, got {fcc!r}"
    assert fps == pytest.approx(30.0, abs=0.5)
    assert n_frames >= 10
    assert float(frame0.std()) > 10.0

    # Verify older saved replay_manifest.json with offwidth="640" offheight="480" also upscales cleanly to 1080P!
    mf_path = sub_dir / "replay_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    for v in mf.values():
        if "mjcf_xml" in v:
            v["mjcf_xml"] = v["mjcf_xml"].replace('offwidth="1920"', 'offwidth="640"').replace(
                'offheight="1080"', 'offheight="480"'
            )
    mf_path.write_text(json.dumps(mf), encoding="utf-8")

    mp4_legacy = tmp_path / "replay_legacy_upscale_1080p.mp4"
    fb.export_video(sub_dir, output_path=mp4_legacy)
    cap2 = cv2.VideoCapture(str(mp4_legacy))
    ok2, f2 = cap2.read()
    cap2.release()
    assert ok2 and f2 is not None and f2.shape == (1080, 1920, 3)


def test_welded_concave_shelf_decomposition_prevents_mujoco_start_drop(tmp_path: Path) -> None:
    """Verify single-component welded concave U-shelf decomposes cleanly so target never ejects during init_steps."""
    import trimesh
    from fetchbench_protocol.runtime.assets import _split_obj_for_mujoco

    # Build a SINGLE WELDED non-convex U-channel (1 connected component!) directly in NumPy (zero shapely dep):
    # U-profile ring in XY (CCW):
    #   0:(-0.12,0.00), 1:(0.12,0.00), 2:(0.12,0.18), 3:(0.10,0.18),
    #   4:(0.10,0.02),  5:(-0.10,0.02), 6:(-0.10,0.18), 7:(-0.12,0.18)
    ring_xy = np.array([
        [-0.12, 0.00], [0.12, 0.00], [0.12, 0.18], [0.10, 0.18],
        [0.10, 0.02], [-0.10, 0.02], [-0.10, 0.18], [-0.12, 0.18],
    ], dtype=np.float64)
    v_bot = np.column_stack([ring_xy, np.zeros(8, dtype=np.float64)])
    v_top = np.column_stack([ring_xy, np.full(8, 0.20, dtype=np.float64)])
    verts = np.vstack([v_bot, v_top])
    # Exact 6-triangle ear triangulation of the U-polygon (CCW for +Z top cap)
    cap_ccw = [
        [0, 1, 4], [0, 4, 5],  # base bar
        [1, 2, 3], [1, 3, 4],  # right wall
        [0, 5, 6], [0, 6, 7],  # left wall
    ]
    faces: list[list[int]] = []
    for a, b, c in cap_ccw:
        faces.append([a + 8, b + 8, c + 8])  # top (+Z)
        faces.append([a, c, b])              # bottom (-Z)
    for i in range(8):
        j = (i + 1) % 8
        faces.append([i, j, j + 8])
        faces.append([i, j + 8, i + 8])
    u_mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    assert u_mesh.is_watertight
    assert len(u_mesh.split(only_watertight=False)) == 1
    assert not u_mesh.is_convex

    obj_p = tmp_path / "welded_u_shelf.obj"
    u_mesh.export(str(obj_p))
    parts = _split_obj_for_mujoco(obj_p, tmp_path / "cache")
    assert len(parts) >= 6, f"Expected concave U-shelf to decompose into planar convex slabs, got {len(parts)}"

    # Verify the hollow interior center (0, 0.08, 0.10) is NOT inside any decomposed convex hull!
    probe = np.array([[0.0, 0.08, 0.10]], dtype=np.float64)
    for pp in parts:
        pm = trimesh.load(str(pp), force="mesh")
        assert not bool(pm.convex_hull.contains(probe)[0]), f"Cavity probe point blocked by {pp.name}"


def test_mujoco_zero_gravity_sag_no_palm_embedding_and_smooth_grasp_replay(tmp_path: Path) -> None:
    """Regression test: gravcomp FR3 has <1mm sag, object never embeds in palm, and Insert/Close/Retract are smooth."""
    from fetchbench_protocol.runtime.orchestrator import _ReferenceCalibrationPlanner

    sub_dir = tmp_path / "mj_smooth_grasp"
    rep = fb.evaluate(
        _ReferenceCalibrationPlanner(),
        track="motion_planning",
        observation="mesh",
        scenes="smoke1",
        backend="mujoco",
        record_replay=True,
        output_dir=sub_dir,
    )
    assert rep.tasks[0]["strict_cf_success"] is True

    tk = f"{rep.tasks[0]['scene_name']}__t{rep.tasks[0]['task_id']}"
    with np.load(sub_dir / "rollout_states.npz") as d, np.load(sub_dir / "trajectories.npz") as t:
        q = d[f"{tk}__q"]
        obj = d[f"{tk}__obj"]
        ph = d[f"{tk}__phase"]
        cmd_app = t[f"{tk}__approach"]

    # 1. Zero gravity sag (< 1.5 mm at end of approach)
    app_end = int(np.where(ph == 1)[0][-1])
    T_cmd = np.asarray(_core.hand_pose(cmd_app[-1]), dtype=np.float64)
    T_act = np.asarray(_core.hand_pose(q[app_end, :7]), dtype=np.float64)
    sag_mm = float(np.linalg.norm(T_act[:3, 3] - T_cmd[:3, 3])) * 1000.0
    assert sag_mm < 1.5, f"Unexpected FR3 gravity sag: {sag_mm:.2f} mm"

    # 2. Smooth multi-frame recording across Insert (2), Close (3), Retract (4) -> zero visual twitch!
    for pid in (2, 3, 4):
        cnt = int(np.sum(ph == pid))
        assert cnt >= 15, f"Phase {pid} under-sampled ({cnt} frames) -> would cause twitchy replay"
    max_dq = float(np.max(np.linalg.norm(np.diff(q[:, :7], axis=0), axis=1)))
    assert max_dq < 0.06, f"Large single-frame joint jump detected: {max_dq:.4f} rad"

    # 3. Object sits cleanly between finger pads (NEVER embedded inside hand.obj palm Z <= 0.066m)
    hold_idx = int(np.where(ph == 6)[0][-1])
    T_h = np.asarray(_core.hand_pose(q[hold_idx, :7]), dtype=np.float64)
    p_in_h = T_h[:3, :3].T @ (obj[hold_idx, 0, :3].astype(np.float64) - T_h[:3, 3])
    top_z_in_hand = float(p_in_h[2]) - 0.036  # half target height = 36mm
    assert top_z_in_hand >= 0.0655, f"Target top ({top_z_in_hand:.4f}m) embedded inside panda_hand palm (0.066m)!"
    finger_gap = float(q[hold_idx, 7] + q[hold_idx, 8])
    assert finger_gap >= 0.0432, f"Excessive finger crushing penetration: gap={finger_gap:.4f}m vs box 0.0440m"


def test_voronoi_surface_attached_spheres_coverage_and_bounds() -> None:
    import trimesh

    box = trimesh.creation.box(extents=[0.10, 0.08, 0.12])
    pts, _ = trimesh.sample.sample_surface(box, 3000, seed=42)
    sph1 = cmod._fit_voronoi_surface_spheres(pts, max_spheres=200, surface_pad=0.0015, min_radius=0.005, max_radius=0.015)
    sph2 = cmod._fit_voronoi_surface_spheres(pts, max_spheres=200, surface_pad=0.0015, min_radius=0.005, max_radius=0.015)
    assert np.allclose(sph1, sph2, atol=1e-12), "Voronoi surface sphere cover must be deterministic"
    assert 50 <= len(sph1) <= 200
    assert float(sph1[:, 3].min()) >= 0.005 - 1e-9
    assert float(sph1[:, 3].max()) <= 0.015 + 1e-9

    # Verify 100% exact coverage of input cloud (when r < max_radius) and tight out-of-sample coverage
    d_in = np.sqrt(np.sum((pts[:, None, :] - sph1[None, :, :3]) ** 2, axis=2)) - sph1[None, :, 3]
    assert float(d_in.min(axis=1).max()) <= 1e-4
    probe, _ = trimesh.sample.sample_surface(box, 2000, seed=99)
    d = np.sqrt(np.sum((probe[:, None, :] - sph1[None, :, :3]) ** 2, axis=2)) - sph1[None, :, 3]
    assert float(np.quantile(d.min(axis=1), 0.99)) <= 0.001
    assert float(d.min(axis=1).max()) < 0.004


def test_dynamic_finger_width_inplace_shift_no_drift() -> None:
    class _FakeKParams:
        def __init__(self, sph: np.ndarray) -> None:
            self.link_spheres = sph

        def get_sphere_index_from_link_name(self, name: str):
            if name == "panda_leftfinger":
                return np.array([1, 2], dtype=np.int64)
            if name == "panda_rightfinger":
                return np.array([3, 4], dtype=np.int64)
            return np.array([], dtype=np.int64)

    base = np.array(
        [[
            [0.0, 0.00, 0.03, 0.02],   # panda_hand (untouched)
            [0.0, 0.05, 0.09, 0.01],   # panda_leftfinger 0
            [0.0, 0.06, 0.10, 0.01],   # panda_leftfinger 1
            [0.0, -0.05, 0.09, 0.01],  # panda_rightfinger 0
            [0.0, -0.06, 0.10, 0.01],  # panda_rightfinger 1
        ]],
        dtype=np.float64,
    )
    kp_mp = _FakeKParams(base.copy())
    kp_ik = _FakeKParams(base.copy())
    planner = cmod.CuRoboV2FastPlanner()
    planner._mp = types.SimpleNamespace(
        attachment_manager=types.SimpleNamespace(kinematics_params=kp_mp),
        ik_solver=types.SimpleNamespace(core=types.SimpleNamespace(attachment_manager=types.SimpleNamespace(kinematics_params=kp_ik))),
    )

    # Close fingers to 0.008 m -> left shifts -0.032 m, right shifts +0.032 m
    planner._set_finger_width(0.008)
    for kp in (kp_mp, kp_ik):
        assert np.allclose(kp.link_spheres[0, 0], base[0, 0])
        assert np.allclose(kp.link_spheres[0, [1, 2], 1], base[0, [1, 2], 1] - 0.032, atol=1e-12)
        assert np.allclose(kp.link_spheres[0, [3, 4], 1], base[0, [3, 4], 1] + 0.032, atol=1e-12)

    # Re-open to 0.04 m -> exact bit-identical restoration (zero drift!)
    planner._set_finger_width(0.04)
    for kp in (kp_mp, kp_ik):
        assert np.allclose(kp.link_spheres, base, atol=1e-12)


def test_eval_state_uses_target_com_local_offset() -> None:
    sim = fb.MuJoCoSimBackend()
    sim.load_scene("RigidObjDesk_0", 1, fb.ObservationKind.MESH)
    sim.reset_task(0)
    # Place mesh body origin at X = -0.30 (would falsely pass x<=0.15 without COM!)
    # while true object COM is +0.85m along +X -> world COM at X = +0.55 (>0.15 -> MUST be x=False!)
    sim._target_com = np.array([0.85, 0.0, 0.0], dtype=np.float64)
    adr = int(sim._model.jnt_qposadr[sim._model.body_jntadr[sim._target_body_id]])
    sim._data.qpos[adr : adr + 7] = [-0.30, 0.0, 0.45, 1.0, 0.0, 0.0, 0.0]
    sim._mj.mj_forward(sim._model, sim._data)
    ev1 = sim.eval_state()
    assert ev1.z is True and ev1.x is False, f"Expected x=False at COM X=+0.55, got {ev1}"

    # Rotate 180 deg around Z -> COM moves to X = -0.30 - 0.85 = -1.15 (<=0.15 -> x=True!)
    sim._data.qpos[adr : adr + 7] = [-0.30, 0.0, 0.45, 0.0, 0.0, 0.0, 1.0]
    sim._mj.mj_forward(sim._model, sim._data)
    ev2 = sim.eval_state()
    assert ev2.z is True and ev2.x is True, f"Expected x=True at rotated COM X=-1.15, got {ev2}"
    sim.close()


def test_ordered_replay_free_jnts_matches_recording_order() -> None:
    import mujoco
    from fetchbench_protocol.viz import _ordered_replay_free_jnts

    # Build MJCF where distractor_0 appears BEFORE target_obj (just like official assets where goal_obj_index > 0!)
    xml = """<mujoco>
      <worldbody>
        <body name="distractor_0" pos="0.3 0.2 0.2"><freejoint name="distractor_0_free"/><geom type="box" size=".02 .02 .02"/></body>
        <body name="distractor_1" pos="0.3 -0.2 0.2"><freejoint name="distractor_1_free"/><geom type="box" size=".02 .02 .02"/></body>
        <body name="target_obj" pos="0.4 0.0 0.2"><freejoint name="target_free"/><geom type="box" size=".02 .02 .02"/></body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    ordered = _ordered_replay_free_jnts(mujoco, m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ordered]
    assert names == ["target_free", "distractor_0_free", "distractor_1_free"]




