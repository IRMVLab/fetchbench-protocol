"""Verify thin reference adapters in examples/ and clean core repository boundary."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import fetchbench_protocol as fb
from fetchbench_protocol.constants import CONTACT_POLICY, FR3_LINK_OBJ_FILES

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_example_module(filename: str) -> Any:
    path = EXAMPLES_DIR / filename
    assert path.is_file(), f"Missing example adapter: {path}"
    spec = importlib.util.spec_from_file_location(f"fb_example_{path.stem}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_core_planners_directory_contains_only_locked_track_b_default() -> None:
    planners_dir = REPO_ROOT / "src" / "fetchbench_protocol" / "planners"
    py_files = sorted(p.name for p in planners_dir.glob("*.py"))
    assert py_files == ["__init__.py", "ompl_rrtconnect.py"], (
        f"src/fetchbench_protocol/planners/ must stay clean (only locked Track B default), found: {py_files}"
    )


def test_ompl_adapter_interface_and_self_collision_parity(tmp_path: Path) -> None:
    mod = _load_example_module("ompl_adapter.py")
    assert issubclass(mod.OMPLPlannerAdapter, fb.Planner)
    assert issubclass(fb.OMPLRRTConnectPlanner, fb.Planner)

    default_p = fb.OMPLRRTConnectPlanner(robot_description_dir=tmp_path)
    assert default_p.identity()["planner_id"] == "ompl_rrtconnect"
    assert default_p.identity()["ompl_planner"] == "RRTConnect"

    adapter = mod.OMPLPlannerAdapter(
        robot_description_dir=tmp_path,
        planner_name="BITstar",
    )
    ident = adapter.identity()
    assert ident["name"] == "ompl_bitstar"
    assert ident["ompl_planner"] == "BITstar"

    # Self-collision active pairs must exactly complement CONTACT_POLICY["approach"]["ignore_self_pairs"]
    names = list(FR3_LINK_OBJ_FILES.keys())
    exempt = {(min(a, b), max(a, b)) for a, b in CONTACT_POLICY["approach"]["ignore_self_pairs"]}
    for i, j in mod._SELF_COLLISION_PAIRS:
        assert i >= 0 and j > i
        assert (min(names[i], names[j]), max(names[i], names[j])) not in exempt
    assert (4, 7) not in mod._SELF_COLLISION_PAIRS  # panda_link4 <-> panda_link7 is exempt in CONTACT_POLICY


def test_vamp_graspgen_curobo_and_e2e_adapters_interface(tmp_path: Path) -> None:
    vamp_mod = _load_example_module("vamp_adapter.py")
    assert issubclass(vamp_mod.VAMPPlannerAdapter, fb.Planner)
    vp = vamp_mod.VAMPPlannerAdapter(use_curobo_ik=False)
    assert vp.identity()["name"] == "vamp_rrtc"
    assert float(vamp_mod.PANDA_HI[5]) < float(fb.constants.FR3_Q_MAX[5])

    gg_mod = _load_example_module("graspgen_adapter.py")
    assert issubclass(gg_mod.GraspGenPlanner, fb.Planner)
    fake_cfg = tmp_path / "graspgen_franka_panda.yml"
    fake_cfg.write_text("gripper: franka_panda\n", encoding="utf-8")
    gp = gg_mod.GraspGenPlanner(gripper_cfg_path=fake_cfg)
    assert gp.identity()["name"] == "graspgen_franka_panda"

    cu_mod = _load_example_module("curobo_v2_fast_adapter.py")
    assert issubclass(cu_mod.CuRoboV2FastPlanner, fb.Planner)
    cp = cu_mod.CuRoboV2FastPlanner()
    assert cp.identity()["sphere_count"] == 1451

    e2e_mod = _load_example_module("e2e_policy_template.py")
    assert issubclass(e2e_mod.JointPolicyTemplate, fb.Planner)
    assert e2e_mod.JointPolicyTemplate().identity()["track"] == "joint_grasp_motion"
