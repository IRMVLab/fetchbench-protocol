# `fetchbench-protocol` (FetchBench++ v2.0)

**English** | [简体中文](README_CN.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.25782-B31B1B.svg)](https://arxiv.org/abs/2612.25782)
[![Live Leaderboard](https://img.shields.io/badge/Live_Leaderboard-IRMVLab_Pages-2F5E57.svg)](https://irmvlab.github.io/fetchbench-leaderboard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C++17 Core](https://img.shields.io/badge/Core-C%2B%2B17%20%2B%20FCL%200.7-00599C.svg)](CMakeLists.txt)

Open-source evaluation toolkit, zero-leakage RPC protocol, MuJoCo/IsaacGym runtime, and C++17 exact-mesh audit SDK for **FetchBench++** ([Zhou et al., arXiv:2612.25782](https://arxiv.org/abs/2612.25782) · [Public Leaderboard](https://irmvlab.github.io/fetchbench-leaderboard/)), built on **FetchBench** ([Han et al., CoRL 2024](https://proceedings.mlr.press/v270/han25a.html), `princeton-vl/FetchBench-CORL2024 @ 2ed02606`).

Replace duplicated simulator glue, divergent FCL auditors, and ad-hoc RPC servers with **one import and one call**.

<p align="center">
  <img src="docs/assets/showcase_4cat_strictcf.gif" alt="FetchBench++ StrictCF Zero-Collision Rollouts across On Table, In Drawer, On Shelf, and In Basket" width="88%">
  <br>
  <em>Top verified <code>StrictCF</code> zero-collision rollouts (<code>GraspGen + curobo_v2_fast (1,451 sph)</code>, 22/52 = 42.3% StrictCF, 0/52 settling drops) across all four FetchBench geometry categories rendered via <code>rep.export_video(...)</code>.</em>
</p>

### Why FetchBench++? (Addressing Original FetchBench Limitations)

[FetchBench (CoRL 2024)](https://proceedings.mlr.press/v270/han25a.html) pioneered cluttered robot fetching evaluation, but deploying it as a fair, fast community benchmark revealed four practical bottlenecks that **FetchBench++ (`fetchbench-protocol v2.0`)** resolves:

| Bottleneck in Original FetchBench | What FetchBench++ (`v2.0`) Fixes |
|---|---|
| **Deprecated & slow runtime**: Python 3.8 Isaac Gym, serial evaluation (~15–40 min / 52 tasks), tightly coupled cuRobo v0.6 scripts | **~99 s (~1.6 min) full 52-task run** via 8-worker MuJoCo on modern Python 3.10+ (`92.5–107.4 s` for `curobo_v2_fast` / GraspGen, `101.5–126.1 s` for VAMP, `198.5 s` for OMPL Mesh); one-line `fb.evaluate(...)` with pluggable `mujoco` / `isaacgym` backends |
| **"Dirty successes" via wall clipping & single-hull bloat**: scores only `z, x, e` (robot links can clip shelves without triggering `e`), while coarse `collision_cvx/*.obj` single convex hulls shrink-wrap FR3 concave recesses by up to `44.3 mm` (`link5`) / `19.3 mm` (`hand`) / `16.8 mm` (`link6`) | **`< 1 s` C++17 FCL 0.7 `ExactMeshAuditor`** across all 52 tasks against bundled SHA-256-locked **24-piece FR3 CoACD concave convex decompositions (`collision_coacd/*.obj`, `0.001 mm` max underfill & zero outward bloat)**, static scene CAD, self-collision & carried objects (`2,829×` faster FR3 FK) → strict zero-collision **`StrictCF`** |
| **Physics & leakage bugs**: PhysX settling drops, GT Mesh IK collision leakage inside PointCloud mode (`FetchPtdCurobo`), mismatched `attach_object_z_offset` (`2.5 mm` vs `7 mm`), negative timing bug | **`0/52` settling drops** (`max Δz = 0.31 mm`, clean **52/52** denominator), strict Partial-PC zero-leakage egress gate + Ed25519 receipts, unified `2.5 mm` offset, and evaluator-owned monotonic wall clock |
| **Coupled evaluation & coarse metrics**: no standardized 3-track decoupling or failure diagnostics | Clean **3-track protocol** (Track A Motion, Track B Grasp with locked open-source OMPL `RRT-Connect`, Track C Joint) + chronological **7-bucket failure attribution** + 1080P MP4 replay export |

---

## Architecture & Repository Boundary

`fetchbench-protocol` is strictly an **evaluation protocol, simulation runtime, and C++17 exact-mesh audit SDK** — not a monolithic planner zoo:

- **`src/fetchbench_protocol/` (Core SDK)**:
  - Protocol types, FBV2 binary + JSON-RPC 2.0 wire transport, strict Partial-PC egress audit (`validate_partial_egress`), Ed25519 receipt signing.
  - Pluggable `SimBackend` runtime (`MuJoCoSimBackend` as default with 8-worker parallel scene execution & 35 N official-aligned FR3 gripper dynamics, `IsaacGymSimBackend`, `DryRunSimBackend`) + official FetchBench `assets/` mounter (`FetchBenchAssetLoader`).
  - C++17 `fetchbench_core` (`_core` pybind11 module + `libfetchbench_core.so` C-ABI): exact FR3 FK (`2,829×` speedup), OpenMP FCL 0.7 `ExactMeshAuditor` (`< 1 s` for all 52 tasks), official trapezoidal retimer, and mesh/surface samplers.
  - Offline headless EGL 1080P H.264 (`avc1`, `yuv420p`, `+faststart`) replay & video renderer (`fb.export_video` / `fb.replay`).
  - **Only one built-in planner** (`src/fetchbench_protocol/planners/ompl_rrtconnect.py`): the locked open-source Track B default arm planner (`ompl_rrtconnect` — C++ OMPL `RRTConnect` + exact FCL BVH in Mesh mode / 5 mm voxel `cKDTree` in PointCloud mode + built-in C++ FR3 IK).
- **External Planners / Grasp Generators / E2E Policies (`examples/` or user repos)**:
  - Every third-party method integrates via a thin **`fb.Planner` adapter** (or `fb.serve()` over TCP/UDS RPC when environments conflict).

---

## How to Extend: One Base Class (`fb.Planner`) for All 3 Tracks

Inherit `fb.Planner` and implement only the 1–2 methods required by your track:

| Track / Method Type | Base Class / Helper | Methods to Implement | One-Line Evaluation |
|---|---|---|---|
| **Track A: Motion Planning** (OMPL, VAMP, cuRobo, etc.) | `class MyPlanner(fb.Planner)` | `plan_approach(req)`<br>`plan_retrieval(req)` | `fb.evaluate(MyPlanner(), track="motion_planning", observation="mesh")` |
| **Track B: Grasp Planning** (GraspGen, CGN, etc.) | `class MyGrasper(fb.Planner)` | `propose_grasps(req)` *(only 1 method!)* | `fb.evaluate(MyGrasper(), track="grasp_planning", observation="partial_pc")` *(auto-uses locked `ompl_rrtconnect`)* |
| **Track C: Combined Pipeline** | `fb.CombinedPipeline(grasper, planner)` | *None — compose any Track B + Track A* | `fb.evaluate(fb.CombinedPipeline(MyGrasper(), MyPlanner()), track="joint_grasp_motion")` |
| **Track C: End-to-End Policy** (VLA / Imit / Joint Opt) | `class MyE2E(fb.Planner)` | `plan_approach(req)` *(returns `path` + `grasp`)*<br>`plan_retrieval(req)` | `fb.evaluate(MyE2E(), track="joint_grasp_motion", observation="partial_pc")` |
| **Function Wrapper** | `fb.CallablePlanner(...)` | Pass plain Python callables | `fb.evaluate(fb.CallablePlanner(propose_grasps=fn), track="grasp_planning")` |

### Cross-Container / Dependency-Isolated Evaluation

Run any adapter inside its own conda/Docker container with one line:

```python
import fetchbench_protocol as fb
fb.serve(MyPlanner(), bind="0.0.0.0", port=18901)
```

Evaluate from the host with one line (strict `FBV2` binary RPC + Partial-PC zero-leakage gate):

```python
report = fb.evaluate(
    "127.0.0.1:18901",             # or ["127.0.0.1:18901", "127.0.0.1:18902"] / "pkg.mod:MyPlanner"
    track="motion_planning",       # "motion_planning" | "grasp_planning" | "joint_grasp_motion"
    observation="partial_pc",      # "mesh" | "full_pc" | "partial_pc"
    scenes="public52",             # "public52" | "smoke4" | list[str]
    backend="mujoco",              # "mujoco" (default) | "isaacgym" | "dryrun"
    num_workers=8,
    # Optional planner pool concurrency (eliminates single-lock head-of-line blocking on slow tasks):
    # planner_gpus="0,1,2,3",      # exclusive multi-GPU (zero contention, fair leaderboard timing)
    # planner_gpus="0,0,0",        # single-GPU dev sharding (flagged in meta["shared_gpu_concurrency"])
    assets_root="/path/to/fetchbench/assets",
    robot_description_dir="/path/to/franka_description",
    record_replay=True,
    output_dir="./results/my_method",
)
print(report.table())
report.export_video("demo.mp4")    # 1080P H.264 (avc1) +faststart MP4
```

### Reference Adapters in `examples/`

| Adapter | Track | Description |
|---|---|---|
| [`examples/minimal_quickstart.py`](examples/minimal_quickstart.py) | Track A/C | Zero-GPU CPU quickstart (`DryRunSimBackend` / `MuJoCoSimBackend`) |
| [`examples/ompl_adapter.py`](examples/ompl_adapter.py) | Track A | Generic C++ OMPL adapter (`--planner RRTConnect\|PRM\|BITstar\|...`, FCL Mesh / 5 mm voxel PC) |
| [`examples/curobo_v2_fast_adapter.py`](examples/curobo_v2_fast_adapter.py) | Track A/C | NVIDIA `curobo_v2_fast` adapter (`CuRoboV2FastPlanner`) with SHA-256-verified 1,451-sphere conservative FR3 model |
| [`examples/vamp_adapter.py`](examples/vamp_adapter.py) | Track A | KavrakiLab VAMP SIMD + CAPT adapter (`vamp.panda.rrtc` + `vamp.Attachment`) |
| [`examples/graspgen_adapter.py`](examples/graspgen_adapter.py) | Track B | Official NVIDIA GraspGen (`graspgen_franka_panda`) adapter |
| [`examples/e2e_policy_template.py`](examples/e2e_policy_template.py) | Track C | Minimal template for joint grasp-motion optimizers / VLA / end-to-end policies |

---

## FetchBench Assets

This package bundles the locked protocol metadata, FR3 URDFs (`franka_r3_coacd.urdf` & legacy `franka_r3_cvx.urdf`), **SHA-256-locked 24-piece FR3 concave CoACD meshes (`src/fetchbench_protocol/assets/robot/collision_coacd/*.obj`, Apache-2.0)**, and SHA-256 digests (`src/fetchbench_protocol/assets/`), while **upstream FetchBench 3D scene CAD files** are distributed separately by the original FetchBench authors ([`princeton-vl/FetchBench-CORL2024`](https://github.com/princeton-vl/FetchBench-CORL2024)).

- For full 52-task evaluation, download the upstream FetchBench scene/object assets and pass `assets_root=...` to `fb.evaluate(...)` (verified FR3 `collision_coacd/*.obj` meshes are loaded automatically from the package; pass `auditor_mesh_source="fetchbench_collision_cvx"` + `robot_description_dir=...` only for legacy A/B comparisons).
- For zero-download local development and CI smoke testing, omit `assets_root` (or use `fb.create_synthetic_fetchbench_assets(...)`) to run on built-in parametric scenes.

---

## Verified Official 52/52 Reference Results (MuJoCo + C++17 ExactAuditor)

Measured on official FetchBench `public52` (13 scenes × 4 tasks, 780 total tasks, RTX 4090, `num_workers=8`, `0/52` settling drops with max target Δz = `0.31 mm`):

| Track / Method | Obs | Wall (52 tasks) | Med Plan | Official `z&x&e` | Fetch `z&x` | **StrictCF (0-col)** | GT Col `A/R` | Literature Reference |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Track C: `GraspGen + curobo_v2_fast (1,451 sph)`** | `mesh` | `107.4 s` | `775 ms` | 25/52 (48.1%) | 26/52 (50.0%) | **22/52 (42.3%)** | **0 / 3** | — |
| | `full_pc` | `99.9 s` | `1017 ms` | 20/52 (38.5%) | **22/52 (42.3%)** | **17/52 (32.7%)** | 4 / 7 | GraspGen Fig. 4 Complete-PC: **`41.2%`** |
| | `partial_pc` | `128.4 s` | `1279 ms` | 9/52 (17.3%) | 11/52 (21.2%) | 4/52 (7.7%) | 3 / 20 | Strict zero-GT-leakage partial PC |
| **Track A: `OMPL RRTConnect`** *(FCL / 5mm)* | `mesh` | `198.5 s` | `1029 ms` | 25/52 (48.1%) | **27/52 (51.9%)** | **21/52 (40.4%)** | 1 / 5 | FetchBench Table 3 `GA-Mesh-RRTConnect`: **`52.9%`** |
| | `full_pc` | `420.3 s` | `3146 ms` | 15/52 (28.8%) | **17/52 (32.7%)** | 10/52 (19.2%) | 11 / 6 | FetchBench Table 3 `GA-Ptd-RRTConnect`: **`30.6%`** |
| | `partial_pc` | `335.5 s` | `5954 ms` | 19/52 (36.5%) | 20/52 (38.5%) | 9/52 (17.3%) | 4 / 18 | Exposes 10 occluded-wall dirty successes |
| **Track A: `curobo_v2_fast (1,451 custom sph)`** | `mesh` | **`98.7 s`** | `481 ms` | 23/52 (44.2%) | **25/52 (48.1%)** | **20/52 (38.5%)** | **0 / 4** | GraspGen Fig. 4 Oracle `GA-Mesh-CuRobo`: **`49.4%`** |
| | `full_pc` | `99.7 s` | `419 ms` | 17/52 (32.7%) | 21/52 (40.4%) | 12/52 (23.1%) | 5 / 7 | — |
| | `partial_pc` | `119.8 s` | `758 ms` | 24/52 (46.2%) | 25/52 (48.1%) | **14/52 (26.9%)** | 1 / 16 | Highest Track A `partial_pc` StrictCF |
| **Track A: `curobo_v2_fast (61 official sph)`** | `mesh` | `100.9 s` | `558 ms` | 21/52 (40.4%) | 23/52 (44.2%) | 16/52 (30.8%) | 4 / 4 | `-7.7 pp` StrictCF vs 1,451-sph (`link6`/`hand` misses) |
| | `full_pc` | `92.5 s` | `398 ms` | 20/52 (38.5%) | 22/52 (42.3%) | 13/52 (25.0%) | 11 / 10 | 21 exact-mesh collisions caught |
| | `partial_pc` | `133.4 s` | `710 ms` | 19/52 (36.5%) | 19/52 (36.5%) | 12/52 (23.1%) | 7 / 26 | 33 exact-mesh collisions caught |
| **Track A: `VAMP (vamp.panda.rrtc)`** | `mesh` | `126.1 s` | `847 ms` | 20/52 (38.5%) | 21/52 (40.4%) | 17/52 (32.7%) | 4 / 2 | Fastest pure planning (`237 ms` med); flags `j6` limit |
| | `full_pc` | `101.5 s` | `459 ms` | 16/52 (30.8%) | 18/52 (34.6%) | 11/52 (21.2%) | 9 / 6 | Pure planning `134 ms` med |
| | `partial_pc` | `133.3 s` | `685 ms` | 22/52 (42.3%) | 24/52 (46.2%) | 12/52 (23.1%) | 3 / 18 | Exposes 10 occluded-wall dirty successes |

---

## Build, Package & Install

### System Prerequisites (Ubuntu / Debian)
```bash
sudo apt-get install -y build-essential cmake libfcl-dev libeigen3-dev libssl-dev pkg-config ffmpeg
```

### Editable / Local Install
```bash
pip install --no-build-isolation --no-deps -e .
# With MuJoCo + 1080P video extras:
pip install --no-build-isolation ".[all]"
```

### Build Distributable Wheel & Source Tarball (`dist/`)
```bash
python3 -m build --no-isolation
```

This builds both:
- `dist/fetchbench_protocol-2.1.0-cp3XX-cp3XX-linux_x86_64.whl` (includes compiled `_core*.so`, `libfetchbench_core.so`, and all SHA-256 locked assets including `collision_coacd/*.obj`)
- `dist/fetchbench_protocol-2.1.0.tar.gz` (complete sdist including C++17 sources, `CMakeLists.txt`, docs, examples, and tests)

---

## CLI Reference

```bash
fetchbench-eval info
fetchbench-eval calibrate [--backend dryrun|mujoco] [--robot-description-dir /path/to/franka_description] [--observation mesh|full_pc|partial_pc]
fetchbench-eval validate /path/to/submission_dir [--public-key key_id=/path/to/pub.pem]
fetchbench-eval reaudit /path/to/submission_dir --assets-root /path/to/assets [--mesh-source fetchbench_collision_coacd] [-o /path/to/out]
fetchbench-eval render /path/to/submission_dir [--task RigidObjBasket_0__t0] -o demo.mp4
fetchbench-eval replay /path/to/submission_dir [--task RigidObjBasket_0__t0]
```

Run tests:
```bash
pytest -q
```

---

## Citation

If you use `fetchbench-protocol` (FetchBench++) in your research or benchmark evaluations, please cite **both** our paper ([arXiv:2612.25782](https://arxiv.org/abs/2612.25782)) and the original **FetchBench** benchmark:

```bibtex
@article{zhou2026fetchbenchplusplus,
  title   = {Where Does Cluttered Manipulation Stand? A Six-Paradigm SOTA Audit on FetchBench++},
  author  = {Zhou, Yixuan and Huang, Tianyu and Wang, Hesheng},
  journal = {arXiv preprint arXiv:2612.25782},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.25782}
}

@inproceedings{han2024fetchbench,
  title     = {FetchBench: A Simulation Benchmark for Robot Fetching},
  author    = {Han, Beining and Parakh, Meenal and Geng, Derek and Defay, Jack A and Gan, Luyang and Deng, Jia},
  booktitle = {Proceedings of the 8th Conference on Robot Learning (CoRL)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {270},
  pages     = {3053--3071},
  year      = {2024},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v270/han25a.html}
}
```

---

## License

This repository is released under the **MIT License** — see [LICENSE](LICENSE) for details (`Copyright (c) 2026 Yixuan Zhou, Tianyu Huang, Hesheng Wang`).

Bundled third-party Franka FR3 URDF metadata retains its upstream license under [`src/fetchbench_protocol/assets/robot/franka-LICENSE.txt`](src/fetchbench_protocol/assets/robot/franka-LICENSE.txt).
