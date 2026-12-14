# Upstream Alignment, Bug Fixes & Pluggable Physics Semantics (FetchBench++ v2.0)

This document specifies how `fetchbench-protocol` aligns to official **FetchBench** (`princeton-vl/FetchBench-CORL2024 @ 2ed02606aff62372e842d6238517ebc248500da6`), which upstream and legacy harness bugs it fixes, and how simulator-independent diagnostic fidelity is verified.

---

## 1. Anchor & Provenance Lock

`fetchbench-protocol` supports two aligned physics backends:

- **Default backend (`backend="mujoco"`)**: high-speed MuJoCo 3.x/4.x C++ rigid-body backend (`src/fetchbench_protocol/runtime/mujoco_backend.py`) with multi-worker scene execution, zero settling drops (`0/52`, `max Δz = 0.31 mm`), headless EGL depth/segmentation cameras, and FR3 gripper clamping aligned to FetchBench's steady-state velocity-control force (`damping 700 × target speed 0.05 = 35 N`, within the `140 N` URDF effort ceiling).
- **Upstream anchor backend (`backend="isaacgym"`)**: directly imports unmodified official FetchBench base classes inside an isolated Python 3.8 worker (`src/fetchbench_protocol/runtime/ig_worker.py`):
  - `FetchBase` / `FetchPointCloudBase` (PhysX contact settings, asset loader, dual 640×480 depth cameras, segmented point clouds, `eval()` predicates)
  - `FetchSolutionBase` (OSC Cartesian insertion `pre_grasp_offset * 1.05`, velocity-mode gripper `90` steps @ `700 × 0.05 = 35 N` steady-state clamp / `140 N` effort ceiling, `+20 mm` world-Z retract, `600`-step `repeat()` hold)

without instantiating legacy cuRobo v0.6 `MotionGen` / `IKSolver`. Every Isaac Gym run hashes the 10 locked upstream files against `src/fetchbench_protocol/assets/upstream_lock.json` and verifies all live simulator invariants directly off the instantiated environment (`sim_invariants.json`).

---

## 2. Alignment & Bug-Fix Matrix

| Protocol Dimension | Official FetchBench (`2ed02606`) | Legacy v1.2 Harnesses | **FetchBench++ v2.0 (`fetchbench-protocol`)** |
|---|---|---|---|
| **Retrieval Target** | 2 SE(3) free-space poses `[-0.20, ±0.25, 0.66]` solved via online IK | Hardcoded single-config `Q_free` (`[-0.31, ...]`) | **Official 2 SE(3) free-space poses** (`FREE_SPACE_GOAL_POSES`); optional `permitted_joint_goals` for backward A/B |
| **Trajectory Retiming** | Per-joint FR3 `V_MAX*0.1`, `A_MAX*0.1`, `dt=0.01`, `num_step_repeat=2`; `+10` hold steps in Mesh (omitted in Ptd) | Scalar `min(V_MAX)*0.1` cosine ramp, no hold steps | **Official per-joint trapezoidal retimer + `+10` hold steps uniformly across all modes** (`retime_profile="official"`); `cosine_legacy` kept only as explicit A/B flag |
| **Finger Contact Check (P0 Bug)** | `finger_goal_obj_contact()` returns `{'left': arr, 'right': arr}` | Naive `bool(np.asarray(dict).reshape(-1)[0])` → **always `True` (100%)**! | **FIXED**: explicitly parses `bool(c["left"][0]) and bool(c["right"][0])` on both grasp close and retract |
| **`attach_object_z_offset`** | `0.0025 m` in `FetchMeshCurobo.yaml`, `0.007 m` in `FetchPtdCurobo.yaml` | Inconsistent across modes | **Unified `0.0025 m` across all 3 observation modes** |
| **PointCloud IK Leakage** | `FetchPtdCurobo` used GT Mesh `ik_collision` inside PointCloud mode | Fixed only partially per-script | **Strict zero-leakage egress gate** (`validate_partial_egress`) across all 3 tracks × 3 phases |
| **Mesh Mode Delivery** | Direct filesystem read of CAD `.obj` paths inside evaluator | Host CAD path sharing / non-isolated | **Explicit `MeshAsset` (vertices/faces/TF) + `CuboidAsset` delivered by value over RPC** (zero filesystem sharing) |
| **Exact-Mesh GT Audit** | None (only Isaac Gym `e_threshold=0.10 m`); upstream `collision_cvx/*.obj` shrink-wraps concave FR3 links by up to `44.3 mm` (`link5`) / `19.3 mm` (`hand`) / `16.8 mm` (`link6`) | Divergent Python auditors (inconsistent `k_start` & lift, no self-col, skipped `link0`, silent convex-hull fallback, 3–5 min runtime) | **Single authoritative C++17 FCL 0.7 `ExactMeshAuditor` (`v2.1.0`)**: `k_start=1` + `+2.5 mm` lift on retrieval, **full self-collision**, **`panda_link0` checked**, **per-frame finger widths**, **bundled SHA-256 locked 24-piece FR3 CoACD concave decompositions (`collision_coacd/*.obj`, `0.001 mm` max underfill & zero outward bloat beyond `conv(visual/*.dae)`)**, explicit `contact_policy.json`, legacy `fetchbench_collision_cvx` opt-in, **< 1 s for all 52 tasks** |
| **Score Denominator & Masks** | Full 52 tasks | Hardcoded `/50` & `/48` masks mixing Isaac Gym settling bugs & Track-A GA IK infeasibility | **Full 52/52 primary denominator** (MuJoCo `0/52` settling drops), with separated `physics_defects` vs `track_a_ga_infeasible` + `legacy_v12_masks` retained for historical `/50` & `/48` comparison |
| **Timing Bug** | `FetchMeshCuroboPtdCGNBeta` had `computing_time += st - time.time()` (negative!) | Fixed per-script | **Evaluator-authoritative monotonic wall clock**; `build + ik + plan == total_wall` enforced by `validate_submission` |
| **7-Bucket Attribution** | None (only `z, x, e`) | Relied on planner `reason` strings + broken contact check | **Authoritative chronological 7-bucket classifier** (`classify_failure_bucket`), zero trust in planner strings |

---

## 3. Pluggable Physics Engine Contract (`SimBackend`) & Calibration

Because physics engines evolve (Isaac Gym → MuJoCo / Isaac Sim / Genesis), `fetchbench-protocol` separates the **protocol semantics** (observation boundaries, budget enforcement, retiming, C++ exact-mesh audit, 7-bucket attribution, receipts) from the **physics engine** via `SimBackend`.

Any new physics backend must pass two calibration gates before claiming FetchBench++ comparability:

1. **Automated Defect-Exposure Calibration (`fb.calibrate_backend`)**:
   - 11 controlled fault-injection scenarios verifying 100% accuracy across all 7 failure buckets (`success`, `start_invalid`, `approach_plan_fail`, `approach_collision`, `physical_grasp_slip`, `retrieval_plan_fail`, `retrieval_collision`) plus budget timeout rejection, Partial-PC unobservable carried object detection, and C++ GT exact-mesh obstacle detection.
2. **Baseline Anchor Sanity Check**:
   - On the full 52-task public benchmark (MuJoCo 35 N official-aligned gripper + C++17 `ExactMeshAuditor`), baseline anchors stay closely aligned with published FetchBench / GraspGen reference numbers — verified at `GA-Mesh-RRTConnect` `51.9%` Fetch `z&x` (vs FetchBench CoRL 2024 `52.9%`), `GA-Mesh-CuRobo` `48.1%` / `50.0%` masked (vs NVIDIA GraspGen Fig. 4 Isaac Sim Oracle `49.4%`), and `GraspGen Full-PC` `42.3%` (vs GraspGen Fig. 4 Complete-PC `41.2%`), with `0/52` settling drops (`max Δz <= 0.31 mm`).
