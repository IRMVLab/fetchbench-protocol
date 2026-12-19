# `fetchbench-protocol` (FetchBench++ v2.0)

[English](README.md) | **简体中文**

[![arXiv](https://img.shields.io/badge/arXiv-2612.25782-B31B1B.svg)](https://arxiv.org/abs/2612.25782)
[![在线榜单](https://img.shields.io/badge/Live_Leaderboard-IRMVLab_Pages-2F5E57.svg)](https://irmvlab.github.io/fetchbench-leaderboard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C++17 Core](https://img.shields.io/badge/Core-C%2B%2B17%20%2B%20FCL%200.7-00599C.svg)](CMakeLists.txt)

面向 **FetchBench++**（[Zhou et al., arXiv:2612.25782](https://arxiv.org/abs/2612.25782) · [公开排行榜](https://irmvlab.github.io/fetchbench-leaderboard/)）的开源标准化评测协议、零泄露 RPC 隔离框架、MuJoCo / Isaac Gym 双后端运行时与 C++17 精确网格碰撞审计 SDK，基于 **FetchBench**（[Han et al., CoRL 2024](https://proceedings.mlr.press/v270/han25a.html)，`princeton-vl/FetchBench-CORL2024 @ 2ed02606`）构建。

告别重复的仿真胶水代码、口径不一的碰撞审计脚本与零散的 RPC 服务——只需**一行 `import`、一行开跑**。

<p align="center">
  <img src="docs/assets/showcase_4cat_strictcf.gif" alt="FetchBench++ 四类场景 StrictCF 严格零碰撞成功回放" width="88%">
  <br>
  <em>当前最高 <code>StrictCF</code> 基线（<code>GraspGen + curobo_v2_fast (1,451 球)</code>，22/52 = 42.3% StrictCF，0/52 开局掉落）覆盖全部四类场景几何的真实 MuJoCo 零碰撞回放（由 <code>rep.export_video(...)</code> 直接导出）。</em>
</p>

### 为什么要发展 FetchBench++？（针对原 FetchBench 的核心痛点）

原始 [FetchBench（CoRL 2024）](https://proceedings.mlr.press/v270/han25a.html) 开创了杂乱受限空间抓取取物基准，但在实际科研复现与公平打榜中暴露出四个关键瓶颈，**FetchBench++（`fetchbench-protocol v2.0`）** 逐一给出工程级解法：

| 原版 FetchBench 的痛点 | FetchBench++（`v2.0`）的改进 |
|---|---|
| **环境老旧且评测极慢**：绑定已停更的 Python 3.8 Isaac Gym，串行跑完 52 题需 15–40 分钟，脚本与 cuRobo v0.6 强耦合 | **全量 52 题仅需约 `99 秒`（~1.6 分钟）**：现代 Python 3.10+ 8 路并行 MuJoCo（单卡 RTX 4090：`curobo_v2_fast`/`GraspGen` `92.5–107.4 s`，`VAMP` `101.5–126.1 s`，`OMPL Mesh` `198.5 s`），一行 `fb.evaluate(...)` 支持 `mujoco` / `isaacgym` 双后端 |
| **穿模“假成功”漏检与单凸包凹槽误报**：仅按 `z, x, e` 判分导致穿墙漏检，而上游粗单凸包 `collision_cvx/*.obj` 拉平了 FR3 真实凹槽（`link5` 凸出高达 `44.3 mm`、`hand` `19.3 mm`、`link6` `16.8 mm`） | **全量 52 题 `< 1 秒` C++17 FCL 0.7 精确网格审计**：内置 SHA-256 锁定的 **FR3 24 块真实凹分解网格 `collision_coacd/*.obj`（`0.001 mm` 最大欠包络、零外凸膨胀）**、静态场景 CAD、自碰撞与手持物逐帧审计（FK 加速 `2,829×`），给出严格零碰撞指标 **`StrictCF`** |
| **物理掉落与观测泄露 Bug**：PhysX 静置掉落、`FetchPtdCurobo` 点云模式下泄露 GT Mesh IK 碰撞、`attach_object_z_offset` 不一致（`2.5 mm` vs `7 mm`）、负数计时 Bug | **开局零掉落 `0/52`**（最大目标 Δz = `0.31 mm`，干净的 **52/52** 主分母）、严格 Partial-PC 零泄露隔离闸门 + Ed25519 签名回执、统一 `2.5 mm` 偏移与评测端单调时钟计时 |
| **赛道耦合、缺少归因诊断**：抓取与运动脚本强绑定，缺少可复现的统一 Track B 规划器与细粒度失败诊断 | 清晰解耦 **三赛道协议**（Track A 运动、Track B 抓取 + 开源锁定 OMPL `RRT-Connect`、Track C 联合）+ 时序 **7 桶失败归因** + 一键 1080P MP4 回放视频导出 |

---

## 架构设计与仓库边界

`fetchbench-protocol` 严格定位为**评测协议、仿真运行时与 C++17 精确网格审计工具库**，而非臃肿的算法大杂烩：

- **`src/fetchbench_protocol/`（核心 SDK）**：
  - 统一协议数据结构、`FBV2` 二进制帧协议 + JSON-RPC 2.0 自动协商传输、严格 Partial-PC 出站防泄露审计（`validate_partial_egress`）与 Ed25519 执行回执签名。
  - 可插拔 `SimBackend` 仿真运行时（默认 `MuJoCoSimBackend`，支持 8 路并行场景评测及与官方对齐的 35 N FR3 夹爪动力学，兼容 `IsaacGymSimBackend` 与 `DryRunSimBackend`）+ 官方 FetchBench 资产挂载器（`FetchBenchAssetLoader`）。
  - C++17 加速内核 `fetchbench_core`（`_core` pybind11 扩展 + `libfetchbench_core.so` C-ABI）：精确 FR3 正运动学（`2,829×` 加速）、OpenMP + FCL 0.7 `ExactMeshAuditor`（全量 52 题精确三角网格审计 `< 1 s`）、官方梯形速度重定时与表面/边采样。
  - 无头 EGL 1080P H.264（`avc1`、`yuv420p`、`+faststart`）离线轨迹回放与视频导出（`fb.export_video` / `fb.replay`）。
  - **仅内置唯一一个规划器**（`src/fetchbench_protocol/planners/ompl_rrtconnect.py`）：作为 Track B（抓取规划赛道）的开源锁定默认机械臂规划器（`ompl_rrtconnect` —— C++ OMPL `RRTConnect` + Mesh 精确 FCL BVH / 点云 5 mm 体素 `cKDTree` + 内置 C++ FR3 逆运动学，零私有 GPU 依赖）。
- **外部运动规划器 / 抓取生成器 / 端到端策略（`examples/` 或用户仓库）**：
  - 所有第三方算法均通过轻量 **`fb.Planner` 适配器**接入（若环境依赖冲突，可一行 `fb.serve()` 跨容器/跨环境通过 TCP/UDS RPC 评测）。

---

## 如何接入新方法：全三赛道统一基类 `fb.Planner`

只需继承 `fb.Planner` 并按赛道实现 1–2 个方法：

| 赛道 / 方法类型 | 基类 / 辅助工具 | 需要实现的方法 | 一行评测调用 |
|---|---|---|---|
| **Track A：运动规划**（OMPL、VAMP、cuRobo 等） | `class MyPlanner(fb.Planner)` | `plan_approach(req)`<br>`plan_retrieval(req)` | `fb.evaluate(MyPlanner(), track="motion_planning", observation="mesh")` |
| **Track B：抓取规划**（GraspGen、CGN 等） | `class MyGrasper(fb.Planner)` | `propose_grasps(req)` *（仅需 1 个方法）* | `fb.evaluate(MyGrasper(), track="grasp_planning", observation="partial_pc")` *（自动调用锁定版 `ompl_rrtconnect`）* |
| **Track C：组合流水线** | `fb.CombinedPipeline(grasper, planner)` | *无需重写——自由组合 Track B + Track A* | `fb.evaluate(fb.CombinedPipeline(MyGrasper(), MyPlanner()), track="joint_grasp_motion")` |
| **Track C：端到端策略**（VLA / 模仿学习 / 联合优化） | `class MyE2E(fb.Planner)` | `plan_approach(req)` *（同时返回 `path` 与 `grasp`）*<br>`plan_retrieval(req)` | `fb.evaluate(MyE2E(), track="joint_grasp_motion", observation="partial_pc")` |
| **函数式快速封装** | `fb.CallablePlanner(...)` | 直接传入普通 Python 函数 | `fb.evaluate(fb.CallablePlanner(propose_grasps=fn), track="grasp_planning")` |

### 跨容器 / 依赖隔离评测

在算法独立的 Conda 或 Docker 环境中一行启动服务：

```python
import fetchbench_protocol as fb
fb.serve(MyPlanner(), bind="0.0.0.0", port=18901)
```

在宿主机评测端一行运行全量 52 题（自动启用 `FBV2` 二进制 RPC 与 Partial-PC 零泄露隔离闸门）：

```python
report = fb.evaluate(
    "127.0.0.1:18901",             # 也支持多端池 ["127.0.0.1:18901", "127.0.0.1:18902"] 或 "pkg.mod:MyPlanner"
    track="motion_planning",       # "motion_planning" | "grasp_planning" | "joint_grasp_motion"
    observation="partial_pc",      # "mesh" | "full_pc" | "partial_pc"
    scenes="public52",             # "public52" | "smoke4" | list[str]
    backend="mujoco",              # "mujoco"（默认）| "isaacgym" | "dryrun"
    num_workers=8,
    # 可选规划器并发池（打破单锁串行瓶颈，无需手动分片合并 per_task.json）：
    # planner_gpus="0,1,2,3",      # 多卡独占并发（零争抢，正式上榜计时公平）
    # planner_gpus="0,0,0",        # 单卡研发分片加速（自动在 meta["shared_gpu_concurrency"] 标记）
    assets_root="/path/to/fetchbench/assets",
    robot_description_dir="/path/to/franka_description",
    record_replay=True,
    output_dir="./results/my_method",
)
print(report.table())
report.export_video("demo.mp4")    # 1080P H.264 (avc1) +faststart MP4
```

### `examples/` 参考适配器索引

| 适配器 | 赛道 | 说明 |
|---|---|---|
| [`examples/minimal_quickstart.py`](examples/minimal_quickstart.py) | Track A/C | 无 GPU 极速入门示例（`DryRunSimBackend` / `MuJoCoSimBackend`） |
| [`examples/ompl_adapter.py`](examples/ompl_adapter.py) | Track A | 通用 C++ OMPL 适配器（`--planner RRTConnect\|PRM\|BITstar\|...`，FCL 网格 / 5 mm 体素点云） |
| [`examples/curobo_v2_fast_adapter.py`](examples/curobo_v2_fast_adapter.py) | Track A/C | NVIDIA `curobo_v2_fast` 适配器（`CuRoboV2FastPlanner`，内置 SHA-256 校验的 1,451 球保守 FR3 模型） |
| [`examples/vamp_adapter.py`](examples/vamp_adapter.py) | Track A | KavrakiLab VAMP SIMD + CAPT 适配器（`vamp.panda.rrtc` + `vamp.Attachment`） |
| [`examples/graspgen_adapter.py`](examples/graspgen_adapter.py) | Track B | 官方 NVIDIA GraspGen（`graspgen_franka_panda`）适配器 |
| [`examples/e2e_policy_template.py`](examples/e2e_policy_template.py) | Track C | 联合抓取-运动优化 / VLA / 端到端策略极简模板 |

---

## FetchBench 场景资产说明

本工具包内置了锁定协议元数据、FR3 URDF（`franka_r3_coacd.urdf` 与历史 `franka_r3_cvx.urdf`）、**SHA-256 锁定的 FR3 24 块精确凹分解网格（`src/fetchbench_protocol/assets/robot/collision_coacd/*.obj`，Apache-2.0）** 与校验摘要（`src/fetchbench_protocol/assets/`）；**上游 FetchBench 3D 场景与物体 CAD 资产**由原论文仓库（[`princeton-vl/FetchBench-CORL2024`](https://github.com/princeton-vl/FetchBench-CORL2024)）单独分发：

- 运行全量 52 题时，只需下载上游 FetchBench 场景/物体资产并通过 `assets_root=...` 挂载（工具包自动加载经 SHA-256 校验的 `collision_coacd/*.obj`；仅在需要与旧版单凸包做 A/B 对照时传入 `auditor_mesh_source="fetchbench_collision_cvx"` 与 `robot_description_dir=...`）；
- 本地开发或 CI 零下载冒烟测试时，可省略 `assets_root`（或调用 `fb.create_synthetic_fetchbench_assets(...)`）直接在内置参数化场景上运行。

---

## 官方 52/52 实测参考基准（MuJoCo + C++17 ExactAuditor）

在官方 FetchBench `public52` 全量任务集（13 场景 × 4 任务，总计 780 任务，RTX 4090，`num_workers=8`，开局静置零掉落 `0/52`，最大目标 Δz = `0.31 mm`）上的实测结果：

| 赛道 / 方法 | 观测模态 | 全量耗时 (52题) | 中位规划耗时 | Official `z&x&e` | Fetch `z&x` | **StrictCF (零碰撞)** | 精确网格碰撞 `A/R` | 文献对标说明 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Track C: `GraspGen + curobo_v2_fast (1,451 球)`** | `mesh` | `107.4 s` | `775 ms` | 25/52 (48.1%) | 26/52 (50.0%) | **22/52 (42.3%)** | **0 / 3** | — |
| | `full_pc` | `99.9 s` | `1017 ms` | 20/52 (38.5%) | **22/52 (42.3%)** | **17/52 (32.7%)** | 4 / 7 | 对标 GraspGen Fig. 4 Complete-PC：**`41.2%`** |
| | `partial_pc` | `128.4 s` | `1279 ms` | 9/52 (17.3%) | 11/52 (21.2%) | 4/52 (7.7%) | 3 / 20 | 严格零 GT 泄露局部点云 |
| **Track A: `OMPL RRTConnect`** *(FCL / 5mm)* | `mesh` | `198.5 s` | `1029 ms` | 25/52 (48.1%) | **27/52 (51.9%)** | **21/52 (40.4%)** | 1 / 5 | 对标 FetchBench Table 3 `GA-Mesh-RRTConnect`：**`52.9%`** |
| | `full_pc` | `420.3 s` | `3146 ms` | 15/52 (28.8%) | **17/52 (32.7%)** | 10/52 (19.2%) | 11 / 6 | 对标 FetchBench Table 3 `GA-Ptd-RRTConnect`：**`30.6%`** |
| | `partial_pc` | `335.5 s` | `5954 ms` | 19/52 (36.5%) | 20/52 (38.5%) | 9/52 (17.3%) | 4 / 18 | 检出 10 例遮挡墙体穿模“假成功” |
| **Track A: `curobo_v2_fast (1,451 定制球)`** | `mesh` | **`98.7 s`** | `481 ms` | 23/52 (44.2%) | **25/52 (48.1%)** | **20/52 (38.5%)** | **0 / 4** | 对标 GraspGen Fig. 4 Oracle `GA-Mesh-CuRobo`：**`49.4%`** |
| | `full_pc` | `99.7 s` | `419 ms` | 17/52 (32.7%) | 21/52 (40.4%) | 12/52 (23.1%) | 5 / 7 | — |
| | `partial_pc` | `119.8 s` | `758 ms` | 24/52 (46.2%) | 25/52 (48.1%) | **14/52 (26.9%)** | 1 / 16 | Track A `partial_pc` 最高 StrictCF |
| **Track A: `curobo_v2_fast (61 官方球)`** | `mesh` | `100.9 s` | `558 ms` | 21/52 (40.4%) | 23/52 (44.2%) | 16/52 (30.8%) | 4 / 4 | 较 1,451 球下降 `-7.7 pp`（`link6`/`hand` 漏检） |
| | `full_pc` | `92.5 s` | `398 ms` | 20/52 (38.5%) | 22/52 (42.3%) | 13/52 (25.0%) | 11 / 10 | 精确网格审计检出 21 例碰撞 |
| | `partial_pc` | `133.4 s` | `710 ms` | 19/52 (36.5%) | 19/52 (36.5%) | 12/52 (23.1%) | 7 / 26 | 精确网格审计检出 33 例碰撞 |
| **Track A: `VAMP (vamp.panda.rrtc)`** | `mesh` | `126.1 s` | `847 ms` | 20/52 (38.5%) | 21/52 (40.4%) | 17/52 (32.7%) | 4 / 2 | 纯规划最快（中位 `237 ms`）；暴露 `j6` 限位差异 |
| | `full_pc` | `101.5 s` | `459 ms` | 16/52 (30.8%) | 18/52 (34.6%) | 11/52 (21.2%) | 9 / 6 | 纯规划中位 `134 ms` |
| | `partial_pc` | `133.3 s` | `685 ms` | 22/52 (42.3%) | 24/52 (46.2%) | 12/52 (23.1%) | 3 / 18 | 检出 10 例遮挡墙体穿模“假成功” |

---

## 构建、打包与安装

### 系统依赖（Ubuntu / Debian）
```bash
sudo apt-get install -y build-essential cmake libfcl-dev libeigen3-dev libssl-dev pkg-config ffmpeg
```

### 本地开发 / 完整安装
```bash
pip install --no-build-isolation --no-deps -e .
# 含 MuJoCo 仿真与 1080P 视频导出依赖：
pip install --no-build-isolation ".[all]"
```

### 构建可分发 Wheel 与源码包（`dist/`）
```bash
python3 -m build --no-isolation
```

生成产物包括：
- `dist/fetchbench_protocol-2.1.0-cp3XX-cp3XX-linux_x86_64.whl`（含编译后的 `_core*.so`、`libfetchbench_core.so` 与含 `collision_coacd/*.obj` 在内的全部 SHA-256 锁定资产）
- `dist/fetchbench_protocol-2.1.0.tar.gz`（完整源码包，含 C++17 源码、`CMakeLists.txt`、文档、适配器示例与测试集）

---

## 命令行工具（CLI）

```bash
fetchbench-eval info
fetchbench-eval calibrate [--backend dryrun|mujoco] [--robot-description-dir /path/to/franka_description] [--observation mesh|full_pc|partial_pc]
fetchbench-eval validate /path/to/submission_dir [--public-key key_id=/path/to/pub.pem]
fetchbench-eval reaudit /path/to/submission_dir --assets-root /path/to/assets [--mesh-source fetchbench_collision_coacd] [-o /path/to/out]
fetchbench-eval render /path/to/submission_dir [--task RigidObjBasket_0__t0] -o demo.mp4
fetchbench-eval replay /path/to/submission_dir [--task RigidObjBasket_0__t0]
```

运行单元测试：
```bash
pytest -q
```

---

## 引用格式（Citation）

如果 `fetchbench-protocol`（FetchBench++）对你的研究或基准评测有所帮助，请**同时引用**本论文（[arXiv:2612.25782](https://arxiv.org/abs/2612.25782)）与原始 **FetchBench** 基准论文：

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

## 开源协议（License）

本仓库采用 **MIT License** 开源，详见 [LICENSE](LICENSE)（`Copyright (c) 2026 Yixuan Zhou, Tianyu Huang, Hesheng Wang`）。

随仓库附带的 Franka FR3 URDF 元数据沿用其上游开源许可协议，详见 [`src/fetchbench_protocol/assets/robot/franka-LICENSE.txt`](src/fetchbench_protocol/assets/robot/franka-LICENSE.txt)。
