# IK Solver Benchmark & Branch-Locked IK on Medra Robot Models (YAM & UR3e)

CPU benchmark and drop-in branch-locked IK solver evaluated on Medra's public robot descriptions (`yam.urdf` / `yam.xml` from `medra-ai/i2rt` and `ur3e.urdf` from `medra-ai/optik`):

1. **Optik `v0.5.3+medra`** — released wheel (`apply_angle_between_two_vectors_constraint`)
2. **Optik PR #8 (`ed59e50`)** — built from `medra-ai/optik#8` (`apply_angle_between_two_vectors_constraint_newton`)
3. **Mink `1.4.0`** (MuJoCo `4.0.1` + DAQP) + our custom 35-line [`ConeLimit`](mink_cone_limit.py)
4. **PyRoki** (JAX CPU, `388e43e`) + custom smooth cone hinge residual
5. **`branch_locked_ik`** ([`branch_locked_ik.py`](branch_locked_ik.py), MIT) — drop-in `ik_medra` signature plus full-path `plan_path(...)`:
   - **Lookahead branch selection:** tries the primary Optik `quality` branch first; if it cannot finish the path under the `0.5 rad` step cap, `1.5 mm` tip lock, and `30°` cone, simulates every distinct starting branch (all 8 closed-form analytic branches on UR3e via MIT-licensed [`ur3e_analytic_ik.py`](ur3e_analytic_ik.py); multi-start Optik seeds on YAM) and picks the completing branch with the smallest total joint motion.
   - **Automatic lift-clear reconfiguration:** if no single starting branch can finish, retracts the tip smoothly along the pipette axis to clearance height under the cone, switches posture in open air (cone relaxed, bounded steps), re-approaches under the cone, and completes the move.
   - **`INFEASIBLE` edge signal:** returned only if both fail. Upstream motion planners (e.g. OMPL) treat `INFEASIBLE` as an invalid edge and route around it automatically — no silent branch flips and no manual intervention.

> **Custom code disclosure:** Mink does not ship a built-in tool-axis cone limit. `ConeLimit(mink.Limit)` ([`mink_cone_limit.py`](mink_cone_limit.py)), `BranchLockedIK` ([`branch_locked_ik.py`](branch_locked_ik.py)), and the clean-room UR3e analytic solver ([`ur3e_analytic_ik.py`](ur3e_analytic_ik.py)) are our own MIT-licensed code included in this repository. Robot models in [`models/`](models/NOTICE.md) are attributed to `medra-ai/i2rt` (MIT) and `medra-ai/optik` (MIT OR Apache-2.0).

---

## Exact Optik Config (Headline Rows)

So Medra engineers can check our Optik invocation directly before reading any numbers:

```python
import math, optik

# Headline baseline: single-threaded, seeded from previous waypoint q_prev
# (Secondary rows also report Optik's default 10-thread speed mode and 10-thread quality mode.)
robot = optik.Robot.from_urdf_file("models/ur3e_kinematics.urdf", "ur_base_link", "ur_ee_link")
robot.set_parallelism(1)  # headline = 1T (eliminates multi-thread race flips); default = all cores (10T)

cfg_speed = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)
# Secondary quality row: optik.SolverConfig(solution_mode="quality", max_time=0.02, tol_f=1e-8)

tool_axis_local = [0.0, 0.0, 1.0]        # +Z in EE frame (from optik/tests/test_constraint.rs)
target_vec_world = [0.0, 0.0, -1.0]      # world -Z (vertical down)
ee_offset = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # identity [px, py, pz, qw, qx, qy, qz]
max_angle = math.radians(30.0)

# Test 2A & 10k tracking (released optik v0.5.3+medra):
sol = robot.ik_medra(cfg_speed, target_pose_medra, q_prev)
q_cand = sol[0] if sol is not None else q_prev
q_proj = robot.apply_angle_between_two_vectors_constraint(
    tool_axis_local, target_vec_world, max_angle, ee_offset, q_cand, cfg_speed
)

# Optik PR #8 (ed59e50) — angle-only Gauss-Newton projector (tip free by design):
q_pr8 = robot.apply_angle_between_two_vectors_constraint_newton(
    tool_axis_local, target_vec_world, max_angle, ee_offset, q_seed, max_iters=50, tol=1e-3
)
```

---

## Summary

- **Optik wins cold-start / unseeded global IK (`100%` at `0.07–0.08 ms` p50).** Optik runs multi-restart nonlinear optimization internally; single-seed Mink (`45.5%` YAM / `28.5%` UR3e) and single-seed PyRoki (`44.4%` YAM / `26.9%` UR3e) are local solvers that get stuck from distant random seeds. On warm-started poses (`±0.2 rad`), Mink reaches **`99.9%` YAM / `99.8%` UR3e / `100.0%` `yam.xml`** (`0.11 ms` p50) and PyRoki reaches **`99.2%` YAM / `99.6%` UR3e** (`0.07–0.09 ms` p50, sub-micron accuracy).
- **Optik PR #8 fixes branch jumps under its own contract (angle-only, tip free, `~0.002 ms` p95).** Built verbatim from `medra-ai/optik#8`, `apply_angle_between_two_vectors_constraint_newton` produces **0 jumps** and **100% cone compliance** on OMPL-style cone-only geodesic projection at ~2 µs in Rust (125× faster than Mink). Because PR #8 constrains only the 1D angle residual, active projections displace the tip **`48 mm` median / `85–133 mm` max**. That drift only matters if the same step also needs the tip pinned — Medra's private planner may handle tip-pinning elsewhere, as PR #10 does for the sampling projector.
- **When both tip pinning and cone continuity are required in one step:** across **10,000 random 20-step cone paths per robot**, `branch_locked_ik` completes **`98.99%` of UR3e paths** (`96.20%` direct, `2.75%` lookahead, `0.04%` auto-reconfig, `1.01%` `INFEASIBLE`) and **`90.29%` of YAM paths** (`89.81%` direct, `0.29%` lookahead, `0.19%` auto-reconfig, `9.71%` `INFEASIBLE`) with **0 silent jumps, 0 tip errors `> 1.5 mm`, and 0 cone violations** — outperforming every baseline on overall clean completion (`PyRoki`: `96.51%` UR3e / `88.72%` YAM; `plain mink`: `91.37%` / `85.40%`; `optik v0.5.3 1T`: `35.96%` / `63.36%`; `optik PR #8`: `0.29%` / `0.03%`). On the non-direct paths where a single starting branch cannot finish, `74–100%` of baseline runs silently jumped, drifted, or failed.

---

## Assumptions, Environment & Planner Config Note

- **Machine & versions:** Apple Silicon (`arm64`, 10-core CPU), macOS 15.6.1, Python `3.12.16`, `optik-py 0.5.3+medra`, `optik` PR #8 (`ed59e50`), `mink 1.4.0`, `mujoco 4.0.1`, `daqp 0.11.2`, `pyroki` (`388e43e`), `jax 0.12.1`.
- **Assumed pipette tool frame & cone axis:** `tool_axis_local = [0, 0, 1]` (`+Z` in EE frame), `target_vec_world = [0, 0, -1]` (world `-Z`), `ee_offset = identity`, taken directly from `medra-ai/optik/crates/optik/tests/test_constraint.rs` (`AXIS_IN_TIP = (0, 0, 1)`, `AXIS_TARGET = (0, 0, -1)` on `ur_base_link -> ur_ee_link`) and applied identically to `base_link -> link_6` on `medra-ai/i2rt` YAM.
- **FK parity (verified before benchmarking):** Optik `v0.5.3` vs PR #8: `0.00e+00`; Optik vs UR3e analytic solver: `9.99e-16` (`500/500` exact recovery to `6.9e-13 rad`); Optik vs MuJoCo/Mink: `3.2e-16 m` (YAM) / `3.8e-16 m` (UR3e); Optik vs PyRoki (float32): `1.7e-07 m` (YAM) / `9.6e-08 m` (UR3e).
- **How Optik is called in Medra's planner:** Medra's planner lives in private `medra-ai/medra_robotics` (referenced in `optik` PRs #8, #10, #11), so the production `ik_medra` call site is not public. Optik's own defaults (`Robot::from_urdf_file` + `SolverConfig::default()`, also used in `test_constraint.rs`) are all-core `speed` mode (`10T, speed`). To avoid inflating jumps from thread races, **single-threaded seeded (`1T, speed`)** and **PR #8** are the **headline** Optik rows below; `10T, speed` (default) and `10T, quality` are marked **secondary**.

---

## 1. 1,000-Pose IK Benchmark

Identical targets and seeds per solver. Success: `pos_err <= 1.0 mm`, `rot_err <= 10.0 mrad` (`0.57°`), joints within limits (`±1e-3 rad`). Errors are medians over successful solves.

### YAM (`yam_kinematics.urdf`, 1,000 poses)

| Regime | Solver | Success | p50 (ms) | p95 (ms) | Med Pos Err (mm) | Med Rot Err (mrad) |
|---|---|---:|---:|---:|---:|---:|
| **Cold-start (random seed)** | `optik v0.5.3` (1T, speed) | **100.0%** | 0.073 | 0.282 | 0.0366 | 0.0200 |
| | `optik v0.5.3` (10T, speed, *default*) | **100.0%** | **0.071** | **0.122** | 0.0380 | 0.0201 |
| | `mink 1.4.0` (MuJoCo+DAQP) | 45.5% | 2.499 | 3.219 | 0.2976 | 0.0287 |
| | `PyRoki` (JAX CPU, dense Cholesky)* | 44.4% | 0.151 | 0.247 | **0.0001** | **0.0002** |
| **Warm-start (`±0.2 rad`)** | `optik v0.5.3` (1T, speed) | **100.0%** | **0.035** | **0.051** | 0.0426 | 0.0176 |
| | `optik v0.5.3` (10T, speed, *default*) | **100.0%** | 0.058 | 0.099 | 0.0397 | 0.0186 |
| | `mink 1.4.0` (MuJoCo+DAQP) | 99.9% | 0.109 | 0.414 | 0.2862 | 0.0362 |
| | `PyRoki` (JAX CPU, dense Cholesky)* | 99.2% | 0.070 | 0.111 | **0.0001** | **0.0002** |

*\*PyRoki one-time JIT compile excluded: `0.62 s` (cold) / `0.48 s` (warm). Native `yam.xml` in Mink-only: `37.3%` cold (`2.57 ms` p50), **`100.0%` warm** (`0.108 ms` p50, `0.253 ms` p95).*

### UR3e (`ur3e_kinematics.urdf`, 1,000 poses)

| Regime | Solver | Success | p50 (ms) | p95 (ms) | Med Pos Err (mm) | Med Rot Err (mrad) |
|---|---|---:|---:|---:|---:|---:|
| **Cold-start (random seed)** | `optik v0.5.3` (1T, speed) | **100.0%** | 0.126 | 0.527 | 0.0363 | 0.0213 |
| | `optik v0.5.3` (10T, speed, *default*) | **100.0%** | **0.084** | **0.169** | 0.0379 | 0.0211 |
| | `mink 1.4.0` (MuJoCo+DAQP) | 28.5% | 2.588 | 2.983 | 0.3253 | 0.0291 |
| | `PyRoki` (JAX CPU, dense Cholesky)* | 26.9% | 0.208 | 0.307 | **0.0001** | **0.0002** |
| **Warm-start (`±0.2 rad`)** | `optik v0.5.3` (1T, speed) | **100.0%** | **0.036** | **0.056** | 0.0417 | 0.0144 |
| | `optik v0.5.3` (10T, speed, *default*) | **100.0%** | 0.063 | 0.116 | 0.0399 | 0.0165 |
| | `mink 1.4.0` (MuJoCo+DAQP) | 99.8% | 0.113 | 0.524 | 0.3092 | 0.0357 |
| | `PyRoki` (JAX CPU, dense Cholesky)* | 99.6% | 0.089 | 0.132 | **0.0001** | **0.0002** |

*\*PyRoki one-time JIT compile excluded: `0.55 s` (cold) / `0.54 s` (warm).*

---

## 2. 30° Pipette Levelness Cone Continuity Benchmark

5 smooth 100-waypoint paths per robot (500 waypoints each; 38–54% exceed 30°, peaking at 47°–54°). A branch jump is `max |q_t - q_{t-1}| > 0.5 rad`.

- **Test 2A (Cartesian Path Tracking):** Tip locked `<= 1.5 mm` + `<= 30°` cone, seeded from `q_{t-1}`.
- **Test 2B (OMPL Cone-Only Projection — PR #8 contract):** Tip position **free**, matching `medra-ai/optik#8`.
- **Test 2C (Tip-Pinned Geodesic Projection — PR #10 contract):** Tip locked `<= 1.5 mm` + `<= 30°` cone.

### UR3e — 30° Pipette Cone (5 × 100 waypoints)

| Test | Solver | Tier | Success | Jumps (`>0.5 rad`) | Max Jump (rad) | Pos Err Med / Max (mm) | p50 / p95 (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| **2A: Path track** | **`optik v0.5.3` (1T, speed + cone)** | **Headline** | 100.0% | **14** | 3.212 | 0.05 / 0.2 | 0.080 / 0.255 |
| *(tip locked)* | **`optik PR #8` (1T, speed + Newton)** | **Headline** | 55.6%* | **9** | 3.212 | 0.09 / 68.5 | **0.052 / 0.139** |
| | **`mink 1.4.0` (`FrameTask + ConeLimit`)** | **Headline** | **100.0%** | **0** | **0.043** | 0.04 / 0.7 | 0.096 / 3.370 |
| | **`PyRoki` (JAX CPU + cone hinge)** | **Headline** | **100.0%** | **0** | 0.050 | **0.01 / 0.1** | 0.175 / 0.226 |
| | **`branch_locked_ik` (Optik qual + Mink)** | **Headline** | **100.0%** | **0** | 0.048 | 0.03 / 0.5 | 0.151 / **0.173** |
| | `optik v0.5.3` (10T, speed — *default*) | Secondary | 100.0% | 131 | 5.814 | 0.05 / 0.1 | 0.105 / 0.214 |
| | `optik v0.5.3` (10T, quality) | Secondary | 100.0% | 54 | 5.948 | 0.07 / 0.2 | 0.126 / 20.273 |
| **2B: OMPL cone-only** | **`optik PR #8` (Newton cone proj)** | **Headline** | **100.0%** | **0** | **0.026** | 48.5‡ / 85.0 | **0.001 / 0.002** |
| *(tip free)* | **`mink 1.4.0` (`Posture + ConeLimit`)** | **Headline** | **100.0%** | **0** | 0.027 | 46.9‡ / 70.2 | 0.009 / 0.211 |
| | **`PyRoki` (JAX CPU, cone only)** | **Headline** | **100.0%** | **0** | **0.026** | 45.9‡ / 70.4 | 0.104 / 0.184 |
| **2C: Tip-pinned proj** | **`optik v0.5.3` (1T, speed)** | **Headline** | 100.0% | **6** | 3.498 | 0.00 / 0.1 | 0.001 / 0.453 |
| *(tip locked)* | **`optik PR #8` (Newton — unpinned ref.)** | **Headline** | 55.6%* | **0** | 0.026 | 48.5‡ / 85.0 | **0.001 / 0.002** |
| | **`mink 1.4.0` (`pos lock + ConeLimit`)** | **Headline** | **100.0%** | **0** | 0.031 | **0.00 / 0.03** | 0.012 / 0.281 |
| | **`PyRoki` (JAX CPU, pos lock + cone)** | **Headline** | **100.0%** | **0** | 0.030 | **0.00 / 0.02** | 0.157 / 0.249 |
| | **`branch_locked_ik` (Optik qual + Mink)** | **Headline** | **100.0%** | **0** | **0.022** | 0.02 / 0.5 | 0.100 / **0.108** |
| | `optik v0.5.3` (10T, speed — *default*) | Secondary | 100.0% | 106 | 5.909 | 0.00 / 0.1 | 0.001 / 0.116 |
| | `optik v0.5.3` (10T, quality) | Secondary | 100.0% | 6 | 3.498 | 0.00 / 0.1 | 0.001 / 20.042 |

*\*PR #8 satisfies the 30° cone on 100% of steps (`0` cone violations), but does not constrain tip position. ‡Median drift over active (>30°) steps.*

### YAM — 30° Pipette Cone (5 × 100 waypoints)

| Test | Solver | Tier | Success | Jumps (`>0.5 rad`) | Max Jump (rad) | Pos Err Med / Max (mm) | p50 / p95 (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| **2A: Path track** | **`optik v0.5.3` (1T, speed + cone)** | **Headline** | 100.0% | 0 | 0.425 | 0.05 / 0.1 | 0.062 / 0.105 |
| *(tip locked)* | **`optik PR #8` (1T, speed + Newton)** | **Headline** | 52.8%* | 0 | **0.025** | 0.10 / 132.7 | **0.048 / 0.062** |
| | **`mink 1.4.0` (`FrameTask + ConeLimit`)** | **Headline** | **100.0%** | **0** | 0.039 | 0.04 / 0.5 | 0.087 / **0.108** |
| | **`PyRoki` (JAX CPU + cone hinge)** | **Headline** | **100.0%** | **0** | 0.040 | **0.004 / 0.02** | 0.151 / 0.209 |
| | **`branch_locked_ik` (Optik qual + Mink)** | **Headline** | **100.0%** | **0** | 0.039 | 0.04 / 0.5 | 0.158 / 0.180 |
| | `optik v0.5.3` (10T, speed — *default*) | Secondary | 100.0% | 0 | 0.425 | 0.05 / 0.1 | 0.099 / 0.164 |
| | `optik v0.5.3` (10T, quality) | Secondary | 100.0% | 0 | 0.425 | 0.08 / 0.2 | 0.129 / 20.185 |
| **2B: OMPL cone-only** | **`optik PR #8` (Newton cone proj)** | **Headline** | **100.0%** | **0** | **0.025** | 47.5‡ / 132.7 | **0.001 / 0.002** |
| *(tip free)* | **`mink 1.4.0` (`Posture + ConeLimit`)** | **Headline** | **100.0%** | **0** | **0.025** | 39.1‡ / 109.0 | 0.010 / 0.254 |
| | **`PyRoki` (JAX CPU, cone only)** | **Headline** | **100.0%** | **0** | 0.036 | 39.0‡ / 105.2 | 0.075 / 0.344 |
| **2C: Tip-pinned proj** | **`optik v0.5.3` (1T, speed)** | **Headline** | 100.0% | 0 | 0.425 | 0.00 / 0.1 | 0.001 / 0.035 |
| *(tip locked)* | **`optik PR #8` (Newton — unpinned ref.)** | **Headline** | 52.8%* | **0** | **0.025** | 47.5‡ / 132.7 | **0.001 / 0.002** |
| | **`mink 1.4.0` (`pos lock + ConeLimit`)** | **Headline** | **100.0%** | **0** | 0.034 | **0.00 / 0.04** | 0.012 / 0.313 |
| | **`PyRoki` (JAX CPU, pos lock + cone)** | **Headline** | **100.0%** | **0** | 0.030 | **0.00 / 0.04** | 0.142 / 0.660 |
| | **`branch_locked_ik` (Optik qual + Mink)** | **Headline** | **100.0%** | **0** | 0.034 | 0.02 / 0.5 | 0.100 / **0.109** |
| | `optik v0.5.3` (10T, speed — *default*) | Secondary | 100.0% | 0 | 0.425 | 0.00 / 0.1 | 0.001 / 0.058 |
| | `optik v0.5.3` (10T, quality) | Secondary | 100.0% | 0 | 0.425 | 0.00 / 0.1 | 0.001 / 20.047 |

---

## 3. 10,000-Path Property Test & Baseline Comparison

[`test_branch_locked_property.py`](test_branch_locked_property.py) and [`bench_10k_comparison.py`](bench_10k_comparison.py) run the exact same **10,000 random 20-step cone paths per robot** (200,000 poses per robot; 85% normal transfers, 15% large excursions crossing 32°–60° tilt).

### `branch_locked_ik` (`plan_path`: Lookahead + Lift-Clear Auto-Reconfiguration)

Asserts **0 silent jumps (`<= 0.5 rad`)**, **tip error `<= 1.5 mm`**, **cone `<= 30.5°`**, and **joint limits** on every accepted path (or returns `INFEASIBLE` for the motion planner to route around).

| Robot | Solved Cleanly | Direct | Lookahead | Auto-Reconfig | `INFEASIBLE` | Silent Jumps / Tip `>1.5 mm` / Cone `>30.5°` |
|---|---:|---:|---:|---:|---:|---:|
| **UR3e** | **9,899 (`98.99%`)** | 9,620 (`96.20%`) | **275 (`2.75%`)** | **4 (`0.04%`)** | **101 (`1.01%`)** | **0 / 0 / 0** |
| **YAM** | **9,029 (`90.29%`)** | 8,981 (`89.81%`) | **29 (`0.29%`)** | **19 (`0.19%`)** | **971 (`9.71%`)** | **0 / 0 / 0** |

### Head-to-Head Across All 10,000 Paths & on the Hard (Non-Direct) Subset

| Robot | Solver | Clean (All 10k) | Jump Paths | Tip `>1.5 mm` Paths | Cone `>30.5°` Paths | On Hard Subset (`379` UR3e / `1,046` YAM paths): Clean / Jumped / Drifted / Failed |
|---|---|---:|---:|---:|---:|---|
| **UR3e** | **`branch_locked_ik` (`plan_path`)** | **98.99%** | **0** | **0** | **0** | **73.6% solved cleanly** (`275` lookahead + `4` reconfig), `26.4%` `INFEASIBLE` (0 silent defects) |
| | `optik v0.5.3` (1T speed) | 35.96% | 5,753 | 2 | 0 | `6.3%` clean / `38.5%` jumped / `0.0%` drifted / `55.1%` failed |
| | `optik PR #8` (1T speed + Newton)* | 0.29%* | 2,553 | 9,955* | 0 | `0.0%` clean / `38.0%` jumped / `62.0%` drifted* / `0.0%` failed |
| | `mink + ConeLimit` (plain) | 91.37% | 142 | 859 | 149 | `13.5%` clean / `30.3%` jumped / `56.2%` drifted / `0.0%` failed |
| | `PyRoki` (JAX CPU) | 96.51% | 12 | 349 | 0 | `25.6%` clean / `2.6%` jumped / `71.5%` drifted / `0.3%` failed |
| **YAM** | **`branch_locked_ik` (`plan_path`)** | **90.29%** | **0** | **0** | **0** | **4.6% solved cleanly** (`29` lookahead + `19` reconfig), `95.4%` `INFEASIBLE` (0 silent defects) |
| | `optik v0.5.3` (1T speed) | 63.36% | 1,367 | 0 | 0 | `3.4%` clean / `0.4%` jumped / `0.0%` drifted / `96.2%` failed |
| | `optik PR #8` (1T speed + Newton)* | 0.03%* | 1 | 9,997* | 0 | `0.0%` clean / `0.1%` jumped / `99.9%` drifted* / `0.0%` failed |
| | `mink + ConeLimit` (plain) | 85.40% | 371 | 1,459 | 600 | `4.5%` clean / `33.7%` jumped / `61.8%` drifted / `0.0%` failed |
| | `PyRoki` (JAX CPU) | 88.72% | 35 | 1,128 | 0 | `7.0%` clean / `2.7%` jumped / `74.2%` drifted / `16.2%` failed |

*\*`optik PR #8` is angle-only, tip-free by design; shown for reference on this tip-pinned test (`0` cone violations across all 20,000 paths).*

**Note on YAM's `9.71%` `INFEASIBLE` rate:** Most YAM `INFEASIBLE` paths are kinematically impossible for every solver tested — the random path generator asks for a 50–60° tilted endpoint near YAM's workspace edge clamped back to `<= 30°` at the same tip position, which hits YAM's tight joint stops (`[0, 3.65]`, `[0, 3.13]`, `[-1.57, 1.57]`). On that exact subset, `optik v0.5.3` fails `96.2%` and plain Mink/PyRoki jump or drift on `93–95%`.

### Waypoint Spacing Check (`10k 20-wp` vs `5×100` vs Realistic `50-wp`)

The 10k 20-step paths are ~2.5× coarser than the 5×100 paths (`L2 p50 = 0.055 rad` / `~10 mm`, `p95 = 0.097–0.103 rad` / `~23 mm`, vs `L2 p50 = 0.022–0.025 rad` / `3.5–4.2 mm`, `p95 = 0.040–0.041 rad` / `8.6–9.8 mm`). To verify Optik's jump rate is not an artifact of coarser spacing, [`bench_realistic_spacing.py`](bench_realistic_spacing.py) re-runs 1,000 paths at **50 waypoints/path** (`L2 p50 = 0.0214–0.0217 rad` / `3.7–4.2 mm`, `p95 = 0.038–0.040 rad` / `9.1 mm`, matching the 5×100 spacing):

| Robot (1,000 × 50-wp, `~4 mm` step) | `branch_locked_ik` (`plan_path`) | `optik v0.5.3` (1T speed) | `mink + ConeLimit` (plain) |
|---|---|---|---|
| **UR3e** | **98.5% solved** (`964` direct, `21` lookahead, `15` `INFEASIBLE`), **0 jumps / 0 drift** | `30.5%` clean, **`637` (`63.7%`) jump paths**, `151` fail | `91.2%` clean, `24` jump, `88` drift, `20` cone |
| **YAM** | **89.8% solved** (`896` direct, `1` lookahead, `1` reconfig, `102` `INFEASIBLE`), **0 jumps / 0 drift** | `65.6%` clean, **`112` (`11.2%`) jump paths**, `279` fail | `85.3%` clean, `55` jump, `147` drift, `74` cone |

Optik's jump rate on UR3e actually increases slightly at realistic 4 mm spacing (`57.5%` → `63.7%` of paths) because finer steps trigger more cone-boundary projections, matching the earlier 5×100 result (`4/5 = 80%` of UR3e paths jumped).

---

## Experiments: UR3e Analytic Fixed-(Shoulder, Elbow, Wrist) IK

We also built a clean-room MIT-licensed closed-form 8-branch UR3e analytic solver ([`ur3e_analytic_ik.py`](ur3e_analytic_ik.py), `9.99e-16` FK match to `ur3e.urdf`, `500/500` exact recovery) and tested locking discrete `(shoulder, elbow, wrist)` flags (`UR3eAnalyticBranchLockedIK`). While fast (`0.068 ms` p50, `0.000 mm` tip error, `0` silent jumps), fixing discrete SEW flags forbids smoothly passing through wrist (`q5 = 0`) or elbow (`q3 = 0`) zero-crossings — causing `REPLAN` on `34.58%` of 10,000 random paths (and `5/5` of the wide-swing 2A/2C paths, completing `37.4%` of steps before a `q3=0`/`q5=0` crossing). In practice, the closed-form 8-branch solver is far more valuable as the **lookahead branch enumerator** inside `BranchLockedIK` (giving all 8 starting branches in ~0.1 ms) while Mink's damped differential QP smoothly traverses `q5 = 0`/`q3 = 0`.

---

## Caveats & Fairness Notes

1. **PR #8 scope:** PR #8 was designed for OMPL `ProjectedStateSpace` (angle-only, tip free) and succeeds completely on that contract (`0` jumps, `0.002 ms` p95). Tip-pinned metrics (Tests 2A/2C and 10k tracking) apply only if the same step must also keep the tip pinned.
2. **Cold-start multi-restart vs single-seed:** Optik runs internal random restarts; Mink and PyRoki were each given one seed in Benchmark 1, explaining Optik's `100%` vs `27–46%` cold-start win.
3. **YAM URDF vs MJCF discrepancy (`~6 cm`):** In `medra-ai/i2rt`, `yam.urdf` and `yam.xml` disagree by **58.9 mm median / 64.4 mm max** in FK (`joint1` z-offset `0.0631` vs `0.067`, `joint3` upper limit `3.13` vs `3.66519`, and a `link_6` offset difference) — possibly different hardware revisions, though worth checking if both files are used together.
4. **Reverse joint ordering in `yam.urdf`:** `yam.urdf` declares joints from tip to base (`joint6..joint1`), requiring `yourdfpy(..., build_scene_graph=True)` and an index permutation for PyRoki.
5. **Licenses:** `mink_cone_limit.py`, `branch_locked_ik.py`, and `ur3e_analytic_ik.py` are self-contained **MIT-licensed** code (zero GPL/LGPL dependencies).

---

## How to Rerun

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install https://github.com/medra-ai/optik/releases/download/v0.5.3%2Bmedra/optik_py-0.5.3%2Bmedra-cp38-abi3-macosx_10_12_universal2.whl
pip install git+https://github.com/chungmin99/pyroki.git@388e43e

python bench_1000_poses.py
python test_branch_locked_property.py
OPTIK_PR8_DIR=/path/to/optik_pr8_ext python bench_pipette_cone.py
OPTIK_PR8_DIR=/path/to/optik_pr8_ext python bench_10k_comparison.py
python bench_realistic_spacing.py
```
