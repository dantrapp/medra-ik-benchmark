#!/usr/bin/env python3
"""
Benchmark 2: 30-degree Pipette Levelness Cone Continuity Test
Models: YAM (yam_kinematics.urdf) and UR3e (ur3e_kinematics.urdf)

Compares four solvers across 5 independent 100-waypoint smooth paths (500 waypoints
per robot; 38-54% of waypoints exceed 30 deg, peaking at 47-54 deg):
  1. optik v0.5.3+medra (released wheel: apply_angle_between_two_vectors_constraint)
  2. optik PR #8 (ed59e50: apply_angle_between_two_vectors_constraint_newton)
  3. mink 1.4.0 + custom ConeLimit (mink_cone_limit.py)
  4. PyRoki (JAX CPU + smooth cone hinge residual)

Three complementary sub-tests isolate each solver's exact contract:
  Test 2A — Constrained Cartesian Path Tracking (tip locked <= 1.5 mm + <= 30 deg cone,
            seeded sequentially from q_{t-1}).
  Test 2B — OMPL ProjectedStateSpace Cone-Only Geodesic Projection (tip position FREE,
            matching medra-ai/optik PR #8's exact contract). Reports cone continuity AND
            resulting tip drift (mm).
  Test 2C — Tip-Pinned Geodesic Cone Projection (tip locked <= 1.5 mm + <= 30 deg cone,
            matching medra-ai/optik PR #10's "tool stays put" contract).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = BENCH_DIR / "models"
DEFAULT_PR8_DIR = ""

MAX_ANGLE_DEG = 30.0
MAX_ANGLE_RAD = math.radians(MAX_ANGLE_DEG)
CONE_TOL_DEG = 30.5
POS_TOL_MM = 1.5
BRANCH_JUMP_INF_RAD = 0.50
N_PATHS = 5
N_STEPS = 100


def mat_to_medra_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def tool_angle_deg(T: np.ndarray, tool_axis_local: np.ndarray, target_vec_world: np.ndarray) -> float:
    a_world = T[:3, :3] @ tool_axis_local
    c = float(np.clip(np.dot(a_world, target_vec_world), -1.0, 1.0))
    return math.degrees(math.acos(c))


def run_pr8_worker(payload_path: str, out_path: str) -> None:
    """Isolated worker that imports ONLY the optik PR #8 extension module."""
    import optik  # Loaded from PYTHONPATH pointing to PR #8 .so

    payload = json.loads(Path(payload_path).read_text())
    urdf_file = payload["urdf_file"]
    base_link = payload["base_link"]
    ee_link = payload["ee_link"]
    tool_axis = payload["tool_axis"]
    target_vec = payload["target_vec"]
    ee_identity = payload["ee_identity"]
    paths_q = [np.array(p, dtype=np.float64) for p in payload["paths_q"]]
    paths_T = [[np.array(m, dtype=np.float64) for m in p] for p in payload["paths_T"]]

    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    op_robot.set_parallelism(1)
    cfg_1t_speed = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)

    # Verify FK parity against payload's v0.5.3 FK
    max_fk_diff = 0.0
    for qp, Tp in zip(paths_q, paths_T):
        for q, T_ref in zip(qp[::20], Tp[::20]):
            T_pr8 = np.array(op_robot.fk(q.tolist()))
            max_fk_diff = max(max_fk_diff, float(np.max(np.abs(T_pr8 - T_ref))))

    # Warmup
    _ = op_robot.apply_angle_between_two_vectors_constraint_newton(
        tool_axis, target_vec, MAX_ANGLE_RAD, ee_identity, paths_q[0][N_STEPS // 2].tolist(), 50, 1e-3
    )

    # Test 2A: 1T seeded ik_medra + PR #8 Newton cone projection
    sols_2a, times_2a = [], []
    for qp, Tp in zip(paths_q, paths_T):
        s_list, t_list = [], []
        q_prev = qp[0].copy()
        for T in Tp:
            t0 = time.perf_counter()
            sol = op_robot.ik_medra(cfg_1t_speed, mat_to_medra_pose(T), q_prev.tolist())
            q_cand = np.array(sol[0]) if sol is not None else q_prev.copy()
            proj = op_robot.apply_angle_between_two_vectors_constraint_newton(
                tool_axis, target_vec, MAX_ANGLE_RAD, ee_identity, q_cand.tolist(), 50, 1e-3
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            s_list.append(list(proj) if proj is not None else None)
            t_list.append(dt_ms)
            if proj is not None:
                q_prev = np.array(proj, dtype=np.float64)
        sols_2a.append(s_list); times_2a.append(t_list)

    # Test 2B / 2C: Direct PR #8 Newton geodesic projection (no IK call)
    sols_2b, times_2b = [], []
    for qp in paths_q:
        s_list, t_list = [], []
        for q_seed in qp:
            t0 = time.perf_counter()
            proj = op_robot.apply_angle_between_two_vectors_constraint_newton(
                tool_axis, target_vec, MAX_ANGLE_RAD, ee_identity, q_seed.tolist(), 50, 1e-3
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            s_list.append(list(proj) if proj is not None else None)
            t_list.append(dt_ms)
        sols_2b.append(s_list); times_2b.append(t_list)

    Path(out_path).write_text(json.dumps({
        "optik_pr8_file": optik.__file__,
        "max_fk_diff_vs_v053": max_fk_diff,
        "2a_sols": sols_2a,
        "2a_times": times_2a,
        "2b_sols": sols_2b,
        "2b_times": times_2b,
    }))


def invoke_pr8_worker(
    pr8_dir: str,
    urdf_file: str,
    base_link: str,
    ee_link: str,
    tool_axis: np.ndarray,
    target_vec: np.ndarray,
    ee_identity: list[float],
    paths_q: list[np.ndarray],
    paths_T: list[list[np.ndarray]],
) -> dict:
    with tempfile.TemporaryDirectory() as td:
        in_p = str(Path(td) / "in.json")
        out_p = str(Path(td) / "out.json")
        Path(in_p).write_text(json.dumps({
            "urdf_file": urdf_file,
            "base_link": base_link,
            "ee_link": ee_link,
            "tool_axis": tool_axis.tolist(),
            "target_vec": target_vec.tolist(),
            "ee_identity": ee_identity,
            "paths_q": [p.tolist() for p in paths_q],
            "paths_T": [[m.tolist() for m in p] for p in paths_T],
        }))
        env = os.environ.copy()
        env["PYTHONPATH"] = pr8_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--pr8-worker", in_p, out_p],
            env=env,
            check=True,
        )
        return json.loads(Path(out_p).read_text())


def find_tilted_seed_path(
    op_robot,
    tool_axis_local: np.ndarray,
    target_vec_world: np.ndarray,
    n_steps: int = N_STEPS,
    seed: int = 2026,
) -> tuple[np.ndarray, list[np.ndarray], int, float]:
    lb, ub = np.array(op_robot.joint_limits()[0]), np.array(op_robot.joint_limits()[1])
    span = ub - lb
    rng = np.random.default_rng(seed)

    best_q0, best_ang = None, 180.0
    for _ in range(8000):
        q = rng.uniform(lb + 0.18 * span, ub - 0.18 * span)
        ang = tool_angle_deg(np.array(op_robot.fk(q.tolist())), tool_axis_local, target_vec_world)
        if ang < best_ang:
            best_ang, best_q0 = ang, q
        if ang < 10.0:
            break

    best_qmid = None
    p0 = np.array(op_robot.fk(best_q0.tolist()))[:3, 3]
    for _ in range(10000):
        dq = rng.uniform(-0.8, 0.8, size=len(lb))
        qm = np.clip(best_q0 + dq, lb + 0.12 * span, ub - 0.12 * span)
        Tm = np.array(op_robot.fk(qm.tolist()))
        ang = tool_angle_deg(Tm, tool_axis_local, target_vec_world)
        if 46.0 <= ang <= 56.0 and 0.10 <= np.linalg.norm(Tm[:3, 3] - p0) <= 0.35:
            best_qmid = qm
            break

    best_qend = None
    pm = np.array(op_robot.fk(best_qmid.tolist()))[:3, 3]
    for _ in range(10000):
        dq = rng.uniform(-0.8, 0.8, size=len(lb))
        qe = np.clip(best_qmid + dq, lb + 0.12 * span, ub - 0.12 * span)
        Te = np.array(op_robot.fk(qe.tolist()))
        ang = tool_angle_deg(Te, tool_axis_local, target_vec_world)
        if 8.0 <= ang <= 20.0 and 0.10 <= np.linalg.norm(Te[:3, 3] - pm) <= 0.35:
            best_qend = qe
            break

    assert best_q0 is not None and best_qmid is not None and best_qend is not None

    q_list = []
    half = n_steps // 2
    for i in range(n_steps):
        if i <= half:
            s = 0.5 * (1.0 - math.cos(math.pi * (i / half)))
            q_list.append((1.0 - s) * best_q0 + s * best_qmid)
        else:
            s = 0.5 * (1.0 - math.cos(math.pi * ((i - half) / (n_steps - 1 - half))))
            q_list.append((1.0 - s) * best_qmid + s * best_qend)

    q_path = np.array(q_list)
    T_path = [np.array(op_robot.fk(q.tolist())) for q in q_path]
    angs = [tool_angle_deg(T, tool_axis_local, target_vec_world) for T in T_path]
    n_outside = sum(a > MAX_ANGLE_DEG for a in angs)
    return q_path, T_path, n_outside, float(max(angs))


def evaluate_paths(
    label: str,
    tier: str,
    op_robot,
    lb: np.ndarray,
    ub: np.ndarray,
    tool_axis_local: np.ndarray,
    target_vec_world: np.ndarray,
    all_target_positions: list[list[np.ndarray]],
    all_q_solutions: list[list[np.ndarray | None]],
    all_times_ms: list[list[float]],
    require_pos_lock: bool = True,
):
    pos_errs_mm: list[float] = []
    outside_pos_errs_mm: list[float] = []
    angles_deg: list[float] = []
    step_jumps_inf: list[float] = []
    times_flat: list[float] = []
    solved_full = 0
    solved_cone_only = 0
    total = 0
    cone_violations = 0
    per_path_jumps: list[int] = []

    for target_positions, q_solutions, times_ms in zip(all_target_positions, all_q_solutions, all_times_ms):
        prev_q = None
        path_jumps = 0
        times_flat.extend(times_ms)
        for i, q in enumerate(q_solutions):
            total += 1
            if q is None or not np.all(np.isfinite(q)):
                continue
            T = np.array(op_robot.fk(q.tolist()))
            pe_mm = float(np.linalg.norm(T[:3, 3] - target_positions[i])) * 1000.0
            ang = tool_angle_deg(T, tool_axis_local, target_vec_world)
            in_lim = bool(np.all(q >= lb - 1e-3) and np.all(q <= ub + 1e-3))
            pos_errs_mm.append(pe_mm)
            if pe_mm > 1e-3:
                outside_pos_errs_mm.append(pe_mm)
            angles_deg.append(ang)
            if ang > CONE_TOL_DEG:
                cone_violations += 1
            if in_lim and ang <= CONE_TOL_DEG:
                solved_cone_only += 1
                if pe_mm <= POS_TOL_MM:
                    solved_full += 1
            if prev_q is not None:
                j_inf = float(np.max(np.abs(q - prev_q)))
                step_jumps_inf.append(j_inf)
                if j_inf > BRANCH_JUMP_INF_RAD:
                    path_jumps += 1
            prev_q = q
        per_path_jumps.append(path_jumps)

    jumps_arr = np.array(step_jumps_inf) if step_jumps_inf else np.array([0.0])
    t_arr = np.array(times_flat)
    solved = solved_full if require_pos_lock else solved_cone_only
    res = {
        "solver": label,
        "tier": tier,
        "paths": len(all_target_positions),
        "total_steps": total,
        "solved_steps": solved,
        "success_rate_pct": round(100.0 * solved / total, 1),
        "cone_only_success_pct": round(100.0 * solved_cone_only / total, 1),
        "branch_jumps_gt_0.5rad": int(sum(per_path_jumps)),
        "per_path_jumps": per_path_jumps,
        "max_step_jump_rad": round(float(np.max(jumps_arr)), 4),
        "median_step_jump_rad": round(float(np.median(jumps_arr)), 4),
        "cone_violations": cone_violations,
        "max_cone_angle_deg": round(float(np.max(angles_deg)) if angles_deg else 180.0, 2),
        "median_pos_err_mm": round(float(np.median(pos_errs_mm)) if pos_errs_mm else 999.0, 4),
        "max_pos_err_mm": round(float(np.max(pos_errs_mm)) if pos_errs_mm else 999.0, 4),
        "median_active_drift_mm": round(float(np.median(outside_pos_errs_mm)) if outside_pos_errs_mm else 0.0, 2),
        "median_ms": round(float(np.median(t_arr)), 4),
        "p95_ms": round(float(np.percentile(t_arr, 95)), 4),
    }
    tag = "[HEADLINE] " if tier == "headline" else "[secondary]"
    print(
        f"  {tag} {label:40s} | succ={res['success_rate_pct']:5.1f}% | jumps={res['branch_jumps_gt_0.5rad']:3d} "
        f"(max={res['max_step_jump_rad']:5.3f} rad) | viol={res['cone_violations']:2d} | "
        f"pos={res['median_pos_err_mm']:6.2f}mm (max={res['max_pos_err_mm']:6.1f}mm) | "
        f"p50={res['median_ms']:6.3f}ms p95={res['p95_ms']:6.3f}ms"
    )
    return res


def run_cone_benchmarks_for_robot(name: str, urdf_file: str, base_link: str, ee_link: str, pr8_dir: str):
    import jax
    import jax.numpy as jnp
    import jaxlie
    import jaxls
    import mink
    import mujoco
    import optik
    import pyroki
    import yourdfpy
    from mink_cone_limit import ConeLimit
    from branch_locked_ik import BranchLockedIK, Replan, UR3eAnalyticBranchLockedIK

    print(f"\n==================== Pipette 30° Cone Tests: {name} ({N_PATHS} paths x {N_STEPS} steps) ====================")
    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    n_cpu = os.cpu_count() or 8
    mj_model = mujoco.MjModel.from_xml_path(urdf_file)
    mj_joint_names = [mj_model.joint(i).name for i in range(mj_model.njnt)]
    lb, ub = np.array(op_robot.joint_limits()[0]), np.array(op_robot.joint_limits()[1])

    tool_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    target_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    ee_identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    paths_q, paths_T, paths_pos = [], [], []
    outside_counts, max_angles = [], []
    for p_idx in range(N_PATHS):
        qp, Tp, n_out, max_a = find_tilted_seed_path(op_robot, tool_axis, target_vec, n_steps=N_STEPS, seed=2026 + p_idx * 17)
        paths_q.append(qp); paths_T.append(Tp)
        paths_pos.append([T[:3, 3].copy() for T in Tp])
        outside_counts.append(n_out); max_angles.append(round(max_a, 1))
    print(f"  Generated {N_PATHS} paths: outside-cone steps = {outside_counts} / {N_STEPS}, peak angles = {max_angles} deg")

    # Run Optik PR #8 in isolated subprocess so its C extension never collides with v0.5.3
    pr8_data = invoke_pr8_worker(pr8_dir, urdf_file, base_link, ee_link, tool_axis, target_vec, ee_identity, paths_q, paths_T)
    print(f"  Optik PR #8 FK max diff vs v0.5.3: {pr8_data['max_fk_diff_vs_v053']:.2e}")
    pr8_2a_sols = [[np.array(q, dtype=np.float64) if q is not None else None for q in p] for p in pr8_data["2a_sols"]]
    pr8_2b_sols = [[np.array(q, dtype=np.float64) if q is not None else None for q in p] for p in pr8_data["2b_sols"]]

    # Build PyRoki JIT solvers (2A tracking, 2B cone-only free pos, 2C tip-pinned)
    urdf = yourdfpy.URDF.load(urdf_file, load_meshes=False, build_scene_graph=True)
    pk_robot = pyroki.Robot.from_urdf(urdf)
    pk_names = list(pk_robot.joints.actuated_names)
    mj_to_pk = np.array([mj_joint_names.index(n) for n in pk_names], dtype=int)
    pk_to_mj = np.array([pk_names.index(n) for n in mj_joint_names], dtype=int)
    ee_idx = jnp.array(pk_robot.links.names.index(ee_link), dtype=jnp.int32)
    tool_axis_j = jnp.array(tool_axis, dtype=jnp.float32)
    target_vec_j = jnp.array(target_vec, dtype=jnp.float32)
    cos_thresh_j = jnp.array(math.cos(MAX_ANGLE_RAD - 0.005), dtype=jnp.float32)

    @jaxls.Cost.factory
    def pos_cost(vals: jaxls.VarValues, joint_var: jaxls.Var[jax.Array], target_pos: jax.Array, weight: float) -> jax.Array:
        fk = pk_robot.forward_kinematics(vals[joint_var])[ee_idx]
        return weight * (fk[4:7] - target_pos)

    @jaxls.Cost.factory
    def cone_hinge_cost(vals: jaxls.VarValues, joint_var: jaxls.Var[jax.Array], weight: float) -> jax.Array:
        fk = pk_robot.forward_kinematics(vals[joint_var])[ee_idx]
        a_world = jaxlie.SO3(fk[0:4]).as_matrix() @ tool_axis_j
        return jnp.array([weight * jax.nn.relu(cos_thresh_j - jnp.dot(a_world, target_vec_j))])

    @jaxls.Cost.factory
    def seed_reg_cost(vals: jaxls.VarValues, joint_var: jaxls.Var[jax.Array], q_ref: jax.Array, weight: float) -> jax.Array:
        return weight * (vals[joint_var] - q_ref)

    term_cfg = jaxls.TerminationConfig(max_iterations=50, cost_tolerance=1e-7, gradient_tolerance=1e-5, parameter_tolerance=1e-6)

    @jax.jit
    def solve_pyroki_track(target_wxyz_j: jax.Array, target_pos_j: jax.Array, q_prev_pk: jax.Array) -> jax.Array:
        jv = pk_robot.joint_var_cls(0)
        target_se3 = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(target_wxyz_j), target_pos_j)
        costs = [
            pyroki.costs.pose_cost_analytic_jac(pk_robot, jv, target_se3, ee_idx, pos_weight=50.0, ori_weight=1.0),
            cone_hinge_cost(jv, 150.0),
            pyroki.costs.limit_cost(pk_robot, jv, weight=100.0),
            seed_reg_cost(jv, q_prev_pk, 0.3),
        ]
        return jaxls.LeastSquaresProblem(costs, [jv]).analyze().solve(
            initial_vals=jaxls.VarValues.make([jv.with_value(q_prev_pk)]),
            linear_solver="dense_cholesky", trust_region=jaxls.TrustRegionConfig(), termination=term_cfg, verbose=False,
        )[jv]

    @jax.jit
    def solve_pyroki_cone_free(q_seed_pk: jax.Array) -> jax.Array:
        jv = pk_robot.joint_var_cls(0)
        costs = [
            cone_hinge_cost(jv, 120.0),
            pyroki.costs.limit_cost(pk_robot, jv, weight=100.0),
            seed_reg_cost(jv, q_seed_pk, 1.0),
        ]
        return jaxls.LeastSquaresProblem(costs, [jv]).analyze().solve(
            initial_vals=jaxls.VarValues.make([jv.with_value(q_seed_pk)]),
            linear_solver="dense_cholesky", trust_region=jaxls.TrustRegionConfig(), termination=term_cfg, verbose=False,
        )[jv]

    @jax.jit
    def solve_pyroki_cone_pinned(target_pos_j: jax.Array, q_seed_pk: jax.Array) -> jax.Array:
        jv = pk_robot.joint_var_cls(0)
        costs = [
            pos_cost(jv, target_pos_j, 50.0),
            cone_hinge_cost(jv, 120.0),
            pyroki.costs.limit_cost(pk_robot, jv, weight=100.0),
            seed_reg_cost(jv, q_seed_pk, 0.2),
        ]
        return jaxls.LeastSquaresProblem(costs, [jv]).analyze().solve(
            initial_vals=jaxls.VarValues.make([jv.with_value(q_seed_pk)]),
            linear_solver="dense_cholesky", trust_region=jaxls.TrustRegionConfig(), termination=term_cfg, verbose=False,
        )[jv]

    # Warmup PyRoki JITs
    t_jit0 = time.perf_counter()
    q0_pk = jnp.array(paths_q[0][0][mj_to_pk], dtype=jnp.float32)
    q0_xyzw = Rotation.from_matrix(paths_T[0][0][:3, :3]).as_quat()
    _ = solve_pyroki_track(
        jnp.array([q0_xyzw[3], q0_xyzw[0], q0_xyzw[1], q0_xyzw[2]], dtype=jnp.float32),
        jnp.array(paths_T[0][0][:3, 3], dtype=jnp.float32), q0_pk,
    ).block_until_ready()
    _ = solve_pyroki_cone_free(q0_pk).block_until_ready()
    _ = solve_pyroki_cone_pinned(jnp.array(paths_pos[0][0], dtype=jnp.float32), q0_pk).block_until_ready()
    pyroki_jit_s = time.perf_counter() - t_jit0

    # Mink helpers
    mj_cfg = mink.Configuration(mj_model)
    pos_task = mink.FrameTask(frame_name=ee_link, frame_type="body", position_cost=10.0, orientation_cost=0.0, lm_damping=1e-2)
    pos_ori_task = mink.FrameTask(frame_name=ee_link, frame_type="body", position_cost=10.0, orientation_cost=0.5, lm_damping=1e-2)
    posture_task = mink.PostureTask(mj_model, cost=0.05)
    posture_only_task = mink.PostureTask(mj_model, cost=1.0)
    cone_limit = ConeLimit(mj_model, ee_link, tool_axis, target_vec, MAX_ANGLE_RAD, gain=0.85, margin_rad=0.005, max_step_pull=0.15)
    mj_limits = [mink.ConfigurationLimit(mj_model), cone_limit]

    def solve_mink_step(task_list, target_pos: np.ndarray | None, q_seed: np.ndarray, max_iters: int = 60, dt: float = 0.2):
        mj_cfg.update(q_seed)
        posture_task.set_target(q_seed)
        posture_only_task.set_target(q_seed)
        for _ in range(max_iters):
            T_cur = mj_cfg.get_transform_frame_to_world(ee_link, "body").as_matrix()
            ang = tool_angle_deg(T_cur, tool_axis, target_vec)
            pos_ok = True if target_pos is None else (float(np.linalg.norm(T_cur[:3, 3] - target_pos)) <= 5e-4)
            if pos_ok and ang <= MAX_ANGLE_DEG:
                return mj_cfg.q.copy()
            try:
                vel = mink.solve_ik(mj_cfg, task_list, dt, "daqp", damping=1e-3, limits=mj_limits)
            except mink.NoSolutionFound:
                cone_limit.max_step_pull = 0.05
                try:
                    vel = mink.solve_ik(mj_cfg, task_list, dt, "daqp", damping=1e-2, limits=mj_limits)
                except mink.NoSolutionFound:
                    cone_limit.max_step_pull = 0.15
                    return None
                cone_limit.max_step_pull = 0.15
            mj_cfg.integrate_inplace(vel, dt)
        return mj_cfg.q.copy()

    pos_ori_task.set_target(mink.SE3.from_matrix(paths_T[0][0]))
    solve_mink_step([pos_ori_task, posture_task], paths_pos[0][0], paths_q[0][0])

    cfg_cone_speed = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)
    cfg_cone_qual = optik.SolverConfig(solution_mode="quality", max_time=0.02, tol_f=1e-8)

    out = {
        "robot": name,
        "n_paths": N_PATHS,
        "n_steps_per_path": N_STEPS,
        "outside_cone_steps_per_path": outside_counts,
        "peak_tilt_deg_per_path": max_angles,
        "optik_pr8_fk_max_diff": pr8_data["max_fk_diff_vs_v053"],
        "pyroki_jit_s": round(pyroki_jit_s, 2),
        "tests": {},
    }

    # =========================================================================
    # TEST 2A: Constrained Cartesian Path Tracking (tip locked + 30° cone)
    # =========================================================================
    print(f"\n--- Test 2A: {name} | 5x100 Cartesian path tracking (tip locked <= 1.5 mm + 30° cone) ---")
    res_2a = []

    for mode_label, tier, par, c_cone in [
        ("optik v0.5.3 (1T, speed + cone)", "headline", 1, cfg_cone_speed),
        (f"optik v0.5.3 ({n_cpu}T, speed + cone)", "secondary", n_cpu, cfg_cone_speed),
        (f"optik v0.5.3 ({n_cpu}T, quality + cone)", "secondary", n_cpu, cfg_cone_qual),
    ]:
        op_robot.set_parallelism(par)
        all_sols, all_times = [], []
        for qp, Tp in zip(paths_q, paths_T):
            sols, times = [], []
            q_prev = qp[0].copy()
            for T in Tp:
                t0 = time.perf_counter()
                sol = op_robot.ik_medra(cfg_cone_speed, mat_to_medra_pose(T), q_prev.tolist())
                q_cand = np.array(sol[0]) if sol is not None else q_prev.copy()
                proj = op_robot.apply_angle_between_two_vectors_constraint(
                    tool_axis.tolist(), target_vec.tolist(), MAX_ANGLE_RAD, ee_identity, q_cand.tolist(), c_cone
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                q_sol = np.array(proj) if proj is not None else None
                sols.append(q_sol); times.append(dt_ms)
                if q_sol is not None:
                    q_prev = q_sol
            all_sols.append(sols); all_times.append(times)
        res_2a.append(evaluate_paths(mode_label, tier, op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    # Insert Optik PR #8 right after headline Optik v0.5.3
    res_2a.insert(1, evaluate_paths(
        "optik PR #8 (1T, speed + Newton cone)", "headline", op_robot, lb, ub,
        tool_axis, target_vec, paths_pos, pr8_2a_sols, pr8_data["2a_times"], require_pos_lock=True,
    ))

    # Mink 2A
    all_sols, all_times = [], []
    for qp, Tp in zip(paths_q, paths_T):
        sols, times = [], []
        q_prev = qp[0].copy()
        for T in Tp:
            t0 = time.perf_counter()
            pos_ori_task.set_target(mink.SE3.from_matrix(T))
            q_sol = solve_mink_step([pos_ori_task, posture_task], T[:3, 3], q_prev, max_iters=50, dt=0.2)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sols.append(q_sol); times.append(dt_ms)
            if q_sol is not None:
                q_prev = q_sol
        all_sols.append(sols); all_times.append(times)
    res_2a.append(evaluate_paths("mink 1.4.0 (FrameTask + ConeLimit)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    # PyRoki 2A
    all_sols, all_times = [], []
    for qp, Tp in zip(paths_q, paths_T):
        sols, times = [], []
        q_prev = qp[0].copy()
        for T in Tp:
            q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
            tw = jnp.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=jnp.float32)
            tp = jnp.array(T[:3, 3], dtype=jnp.float32)
            qprev_j = jnp.array(q_prev[mj_to_pk], dtype=jnp.float32)
            t0 = time.perf_counter()
            q_pk = solve_pyroki_track(tw, tp, qprev_j).block_until_ready()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            q_sol = np.asarray(q_pk, dtype=np.float64)[pk_to_mj]
            sols.append(q_sol); times.append(dt_ms)
            q_prev = q_sol
        all_sols.append(sols); all_times.append(times)
    res_2a.append(evaluate_paths("PyRoki (JAX CPU + cone hinge)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    # BranchLockedIK (Optik quality init + Mink differential + ConeLimit + step cap)
    bl_mink = BranchLockedIK(
        urdf_file, base_link, ee_link,
        tool_axis_local=tool_axis, target_vec_world=target_vec,
        max_cone_angle_rad=MAX_ANGLE_RAD, max_step_rad=BRANCH_JUMP_INF_RAD,
        pos_tol_m=POS_TOL_MM / 1000.0, init_quality_time_s=0.005, init_parallelism=1,
    )
    bl_mink.ik_medra(None, mat_to_medra_pose(paths_T[0][0]), paths_q[0][0].tolist())  # warmup
    all_sols, all_times, replans = [], [], 0
    for qp, Tp in zip(paths_q, paths_T):
        bl_mink.reset_branch()
        sols, times = [], []
        for idx, T in enumerate(Tp):
            seed_q = qp[0].tolist() if idx == 0 else (sols[-1].tolist() if sols[-1] is not None else qp[0].tolist())
            t0 = time.perf_counter()
            r = bl_mink.ik_medra(None, mat_to_medra_pose(T), seed_q)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(r, Replan):
                replans += 1
                sols.append(None)
            else:
                sols.append(np.array(r[0], dtype=np.float64))
            times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    row_bl = evaluate_paths("branch_locked_ik (Optik qual + Mink)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True)
    row_bl["replans"] = replans
    res_2a.append(row_bl)

    if name == "UR3e":
        bl_ana = UR3eAnalyticBranchLockedIK(
            urdf_file, base_link, ee_link,
            tool_axis_local=tool_axis, target_vec_world=target_vec,
            max_cone_angle_rad=MAX_ANGLE_RAD, max_step_rad=BRANCH_JUMP_INF_RAD,
            pos_tol_m=POS_TOL_MM / 1000.0, init_quality_time_s=0.005, init_parallelism=1,
        )
        bl_ana.ik_medra(None, mat_to_medra_pose(paths_T[0][0]), paths_q[0][0].tolist())  # warmup
        all_sols, all_times, replans = [], [], 0
        for qp, Tp in zip(paths_q, paths_T):
            bl_ana.reset_branch()
            sols, times = [], []
            for idx, T in enumerate(Tp):
                seed_q = qp[0].tolist() if idx == 0 else (sols[-1].tolist() if sols[-1] is not None else qp[0].tolist())
                t0 = time.perf_counter()
                r = bl_ana.ik_medra(None, mat_to_medra_pose(T), seed_q)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if isinstance(r, Replan):
                    replans += 1
                    sols.append(None)
                else:
                    sols.append(np.array(r[0], dtype=np.float64))
                times.append(dt_ms)
            all_sols.append(sols); all_times.append(times)
        row_ana = evaluate_paths("branch_locked_ik (UR3e analytic SEW)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True)
        row_ana["replans"] = replans
        res_2a.append(row_ana)

    out["tests"]["2A_constrained_path_tracking"] = res_2a

    # =========================================================================
    # TEST 2B: OMPL ProjectedStateSpace Cone-Only Geodesic Projection (tip FREE)
    # =========================================================================
    print(f"\n--- Test 2B: {name} | OMPL cone-only geodesic projection (tip FREE — PR #8 contract) ---")
    res_2b = []
    res_2b.append(evaluate_paths(
        "optik PR #8 (Newton cone proj)", "headline", op_robot, lb, ub,
        tool_axis, target_vec, paths_pos, pr8_2b_sols, pr8_data["2b_times"], require_pos_lock=False,
    ))

    # Mink 2B (free pos)
    all_sols, all_times = [], []
    for qp in paths_q:
        sols, times = [], []
        for q_seed in qp:
            t0 = time.perf_counter()
            q_sol = solve_mink_step([posture_only_task], None, q_seed, max_iters=60, dt=0.2)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sols.append(q_sol); times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    res_2b.append(evaluate_paths("mink 1.4.0 (Posture + ConeLimit, free)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=False))

    # PyRoki 2B (free pos)
    all_sols, all_times = [], []
    for qp in paths_q:
        sols, times = [], []
        for q_seed in qp:
            qs = jnp.array(q_seed[mj_to_pk], dtype=jnp.float32)
            t0 = time.perf_counter()
            q_pk = solve_pyroki_cone_free(qs).block_until_ready()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sols.append(np.asarray(q_pk, dtype=np.float64)[pk_to_mj]); times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    res_2b.append(evaluate_paths("PyRoki (JAX CPU, cone only, free)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=False))
    out["tests"]["2B_ompl_cone_only_projection"] = res_2b

    # =========================================================================
    # TEST 2C: Tip-Pinned Geodesic Cone Projection (tip locked <= 1.5 mm)
    # =========================================================================
    print(f"\n--- Test 2C: {name} | Tip-pinned geodesic projection (tip locked <= 1.5 mm — PR #10 contract) ---")
    res_2c = []

    for mode_label, tier, par, c_cone in [
        ("optik v0.5.3 (1T, speed, tip-pinned)", "headline", 1, cfg_cone_speed),
        (f"optik v0.5.3 ({n_cpu}T, speed, tip-pinned)", "secondary", n_cpu, cfg_cone_speed),
        (f"optik v0.5.3 ({n_cpu}T, quality, tip-pinned)", "secondary", n_cpu, cfg_cone_qual),
    ]:
        op_robot.set_parallelism(par)
        all_sols, all_times = [], []
        for qp in paths_q:
            sols, times = [], []
            for q_seed in qp:
                t0 = time.perf_counter()
                proj = op_robot.apply_angle_between_two_vectors_constraint(
                    tool_axis.tolist(), target_vec.tolist(), MAX_ANGLE_RAD, ee_identity, q_seed.tolist(), c_cone
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                sols.append(np.array(proj) if proj is not None else None); times.append(dt_ms)
            all_sols.append(sols); all_times.append(times)
        res_2c.append(evaluate_paths(mode_label, tier, op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    res_2c.insert(1, evaluate_paths(
        "optik PR #8 (Newton — no tip lock)", "headline", op_robot, lb, ub,
        tool_axis, target_vec, paths_pos, pr8_2b_sols, pr8_data["2b_times"], require_pos_lock=True,
    ))

    # Mink 2C (tip-pinned)
    all_sols, all_times = [], []
    for qp, ppos in zip(paths_q, paths_pos):
        sols, times = [], []
        for q_seed, tpos in zip(qp, ppos):
            T_tgt = np.eye(4); T_tgt[:3, 3] = tpos
            pos_task.set_target(mink.SE3.from_matrix(T_tgt))
            t0 = time.perf_counter()
            q_sol = solve_mink_step([pos_task, posture_task], tpos, q_seed, max_iters=60, dt=0.2)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sols.append(q_sol); times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    res_2c.append(evaluate_paths("mink 1.4.0 (pos lock + ConeLimit)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    # PyRoki 2C (tip-pinned)
    all_sols, all_times = [], []
    for qp, ppos in zip(paths_q, paths_pos):
        sols, times = [], []
        for q_seed, tpos in zip(qp, ppos):
            tp = jnp.array(tpos, dtype=jnp.float32)
            qs = jnp.array(q_seed[mj_to_pk], dtype=jnp.float32)
            t0 = time.perf_counter()
            q_pk = solve_pyroki_cone_pinned(tp, qs).block_until_ready()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sols.append(np.asarray(q_pk, dtype=np.float64)[pk_to_mj]); times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    res_2c.append(evaluate_paths("PyRoki (JAX CPU, pos lock + cone)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True))

    # BranchLockedIK 2C (tip-pinned geodesic projection)
    all_sols, all_times, replans = [], [], 0
    for qp, ppos in zip(paths_q, paths_pos):
        bl_mink.reset_branch()
        sols, times = [], []
        for q_seed, tpos in zip(qp, ppos):
            t0 = time.perf_counter()
            r = bl_mink.project_tip_pinned(q_seed, tpos)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(r, Replan):
                replans += 1
                sols.append(None)
            else:
                sols.append(np.array(r[0], dtype=np.float64))
            times.append(dt_ms)
        all_sols.append(sols); all_times.append(times)
    row_bl_c = evaluate_paths("branch_locked_ik (Optik qual + Mink)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True)
    row_bl_c["replans"] = replans
    res_2c.append(row_bl_c)

    if name == "UR3e":
        all_sols, all_times, replans = [], [], 0
        for qp, ppos in zip(paths_q, paths_pos):
            bl_ana.reset_branch()
            sols, times = [], []
            for q_seed, tpos in zip(qp, ppos):
                t0 = time.perf_counter()
                r = bl_ana.project_tip_pinned(q_seed, tpos)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if isinstance(r, Replan):
                    replans += 1
                    sols.append(None)
                else:
                    sols.append(np.array(r[0], dtype=np.float64))
                times.append(dt_ms)
            all_sols.append(sols); all_times.append(times)
        row_ana_c = evaluate_paths("branch_locked_ik (UR3e analytic SEW)", "headline", op_robot, lb, ub, tool_axis, target_vec, paths_pos, all_sols, all_times, require_pos_lock=True)
        row_ana_c["replans"] = replans
        res_2c.append(row_ana_c)

    out["tests"]["2C_tip_pinned_geodesic_projection"] = res_2c

    return out


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--pr8-worker":
        run_pr8_worker(sys.argv[2], sys.argv[3])
        return

    pr8_dir = os.environ.get("OPTIK_PR8_DIR", DEFAULT_PR8_DIR)
    results = {
        "max_angle_deg": MAX_ANGLE_DEG,
        "branch_jump_threshold_rad": BRANCH_JUMP_INF_RAD,
        "n_paths": N_PATHS,
        "n_steps_per_path": N_STEPS,
        "robots": [
            run_cone_benchmarks_for_robot("YAM", str(MODELS_DIR / "yam_kinematics.urdf"), "base_link", "link_6", pr8_dir),
            run_cone_benchmarks_for_robot("UR3e", str(MODELS_DIR / "ur3e_kinematics.urdf"), "ur_base_link", "ur_ee_link", pr8_dir),
        ],
    }
    out_path = BENCH_DIR / "results_pipette_cone.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
