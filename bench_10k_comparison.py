#!/usr/bin/env python3
"""10,000-path head-to-head comparison on the exact property-test paths.

Runs the exact same 10,000 random 20-waypoint 30-deg cone paths per robot
(seeds 100_000..109_999 from test_branch_locked_property.py) through:
  1. branch_locked_ik (Optik qual + Mink + ConeLimit + 0.5 rad step cap)
  2. optik v0.5.3 (1T, speed + cone)
  3. optik PR #8 (1T, speed + Newton cone)
  4. plain mink 1.4.0 + ConeLimit (no step cap / no REPLAN)
  5. PyRoki (JAX CPU + cone hinge, vmapped over path batches)

For every solver, reports overall path-level and step-level defects:
  - silent jumps (> 0.5 rad)
  - tip position errors (> 1.5 mm)
  - cone violations (> 30.5 deg)
  - failures (None / non-finite / joint limits)
And specifically on the exact subset of paths where branch_locked_ik returned
REPLAN, breaks down what each other solver did:
  succeeded_cleanly, jumped, drifted (>1.5mm or >30.5deg), or failed.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = BENCH_DIR / "models"
DEFAULT_PR8_DIR = ""

N_PATHS = 10_000
N_WAYPOINTS = 20
MAX_CONE_RAD = math.radians(30.0)
CONE_TOL_DEG = 30.5
POS_TOL_MM = 1.5
STEP_CAP_RAD = 0.50
TOOL_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)
TARGET_VEC = np.array([0.0, 0.0, -1.0], dtype=np.float64)
EE_IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def mat_to_medra_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def tool_angle_deg(T: np.ndarray) -> float:
    a_world = T[:3, :3] @ TOOL_AXIS
    return math.degrees(math.acos(float(np.clip(np.dot(a_world, TARGET_VEC), -1.0, 1.0))))


def sample_random_cone_path(op_robot, lb: np.ndarray, ub: np.ndarray, idx: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Exact same generator & seeds as test_branch_locked_property.py."""
    rng = np.random.default_rng(100_000 + idx)
    span = ub - lb
    q0 = None
    for _ in range(500):
        cand = rng.uniform(lb + 0.05 * span, ub - 0.05 * span)
        if tool_angle_deg(np.array(op_robot.fk(cand.tolist()))) <= 26.0:
            q0 = cand
            break
    if q0 is None:
        q0 = 0.5 * (lb + ub)

    mag = 1.4 if rng.random() < 0.15 else 0.75
    q_end = None
    for _ in range(200):
        cand = np.clip(q0 + rng.uniform(-mag, mag, size=len(lb)), lb + 0.02 * span, ub - 0.02 * span)
        ang = tool_angle_deg(np.array(op_robot.fk(cand.tolist())))
        if 32.0 <= ang <= 60.0:
            q_end = cand
            break
    if q_end is None:
        q_end = np.clip(q0 + rng.uniform(-0.6, 0.6, size=len(lb)), lb + 0.02 * span, ub - 0.02 * span)

    qs = np.linspace(q0, q_end, N_WAYPOINTS)
    Ts = [np.array(op_robot.fk(q.tolist()), dtype=np.float64) for q in qs]
    return qs, Ts


def eval_path_flags(op_robot, lb: np.ndarray, ub: np.ndarray, Ts: list[np.ndarray], q_sols: list[np.ndarray | None]) -> tuple[int, int, int, int]:
    """Return (jump_steps, drift_steps, cone_steps, fail_steps) for one 20-step path."""
    jumps = drifts = cones = fails = 0
    prev_q = None
    for T, q in zip(Ts, q_sols):
        if q is None or not np.all(np.isfinite(q)):
            fails += 1
            continue
        if not (np.all(q >= lb - 1e-3) and np.all(q <= ub + 1e-3)):
            fails += 1
        T_sol = np.array(op_robot.fk(q.tolist()), dtype=np.float64)
        if float(np.linalg.norm(T_sol[:3, 3] - T[:3, 3])) * 1000.0 > POS_TOL_MM + 1e-6:
            drifts += 1
        if tool_angle_deg(T_sol) > CONE_TOL_DEG + 1e-6:
            cones += 1
        if prev_q is not None and float(np.max(np.abs(q - prev_q))) > STEP_CAP_RAD + 1e-6:
            jumps += 1
        prev_q = q
    return jumps, drifts, cones, fails


def _worker_cpu_solver(args: tuple[str, str, str, str, int, int]) -> list[tuple[int, int, int, int, int]]:
    """Run one solver on indices [start, start+count). Returns per-path (idx, j, d, c, f)."""
    solver_name, urdf_file, base_link, ee_link, start, count = args
    import optik

    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    op_robot.set_parallelism(1)
    lb = np.array(op_robot.joint_limits()[0], dtype=np.float64)
    ub = np.array(op_robot.joint_limits()[1], dtype=np.float64)

    if solver_name == "branch_locked":
        from branch_locked_ik import BranchLockedIK, Replan

        bl = BranchLockedIK(
            urdf_file, base_link, ee_link,
            tool_axis_local=TOOL_AXIS, target_vec_world=TARGET_VEC,
            max_cone_angle_rad=MAX_CONE_RAD, max_step_rad=STEP_CAP_RAD,
            pos_tol_m=POS_TOL_MM / 1000.0, init_quality_time_s=0.004, init_parallelism=1,
        )
        out = []
        for idx in range(start, start + count):
            qs, Ts = sample_random_cone_path(op_robot, lb, ub, idx)
            bl.reset_branch()
            replanned = 0
            q_sols = []
            prev_q = qs[0]
            for w_idx, T in enumerate(Ts):
                res = bl.ik_medra(None, mat_to_medra_pose(T), (qs[0] if w_idx == 0 else prev_q).tolist())
                if isinstance(res, Replan):
                    replanned = 1
                    break
                q = np.array(res[0], dtype=np.float64)
                q_sols.append(q)
                prev_q = q
            j, d, c, _ = eval_path_flags(op_robot, lb, ub, Ts[: len(q_sols)], q_sols)
            out.append((idx, j, d, c, replanned))
        return out

    if solver_name == "optik_v053":
        cfg = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)
        out = []
        for idx in range(start, start + count):
            qs, Ts = sample_random_cone_path(op_robot, lb, ub, idx)
            q_prev = qs[0].copy()
            q_sols = []
            for T in Ts:
                sol = op_robot.ik_medra(cfg, mat_to_medra_pose(T), q_prev.tolist())
                q_cand = np.array(sol[0]) if sol is not None else q_prev.copy()
                proj = op_robot.apply_angle_between_two_vectors_constraint(
                    TOOL_AXIS.tolist(), TARGET_VEC.tolist(), MAX_CONE_RAD, EE_IDENTITY, q_cand.tolist(), cfg
                )
                q_sol = np.array(proj, dtype=np.float64) if proj is not None else None
                q_sols.append(q_sol)
                if q_sol is not None:
                    q_prev = q_sol
            j, d, c, f = eval_path_flags(op_robot, lb, ub, Ts, q_sols)
            out.append((idx, j, d, c, f))
        return out

    if solver_name == "optik_pr8":
        cfg = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)
        out = []
        for idx in range(start, start + count):
            qs, Ts = sample_random_cone_path(op_robot, lb, ub, idx)
            q_prev = qs[0].copy()
            q_sols = []
            for T in Ts:
                sol = op_robot.ik_medra(cfg, mat_to_medra_pose(T), q_prev.tolist())
                q_cand = np.array(sol[0]) if sol is not None else q_prev.copy()
                proj = op_robot.apply_angle_between_two_vectors_constraint_newton(
                    TOOL_AXIS.tolist(), TARGET_VEC.tolist(), MAX_CONE_RAD, EE_IDENTITY, q_cand.tolist(), 50, 1e-3
                )
                q_sol = np.array(proj, dtype=np.float64) if proj is not None else None
                q_sols.append(q_sol)
                if q_sol is not None:
                    q_prev = q_sol
            j, d, c, f = eval_path_flags(op_robot, lb, ub, Ts, q_sols)
            out.append((idx, j, d, c, f))
        return out

    if solver_name == "mink_plain":
        import mink
        import mujoco
        from mink_cone_limit import ConeLimit

        mj_model = mujoco.MjModel.from_xml_path(urdf_file)
        mj_cfg = mink.Configuration(mj_model)
        pos_ori_task = mink.FrameTask(frame_name=ee_link, frame_type="body", position_cost=10.0, orientation_cost=0.5, lm_damping=1e-2)
        posture_task = mink.PostureTask(mj_model, cost=0.05)
        cone_limit = ConeLimit(mj_model, ee_link, TOOL_AXIS, TARGET_VEC, MAX_CONE_RAD, gain=0.85, margin_rad=0.005, max_step_pull=0.15)
        mj_limits = [mink.ConfigurationLimit(mj_model), cone_limit]
        out = []
        for idx in range(start, start + count):
            qs, Ts = sample_random_cone_path(op_robot, lb, ub, idx)
            q_prev = qs[0].copy()
            q_sols = []
            for T in Ts:
                mj_cfg.update(q_prev)
                pos_ori_task.set_target(mink.SE3.from_matrix(T))
                posture_task.set_target(q_prev)
                q_sol = None
                for _ in range(50):
                    T_cur = mj_cfg.get_transform_frame_to_world(ee_link, "body").as_matrix()
                    if float(np.linalg.norm(T_cur[:3, 3] - T[:3, 3])) <= 5e-4 and tool_angle_deg(T_cur) <= 30.0:
                        q_sol = mj_cfg.q.copy()
                        break
                    try:
                        vel = mink.solve_ik(mj_cfg, [pos_ori_task, posture_task], 0.2, "daqp", damping=1e-3, limits=mj_limits)
                    except mink.NoSolutionFound:
                        cone_limit.max_step_pull = 0.05
                        try:
                            vel = mink.solve_ik(mj_cfg, [pos_ori_task, posture_task], 0.2, "daqp", damping=1e-2, limits=mj_limits)
                        except mink.NoSolutionFound:
                            cone_limit.max_step_pull = 0.15
                            q_sol = None
                            break
                        cone_limit.max_step_pull = 0.15
                    mj_cfg.integrate_inplace(vel, 0.2)
                else:
                    q_sol = mj_cfg.q.copy()
                q_sols.append(q_sol)
                if q_sol is not None:
                    q_prev = q_sol
            j, d, c, f = eval_path_flags(op_robot, lb, ub, Ts, q_sols)
            out.append((idx, j, d, c, f))
        return out

    raise ValueError(solver_name)


def run_parallel_cpu_solver(solver_name: str, urdf_file: str, base_link: str, ee_link: str, n_workers: int = 8) -> np.ndarray:
    """Return int array of shape (N_PATHS, 4): [jump_steps, drift_steps, cone_steps, fail_steps]."""
    chunk = N_PATHS // n_workers
    tasks = []
    for w in range(n_workers):
        s = w * chunk
        c = N_PATHS - s if w == n_workers - 1 else chunk
        tasks.append((solver_name, urdf_file, base_link, ee_link, s, c))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker_cpu_solver, tasks))
    arr = np.zeros((N_PATHS, 4), dtype=np.int32)
    for part in parts:
        for idx, j, d, c, f in part:
            arr[idx] = (j, d, c, f)
    return arr


def run_pr8_subprocess(pr8_dir: str, urdf_file: str, base_link: str, ee_link: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_p = str(Path(td) / "pr8_10k.npy")
        env = os.environ.copy()
        env["PYTHONPATH"] = pr8_dir + ":" + str(BENCH_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--pr8-10k", urdf_file, base_link, ee_link, out_p],
            env=env,
            check=True,
        )
        return np.load(out_p)


def run_pyroki_batched(urdf_file: str, base_link: str, ee_link: str, batch_size: int = 250) -> np.ndarray:
    import jax
    import jax.numpy as jnp
    import jaxlie
    import jaxls
    import mujoco
    import optik
    import pyroki
    import yourdfpy

    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    lb = np.array(op_robot.joint_limits()[0], dtype=np.float64)
    ub = np.array(op_robot.joint_limits()[1], dtype=np.float64)

    mj_model = mujoco.MjModel.from_xml_path(urdf_file)
    mj_joint_names = [mj_model.joint(i).name for i in range(mj_model.njnt)]
    urdf = yourdfpy.URDF.load(urdf_file, load_meshes=False, build_scene_graph=True)
    pk_robot = pyroki.Robot.from_urdf(urdf)
    pk_names = list(pk_robot.joints.actuated_names)
    mj_to_pk = np.array([mj_joint_names.index(n) for n in pk_names], dtype=int)
    pk_to_mj = np.array([pk_names.index(n) for n in mj_joint_names], dtype=int)
    ee_idx = jnp.array(pk_robot.links.names.index(ee_link), dtype=jnp.int32)
    tool_axis_j = jnp.array(TOOL_AXIS, dtype=jnp.float32)
    target_vec_j = jnp.array(TARGET_VEC, dtype=jnp.float32)
    cos_thresh_j = jnp.array(math.cos(MAX_CONE_RAD - 0.005), dtype=jnp.float32)

    @jaxls.Cost.factory
    def cone_hinge_cost(vals: jaxls.VarValues, joint_var: jaxls.Var[jax.Array], weight: float) -> jax.Array:
        fk = pk_robot.forward_kinematics(vals[joint_var])[ee_idx]
        a_world = jaxlie.SO3(fk[0:4]).as_matrix() @ tool_axis_j
        return jnp.array([weight * jax.nn.relu(cos_thresh_j - jnp.dot(a_world, target_vec_j))])

    @jaxls.Cost.factory
    def seed_reg_cost(vals: jaxls.VarValues, joint_var: jaxls.Var[jax.Array], q_ref: jax.Array, weight: float) -> jax.Array:
        return weight * (vals[joint_var] - q_ref)

    term_cfg = jaxls.TerminationConfig(max_iterations=50, cost_tolerance=1e-7, gradient_tolerance=1e-5, parameter_tolerance=1e-6)

    def solve_one(target_wxyz_j: jax.Array, target_pos_j: jax.Array, q_prev_pk: jax.Array) -> jax.Array:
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

    solve_batch = jax.jit(jax.vmap(solve_one, in_axes=(0, 0, 0)))

    # Pre-generate paths in batches and run vmapped PyRoki
    arr = np.zeros((N_PATHS, 4), dtype=np.int32)
    for b_start in range(0, N_PATHS, batch_size):
        b_end = min(b_start + batch_size, N_PATHS)
        B = b_end - b_start
        batch_Ts = []
        q_prev_pk = np.zeros((B, len(lb)), dtype=np.float32)
        tw_all = np.zeros((N_WAYPOINTS, B, 4), dtype=np.float32)
        tp_all = np.zeros((N_WAYPOINTS, B, 3), dtype=np.float32)
        for bi, idx in enumerate(range(b_start, b_end)):
            qs, Ts = sample_random_cone_path(op_robot, lb, ub, idx)
            batch_Ts.append(Ts)
            q_prev_pk[bi] = qs[0][mj_to_pk].astype(np.float32)
            for t, T in enumerate(Ts):
                q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
                tw_all[t, bi] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
                tp_all[t, bi] = T[:3, 3]

        q_cur = jnp.array(q_prev_pk)
        sols_mj = np.zeros((B, N_WAYPOINTS, len(lb)), dtype=np.float64)
        for t in range(N_WAYPOINTS):
            q_cur = solve_batch(jnp.array(tw_all[t]), jnp.array(tp_all[t]), q_cur)
            sols_mj[:, t, :] = np.asarray(q_cur, dtype=np.float64)[:, pk_to_mj]

        for bi, idx in enumerate(range(b_start, b_end)):
            j, d, c, f = eval_path_flags(op_robot, lb, ub, batch_Ts[bi], [sols_mj[bi, t] for t in range(N_WAYPOINTS)])
            arr[idx] = (j, d, c, f)
    return arr


def summarize_solver(name: str, arr: np.ndarray, replan_mask: np.ndarray) -> dict:
    # arr columns: 0=jump_steps, 1=drift_steps, 2=cone_steps, 3=fail_steps
    has_j = arr[:, 0] > 0
    has_d = arr[:, 1] > 0
    has_c = arr[:, 2] > 0
    has_f = arr[:, 3] > 0
    clean = ~(has_j | has_d | has_c | has_f)

    def breakdown(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        # Mutually exclusive primary classification: failed > jumped > drifted (>1.5mm or cone) > clean
        f_m = has_f & mask
        j_m = (~has_f) & has_j & mask
        d_m = (~has_f) & (~has_j) & (has_d | has_c) & mask
        c_m = clean & mask
        return {
            "n": n,
            "succeeded_cleanly": int(c_m.sum()),
            "succeeded_cleanly_pct": round(100.0 * float(c_m.sum()) / n, 1),
            "jumped": int(j_m.sum()),
            "jumped_pct": round(100.0 * float(j_m.sum()) / n, 1),
            "drifted": int(d_m.sum()),
            "drifted_pct": round(100.0 * float(d_m.sum()) / n, 1),
            "failed": int(f_m.sum()),
            "failed_pct": round(100.0 * float(f_m.sum()) / n, 1),
            # Also non-exclusive raw defect path counts on subset
            "any_jump_paths": int((has_j & mask).sum()),
            "any_drift_paths": int((has_d & mask).sum()),
            "any_cone_paths": int((has_c & mask).sum()),
            "any_fail_paths": int((has_f & mask).sum()),
        }

    res = {
        "solver": name,
        "all_10k": {
            "clean_paths": int(clean.sum()),
            "clean_pct": round(100.0 * float(clean.sum()) / len(arr), 2),
            "silent_jump_paths": int(has_j.sum()),
            "silent_jump_steps": int(arr[:, 0].sum()),
            "tip_err_gt_1.5mm_paths": int(has_d.sum()),
            "tip_err_gt_1.5mm_steps": int(arr[:, 1].sum()),
            "cone_viol_paths": int(has_c.sum()),
            "cone_viol_steps": int(arr[:, 2].sum()),
            "fail_paths": int(has_f.sum()),
        },
        "on_replan_subset": breakdown(replan_mask),
    }
    a = res["all_10k"]
    r = res["on_replan_subset"]
    print(
        f"  {name:24s} | ALL 10k: clean={a['clean_pct']:5.2f}% | jumps={a['silent_jump_paths']:4d}p ({a['silent_jump_steps']:5d}s) | "
        f"tip>1.5mm={a['tip_err_gt_1.5mm_paths']:4d}p | cone>30.5°={a['cone_viol_paths']:4d}p | fail={a['fail_paths']:4d}p"
    )
    print(
        f"  {'':24s} | ON {r['n']} REPLAN PATHS: clean={r['succeeded_cleanly']:4d} ({r['succeeded_cleanly_pct']:4.1f}%) | "
        f"jumped={r['jumped']:4d} ({r['jumped_pct']:4.1f}%) | drifted={r['drifted']:4d} ({r['drifted_pct']:4.1f}%) | "
        f"failed={r['failed']:4d} ({r['failed_pct']:4.1f}%)"
    )
    return res


def run_robot(name: str, urdf_file: str, base_link: str, ee_link: str, pr8_dir: str) -> dict:
    print(f"\n==================== 10,000-Path Comparison: {name} ====================")
    t0 = time.perf_counter()
    bl_arr = run_parallel_cpu_solver("branch_locked", urdf_file, base_link, ee_link)
    replan_mask = bl_arr[:, 3] > 0
    print(f"  branch_locked_ik finished in {time.perf_counter()-t0:.1f}s (REPLAN on {int(replan_mask.sum())}/{N_PATHS} paths)")

    t1 = time.perf_counter()
    op53_arr = run_parallel_cpu_solver("optik_v053", urdf_file, base_link, ee_link)
    print(f"  optik v0.5.3 (1T speed) finished in {time.perf_counter()-t1:.1f}s")

    t2 = time.perf_counter()
    pr8_arr = run_pr8_subprocess(pr8_dir, urdf_file, base_link, ee_link)
    print(f"  optik PR #8 finished in {time.perf_counter()-t2:.1f}s")

    t3 = time.perf_counter()
    mink_arr = run_parallel_cpu_solver("mink_plain", urdf_file, base_link, ee_link)
    print(f"  plain mink + ConeLimit finished in {time.perf_counter()-t3:.1f}s")

    t4 = time.perf_counter()
    pk_arr = run_pyroki_batched(urdf_file, base_link, ee_link, batch_size=250)
    print(f"  PyRoki (JAX CPU) finished in {time.perf_counter()-t4:.1f}s\n")

    rows = [
        summarize_solver("branch_locked_ik", bl_arr, replan_mask),
        summarize_solver("optik v0.5.3 (1T speed)", op53_arr, replan_mask),
        summarize_solver("optik PR #8 (Newton)", pr8_arr, replan_mask),
        summarize_solver("mink + ConeLimit (plain)", mink_arr, replan_mask),
        summarize_solver("PyRoki (JAX CPU)", pk_arr, replan_mask),
    ]
    return {"robot": name, "n_paths": N_PATHS, "replan_paths": int(replan_mask.sum()), "solvers": rows}


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "--pr8-10k":
        arr = run_parallel_cpu_solver("optik_pr8", sys.argv[2], sys.argv[3], sys.argv[4])
        np.save(sys.argv[5], arr)
        return

    pr8_dir = os.environ.get("OPTIK_PR8_DIR", DEFAULT_PR8_DIR)
    results = {
        "n_paths": N_PATHS,
        "waypoints_per_path": N_WAYPOINTS,
        "robots": [
            run_robot("YAM", str(MODELS_DIR / "yam_kinematics.urdf"), "base_link", "link_6", pr8_dir),
            run_robot("UR3e", str(MODELS_DIR / "ur3e_kinematics.urdf"), "ur_base_link", "ur_ee_link", pr8_dir),
        ],
    }
    out_path = BENCH_DIR / "results_10k_comparison.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
