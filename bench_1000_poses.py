#!/usr/bin/env python3
"""
Benchmark 1: 1,000 random reachable poses — optik v0.5.3+medra vs mink vs PyRoki (JAX CPU)
Models:
  - yam_kinematics.urdf (medra-ai/i2rt YAM arm, base_link -> link_6)
  - ur3e_kinematics.urdf (medra-ai/optik UR3e arm, ur_base_link -> ur_ee_link)
  - yam_mjcf_kinematics.xml (medra-ai/i2rt native MJCF YAM, mink-only parity check)

Both Global (random uniform seed) and Warm-Start (q_gt + N(0, 0.20 rad)) regimes are run
with IDENTICAL targets and IDENTICAL seeds for every solver.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlie
import jaxls
import mink
import mujoco
import numpy as np
import optik
import pyroki
import yourdfpy
from scipy.spatial.transform import Rotation

BENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = BENCH_DIR / "models"

POS_TOL_M = 1e-3       # 1.0 mm
ROT_TOL_RAD = 1e-2     # 0.01 rad (~0.57 deg)
LIMIT_TOL_RAD = 1e-3
N_POSES = 1000


def rot_error_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(R_a.T @ R_b).as_rotvec()))


def mat_to_medra_pose(T: np.ndarray) -> list[float]:
    # [px, py, pz, qw, qx, qy, qz]
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def eval_solution(op_robot: optik.Robot, lb: np.ndarray, ub: np.ndarray, q: np.ndarray | None, T_target: np.ndarray):
    if q is None or not np.all(np.isfinite(q)):
        return False, float("nan"), float("nan")
    in_limits = bool(np.all(q >= lb - LIMIT_TOL_RAD) and np.all(q <= ub + LIMIT_TOL_RAD))
    T_sol = np.array(op_robot.fk(q.tolist()))
    pos_err = float(np.linalg.norm(T_sol[:3, 3] - T_target[:3, 3]))
    rot_err = rot_error_rad(T_sol[:3, :3], T_target[:3, :3])
    ok = in_limits and (pos_err <= POS_TOL_M) and (rot_err <= ROT_TOL_RAD)
    return ok, pos_err, rot_err


def summarize(name: str, times_ms: list[float], oks: list[bool], pos_errs_m: list[float], rot_errs_rad: list[float], extra: dict | None = None):
    t = np.array(times_ms)
    ok_arr = np.array(oks, dtype=bool)
    pos_ok = np.array(pos_errs_m)[ok_arr] * 1000.0  # mm
    rot_ok = np.array(rot_errs_rad)[ok_arr] * 1000.0  # mrad
    res = {
        "solver": name,
        "n": len(oks),
        "success_count": int(ok_arr.sum()),
        "success_rate_pct": round(100.0 * float(ok_arr.mean()), 2),
        "median_ms": round(float(np.median(t)), 4),
        "p95_ms": round(float(np.percentile(t, 95)), 4),
        "mean_ms": round(float(np.mean(t)), 4),
        "median_pos_err_mm": round(float(np.median(pos_ok)), 5) if len(pos_ok) else None,
        "p95_pos_err_mm": round(float(np.percentile(pos_ok, 95)), 5) if len(pos_ok) else None,
        "median_rot_err_mrad": round(float(np.median(rot_ok)), 5) if len(rot_ok) else None,
        "p95_rot_err_mrad": round(float(np.percentile(rot_ok, 95)), 5) if len(rot_ok) else None,
    }
    if extra:
        res.update(extra)
    print(
        f"  {name:34s} | succ={res['success_rate_pct']:6.2f}% | "
        f"p50={res['median_ms']:7.3f} ms | p95={res['p95_ms']:7.3f} ms | "
        f"pos={str(res['median_pos_err_mm']):>8s} mm | rot={str(res['median_rot_err_mrad']):>8s} mrad"
    )
    return res


def run_optik(op_robot: optik.Robot, targets_T: list[np.ndarray], seeds: np.ndarray, lb: np.ndarray, ub: np.ndarray, parallelism: int, mode: str = "speed", max_time: float = 0.05):
    op_robot.set_parallelism(parallelism)
    cfg = optik.SolverConfig(solution_mode=mode, max_time=max_time, tol_f=1e-8)
    targets_medra = [mat_to_medra_pose(T) for T in targets_T]
    # Warmup
    for i in range(5):
        op_robot.ik_medra(cfg, targets_medra[i], seeds[i].tolist())
    times, oks, pos_errs, rot_errs = [], [], [], []
    for i in range(len(targets_T)):
        t0 = time.perf_counter()
        sol = op_robot.ik_medra(cfg, targets_medra[i], seeds[i].tolist())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        q_sol = np.array(sol[0], dtype=np.float64) if sol is not None else None
        ok, pe, re = eval_solution(op_robot, lb, ub, q_sol, targets_T[i])
        times.append(dt_ms); oks.append(ok); pos_errs.append(pe); rot_errs.append(re)
    return times, oks, pos_errs, rot_errs


def run_mink(
    mj_model: mujoco.MjModel,
    ee_body: str,
    op_eval_robot: optik.Robot | None,
    lb: np.ndarray,
    ub: np.ndarray,
    targets_T: list[np.ndarray],
    seeds: np.ndarray,
    dt: float = 0.25,
    max_iters: int = 80,
    qp_solver: str = "daqp",
):
    cfg = mink.Configuration(mj_model)
    task = mink.FrameTask(
        frame_name=ee_body,
        frame_type="body",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1e-2,
    )
    limits = [mink.ConfigurationLimit(mj_model)]
    tasks = [task]
    targets_se3 = [mink.SE3.from_matrix(T) for T in targets_T]

    def solve_one(T_se3: mink.SE3, q0: np.ndarray):
        cfg.update(q0)
        task.set_target(T_se3)
        for _ in range(max_iters):
            err = task.compute_error(cfg)
            if np.linalg.norm(err[:3]) <= 5e-4 and np.linalg.norm(err[3:]) <= 5e-3:
                return cfg.q.copy()
            vel = mink.solve_ik(cfg, tasks, dt, qp_solver, damping=1e-3, limits=limits)
            cfg.integrate_inplace(vel, dt)
        return cfg.q.copy()

    # Warmup
    for i in range(5):
        solve_one(targets_se3[i], seeds[i])

    times, oks, pos_errs, rot_errs = [], [], [], []
    for i in range(len(targets_T)):
        t0 = time.perf_counter()
        q_sol = solve_one(targets_se3[i], seeds[i])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if op_eval_robot is not None:
            ok, pe, re = eval_solution(op_eval_robot, lb, ub, q_sol, targets_T[i])
        else:
            cfg.update(q_sol)
            T_sol = cfg.get_transform_frame_to_world(ee_body, "body").as_matrix()
            in_lim = bool(np.all(q_sol >= lb - LIMIT_TOL_RAD) and np.all(q_sol <= ub + LIMIT_TOL_RAD))
            pe = float(np.linalg.norm(T_sol[:3, 3] - targets_T[i][:3, 3]))
            re = rot_error_rad(T_sol[:3, :3], targets_T[i][:3, :3])
            ok = in_lim and pe <= POS_TOL_M and re <= ROT_TOL_RAD
        times.append(dt_ms); oks.append(ok); pos_errs.append(pe); rot_errs.append(re)
    return times, oks, pos_errs, rot_errs


def build_pyroki_solver(urdf_path: str, ee_link: str, mj_joint_names: list[str]):
    urdf = yourdfpy.URDF.load(urdf_path, load_meshes=False, build_scene_graph=True)
    robot = pyroki.Robot.from_urdf(urdf)
    pk_names = list(robot.joints.actuated_names)
    mj_to_pk = np.array([mj_joint_names.index(n) for n in pk_names], dtype=int)
    pk_to_mj = np.array([pk_names.index(n) for n in mj_joint_names], dtype=int)
    ee_idx = jnp.array(robot.links.names.index(ee_link), dtype=jnp.int32)

    @jax.jit
    def solve_ik_jit(target_wxyz: jax.Array, target_pos: jax.Array, q0_pk: jax.Array) -> jax.Array:
        joint_var = robot.joint_var_cls(0)
        target_se3 = jaxlie.SE3.from_rotation_and_translation(
            jaxlie.SO3(target_wxyz), target_pos
        )
        costs = [
            pyroki.costs.pose_cost_analytic_jac(
                robot,
                joint_var,
                target_se3,
                ee_idx,
                pos_weight=50.0,
                ori_weight=10.0,
            ),
            pyroki.costs.limit_cost(
                robot,
                joint_var,
                weight=100.0,
            ),
        ]
        sol = (
            jaxls.LeastSquaresProblem(costs, [joint_var])
            .analyze()
            .solve(
                initial_vals=jaxls.VarValues.make([joint_var.with_value(q0_pk)]),
                linear_solver="dense_cholesky",
                trust_region=jaxls.TrustRegionConfig(),
                termination=jaxls.TerminationConfig(
                    max_iterations=50,
                    cost_tolerance=1e-7,
                    gradient_tolerance=1e-5,
                    parameter_tolerance=1e-6,
                ),
                verbose=False,
            )
        )
        return sol[joint_var]

    return solve_ik_jit, mj_to_pk, pk_to_mj


def run_pyroki(urdf_path: str, ee_link: str, mj_joint_names: list[str], op_robot: optik.Robot, lb: np.ndarray, ub: np.ndarray, targets_T: list[np.ndarray], seeds: np.ndarray):
    solve_ik_jit, mj_to_pk, pk_to_mj = build_pyroki_solver(urdf_path, ee_link, mj_joint_names)
    targets_wxyz = []
    targets_pos = []
    for T in targets_T:
        q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
        targets_wxyz.append(jnp.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=jnp.float32))
        targets_pos.append(jnp.array(T[:3, 3], dtype=jnp.float32))
    seeds_pk = [jnp.array(seeds[i][mj_to_pk], dtype=jnp.float32) for i in range(len(seeds))]

    # Compile + warmup (measure JIT compile time separately!)
    t_jit0 = time.perf_counter()
    _ = solve_ik_jit(targets_wxyz[0], targets_pos[0], seeds_pk[0]).block_until_ready()
    jit_compile_s = time.perf_counter() - t_jit0
    for i in range(1, 5):
        _ = solve_ik_jit(targets_wxyz[i], targets_pos[i], seeds_pk[i]).block_until_ready()

    times, oks, pos_errs, rot_errs = [], [], [], []
    for i in range(len(targets_T)):
        t0 = time.perf_counter()
        q_pk = solve_ik_jit(targets_wxyz[i], targets_pos[i], seeds_pk[i]).block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        q_sol = np.asarray(q_pk, dtype=np.float64)[pk_to_mj]
        ok, pe, re = eval_solution(op_robot, lb, ub, q_sol, targets_T[i])
        times.append(dt_ms); oks.append(ok); pos_errs.append(pe); rot_errs.append(re)
    return times, oks, pos_errs, rot_errs, jit_compile_s


def benchmark_robot(name: str, urdf_file: str, base_link: str, ee_link: str):
    print(f"\n==================== {name} ({N_POSES} poses) ====================")
    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    mj_model = mujoco.MjModel.from_xml_path(urdf_file)
    mj_joint_names = [mj_model.joint(i).name for i in range(mj_model.njnt)]
    lb, ub = np.array(op_robot.joint_limits()[0]), np.array(op_robot.joint_limits()[1])
    span = ub - lb

    rng = np.random.default_rng(2026)
    q_gt = rng.uniform(lb + 0.02 * span, ub - 0.02 * span, size=(N_POSES, len(lb)))
    targets_T = [np.array(op_robot.fk(q.tolist())) for q in q_gt]

    global_seeds = rng.uniform(lb + 0.01 * span, ub - 0.01 * span, size=(N_POSES, len(lb)))
    warm_seeds = np.clip(q_gt + rng.normal(0.0, 0.20, size=q_gt.shape), lb + 1e-4, ub - 1e-4)

    out = {"robot": name, "urdf": os.path.basename(urdf_file), "n_poses": N_POSES, "regimes": {}}

    for regime_name, seeds in [("global_random_seed", global_seeds), ("warm_start_0.2rad", warm_seeds)]:
        print(f"\n--- {name} | {regime_name} ---")
        rows = []

        t, o, p, r = run_optik(op_robot, targets_T, seeds, lb, ub, parallelism=1, mode="speed")
        rows.append(summarize("optik v0.5.3 (1 thread, speed)", t, o, p, r))

        n_cpu = os.cpu_count() or 8
        t, o, p, r = run_optik(op_robot, targets_T, seeds, lb, ub, parallelism=n_cpu, mode="speed")
        rows.append(summarize(f"optik v0.5.3 ({n_cpu} threads, speed)", t, o, p, r))

        t, o, p, r = run_mink(mj_model, ee_link, op_robot, lb, ub, targets_T, seeds, dt=0.25, max_iters=80)
        rows.append(summarize("mink 1.4.0 (MuJoCo+DAQP)", t, o, p, r))

        t, o, p, r, jit_s = run_pyroki(urdf_file, ee_link, mj_joint_names, op_robot, lb, ub, targets_T, seeds)
        rows.append(summarize("PyRoki (JAX CPU, dense_cholesky)", t, o, p, r, extra={"jit_compile_s": round(jit_s, 2)}))

        out["regimes"][regime_name] = rows

    return out


def benchmark_yam_mjcf_mink():
    print(f"\n==================== YAM native MJCF (yam.xml, mink only, {N_POSES} poses) ====================")
    mj_model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "yam_mjcf_kinematics.xml"))
    cfg = mink.Configuration(mj_model)
    lb = mj_model.jnt_range[:, 0].copy()
    ub = mj_model.jnt_range[:, 1].copy()
    span = ub - lb
    rng = np.random.default_rng(2026)
    q_gt = rng.uniform(lb + 0.02 * span, ub - 0.02 * span, size=(N_POSES, len(lb)))
    targets_T = []
    for q in q_gt:
        cfg.update(q)
        targets_T.append(cfg.get_transform_frame_to_world("link6", "body").as_matrix())
    global_seeds = rng.uniform(lb + 0.01 * span, ub - 0.01 * span, size=(N_POSES, len(lb)))
    warm_seeds = np.clip(q_gt + rng.normal(0.0, 0.20, size=q_gt.shape), lb + 1e-4, ub - 1e-4)

    out = {"robot": "YAM_MJCF", "xml": "yam.xml", "n_poses": N_POSES, "regimes": {}}
    for regime_name, seeds in [("global_random_seed", global_seeds), ("warm_start_0.2rad", warm_seeds)]:
        print(f"\n--- YAM_MJCF (yam.xml) | {regime_name} ---")
        t, o, p, r = run_mink(mj_model, "link6", None, lb, ub, targets_T, seeds, dt=0.25, max_iters=80)
        out["regimes"][regime_name] = [summarize("mink 1.4.0 (yam.xml native MJCF)", t, o, p, r)]
    return out


def main():
    meta = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "optik_version": importlib.metadata.version("optik-py"),
        "jax_version": importlib.metadata.version("jax"),
        "mink_version": importlib.metadata.version("mink"),
        "mujoco_version": importlib.metadata.version("mujoco"),
        "pyroki_version": importlib.metadata.version("pyroki"),
        "pos_tol_mm": POS_TOL_M * 1000.0,
        "rot_tol_mrad": ROT_TOL_RAD * 1000.0,
        "n_poses": N_POSES,
    }
    results = {
        "meta": meta,
        "robots": [
            benchmark_robot("YAM", str(MODELS_DIR / "yam_kinematics.urdf"), "base_link", "link_6"),
            benchmark_robot("UR3e", str(MODELS_DIR / "ur3e_kinematics.urdf"), "ur_base_link", "ur_ee_link"),
            benchmark_yam_mjcf_mink(),
        ],
    }
    out_path = BENCH_DIR / "results_1000_poses.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
