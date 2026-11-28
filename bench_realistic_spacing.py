#!/usr/bin/env python3
"""Realistic-spacing check (1,000 paths x 50 waypoints, L2 p50 ~ 0.021 rad / ~4 mm).

Matches the exact consecutive-waypoint spacing of the 5x100 cone paths
(p50 ~ 0.022 rad / ~4 mm, p95 ~ 0.040 rad / ~9 mm) on the first 1,000 random
paths (seeds 100_000..100_999) for branch_locked_ik, optik v0.5.3 (1T speed),
plain mink + ConeLimit, and PyRoki.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = BENCH_DIR / "models"

N_PATHS = 1000
N_WAYPOINTS = 50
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


def sample_fine_path(op_robot, lb: np.ndarray, ub: np.ndarray, idx: int) -> tuple[np.ndarray, list[np.ndarray]]:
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


def eval_flags(op_robot, lb, ub, Ts, q_sols):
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


def _worker(args):
    solver_name, urdf_file, base_link, ee_link, start, count = args
    import optik

    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    op_robot.set_parallelism(1)
    lb = np.array(op_robot.joint_limits()[0], dtype=np.float64)
    ub = np.array(op_robot.joint_limits()[1], dtype=np.float64)

    if solver_name == "branch_locked_plan":
        from branch_locked_ik import BranchLockedIK

        bl = BranchLockedIK(
            urdf_file, base_link, ee_link,
            tool_axis_local=TOOL_AXIS, target_vec_world=TARGET_VEC,
            max_cone_angle_rad=MAX_CONE_RAD, max_step_rad=STEP_CAP_RAD,
            pos_tol_m=POS_TOL_MM / 1000.0, init_quality_time_s=0.004, init_parallelism=1,
        )
        modes = {"direct": 0, "lookahead": 0, "reconfigure": 0, "infeasible": 0}
        j_p = d_p = c_p = 0
        for idx in range(start, start + count):
            qs, Ts = sample_fine_path(op_robot, lb, ub, idx)
            res = bl.plan_path([mat_to_medra_pose(T) for T in Ts], qs[0].tolist())
            modes[res.mode] += 1
            if res.status == "OK":
                traj = [np.array(q, dtype=np.float64) for q in res.trajectory]
                if any(float(np.max(np.abs(traj[i] - traj[i - 1]))) > STEP_CAP_RAD + 1e-6 for i in range(1, len(traj))):
                    j_p += 1
                wps = [traj[i] for i in res.waypoint_indices]
                _, d, c, _ = eval_flags(op_robot, lb, ub, Ts, wps)
                if d: d_p += 1
                if c: c_p += 1
        return {"modes": modes, "jumps": j_p, "drifts": d_p, "cones": c_p}

    if solver_name == "optik_v053":
        cfg = optik.SolverConfig(solution_mode="speed", max_time=0.05, tol_f=1e-8)
        clean = jp = dp = cp = fp = 0
        for idx in range(start, start + count):
            qs, Ts = sample_fine_path(op_robot, lb, ub, idx)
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
            j, d, c, f = eval_flags(op_robot, lb, ub, Ts, q_sols)
            jp += j > 0; dp += d > 0; cp += c > 0; fp += f > 0
            clean += (j == 0 and d == 0 and c == 0 and f == 0)
        return {"clean": clean, "jumps": jp, "drifts": dp, "cones": cp, "fails": fp}

    if solver_name == "mink_plain":
        import mink, mujoco
        from mink_cone_limit import ConeLimit

        mj_model = mujoco.MjModel.from_xml_path(urdf_file)
        mj_cfg = mink.Configuration(mj_model)
        task = mink.FrameTask(frame_name=ee_link, frame_type="body", position_cost=10.0, orientation_cost=0.5, lm_damping=1e-2)
        post = mink.PostureTask(mj_model, cost=0.05)
        cone = ConeLimit(mj_model, ee_link, TOOL_AXIS, TARGET_VEC, MAX_CONE_RAD, gain=0.85, margin_rad=0.005, max_step_pull=0.15)
        lims = [mink.ConfigurationLimit(mj_model), cone]
        clean = jp = dp = cp = fp = 0
        for idx in range(start, start + count):
            qs, Ts = sample_fine_path(op_robot, lb, ub, idx)
            q_prev = qs[0].copy()
            q_sols = []
            for T in Ts:
                mj_cfg.update(q_prev)
                task.set_target(mink.SE3.from_matrix(T))
                post.set_target(q_prev)
                q_sol = None
                for _ in range(50):
                    T_cur = mj_cfg.get_transform_frame_to_world(ee_link, "body").as_matrix()
                    if float(np.linalg.norm(T_cur[:3, 3] - T[:3, 3])) <= 5e-4 and tool_angle_deg(T_cur) <= 30.0:
                        q_sol = mj_cfg.q.copy(); break
                    try:
                        vel = mink.solve_ik(mj_cfg, [task, post], 0.2, "daqp", damping=1e-3, limits=lims)
                    except mink.NoSolutionFound:
                        cone.max_step_pull = 0.05
                        try:
                            vel = mink.solve_ik(mj_cfg, [task, post], 0.2, "daqp", damping=1e-2, limits=lims)
                        except mink.NoSolutionFound:
                            cone.max_step_pull = 0.15; q_sol = None; break
                        cone.max_step_pull = 0.15
                    mj_cfg.integrate_inplace(vel, 0.2)
                else:
                    q_sol = mj_cfg.q.copy()
                q_sols.append(q_sol)
                if q_sol is not None: q_prev = q_sol
            j, d, c, f = eval_flags(op_robot, lb, ub, Ts, q_sols)
            jp += j > 0; dp += d > 0; cp += c > 0; fp += f > 0
            clean += (j == 0 and d == 0 and c == 0 and f == 0)
        return {"clean": clean, "jumps": jp, "drifts": dp, "cones": cp, "fails": fp}


def run_parallel(solver_name, urdf, b, e, n_workers=8):
    chunk = N_PATHS // n_workers
    tasks = [(solver_name, urdf, b, e, w * chunk, N_PATHS - w * chunk if w == n_workers - 1 else chunk) for w in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker, tasks))
    if solver_name == "branch_locked_plan":
        modes = {k: sum(p["modes"][k] for p in parts) for k in ("direct", "lookahead", "reconfigure", "infeasible")}
        return {"modes": modes, "solved": N_PATHS - modes["infeasible"], "jumps": sum(p["jumps"] for p in parts), "drifts": sum(p["drifts"] for p in parts), "cones": sum(p["cones"] for p in parts)}
    return {k: sum(p[k] for p in parts) for k in ("clean", "jumps", "drifts", "cones", "fails")}


def main():
    import optik
    out = {"n_paths": N_PATHS, "n_waypoints": N_WAYPOINTS, "robots": {}}
    for name, urdf, b, e in [
        ("YAM", str(MODELS_DIR / "yam_kinematics.urdf"), "base_link", "link_6"),
        ("UR3e", str(MODELS_DIR / "ur3e_kinematics.urdf"), "ur_base_link", "ur_ee_link"),
    ]:
        t0 = time.perf_counter()
        op = optik.Robot.from_urdf_file(urdf, b, e)
        lb, ub = np.array(op.joint_limits()[0]), np.array(op.joint_limits()[1])
        l2s, dpos = [], []
        for idx in range(N_PATHS):
            qs, Ts = sample_fine_path(op, lb, ub, idx)
            l2s.extend(np.linalg.norm(np.diff(qs, axis=0), axis=1))
            dpos.extend(np.linalg.norm(Ts[i + 1][:3, 3] - Ts[i][:3, 3]) * 1000.0 for i in range(len(Ts) - 1))
        spacing = {
            "l2_p50_rad": round(float(np.median(l2s)), 4),
            "l2_p95_rad": round(float(np.percentile(l2s, 95)), 4),
            "pos_p50_mm": round(float(np.median(dpos)), 2),
            "pos_p95_mm": round(float(np.percentile(dpos, 95)), 2),
        }
        bl = run_parallel("branch_locked_plan", urdf, b, e)
        op53 = run_parallel("optik_v053", urdf, b, e)
        mk = run_parallel("mink_plain", urdf, b, e)
        out["robots"][name] = {"spacing": spacing, "branch_locked_ik": bl, "optik_v053_1t": op53, "mink_plain": mk}
        print(f"=== {name} (1,000 x 50-wp | L2 p50={spacing['l2_p50_rad']} p95={spacing['l2_p95_rad']} rad | pos p50={spacing['pos_p50_mm']} p95={spacing['pos_p95_mm']} mm | {time.perf_counter()-t0:.1f}s) ===")
        print(f"  branch_locked_ik : solved={bl['solved']}/1000 ({bl['solved']/10:.1f}%) | modes={bl['modes']} | jumps={bl['jumps']} drifts={bl['drifts']} cones={bl['cones']}")
        print(f"  optik v0.5.3 (1T): clean={op53['clean']}/1000 ({op53['clean']/10:.1f}%) | jumps={op53['jumps']}p | drifts={op53['drifts']}p | fails={op53['fails']}p")
        print(f"  mink plain       : clean={mk['clean']}/1000 ({mk['clean']/10:.1f}%) | jumps={mk['jumps']}p | drifts={mk['drifts']}p | cones={mk['cones']}p")
    (BENCH_DIR / "results_realistic_spacing.json").write_text(json.dumps(out, indent=2))
    print("Saved results_realistic_spacing.json")


if __name__ == "__main__":
    main()
