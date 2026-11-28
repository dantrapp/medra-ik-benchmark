#!/usr/bin/env python3
"""Property test: 10,000 random 30-deg cone paths per robot with lookahead & auto-reconfiguration.

Evaluates BranchLockedIK.plan_path() across 10,000 random 20-waypoint cone paths
(seeds 100_000..109_999) on YAM and UR3e, asserting hard invariants on EVERY
accepted path:
  - ZERO silent jumps: max |q_t - q_{t-1}| <= 0.50 rad across ALL steps (including
    retract, open-air switch, and re-approach)
  - Tip position error <= 1.50 mm at EVERY target waypoint
  - Tool cone angle <= 30.5 deg at EVERY target waypoint (relaxed ONLY during the
    elevated open-air branch switch at clearance height)
  - Joint limits respected at EVERY step

Reports exact counts of:
  - direct (first branch succeeded)
  - lookahead (alternate starting branch completed the full path cleanly)
  - reconfigure (automatic pipette-axis retract -> open-air switch -> re-approach)
  - INFEASIBLE (neither worked; upstream planner treats as invalid edge)
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import optik

from branch_locked_ik import (
    BranchLockedIK,
    PathPlanResult,
    mat_to_medra_pose,
    tool_angle_rad,
)

BENCH_DIR = Path(__file__).resolve().parent
MODELS_DIR = BENCH_DIR / "models"

N_PATHS = 10_000
N_WAYPOINTS = 20
MAX_CONE_RAD = math.radians(30.0)
CONE_TOL_DEG = 30.5
POS_TOL_MM = 1.5
STEP_CAP_RAD = 0.50
TOOL_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)
TARGET_VEC = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _sample_random_cone_path(
    op_robot: optik.Robot,
    lb: np.ndarray,
    ub: np.ndarray,
    idx: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(100_000 + idx)
    span = ub - lb
    q0 = None
    for _ in range(500):
        cand = rng.uniform(lb + 0.05 * span, ub - 0.05 * span)
        ang = math.degrees(tool_angle_rad(np.array(op_robot.fk(cand.tolist())), TOOL_AXIS, TARGET_VEC))
        if ang <= 26.0:
            q0 = cand
            break
    if q0 is None:
        q0 = 0.5 * (lb + ub)

    mag = 1.4 if rng.random() < 0.15 else 0.75
    q_end = None
    for _ in range(200):
        cand = np.clip(q0 + rng.uniform(-mag, mag, size=len(lb)), lb + 0.02 * span, ub - 0.02 * span)
        ang = math.degrees(tool_angle_rad(np.array(op_robot.fk(cand.tolist())), TOOL_AXIS, TARGET_VEC))
        if 32.0 <= ang <= 60.0:
            q_end = cand
            break
    if q_end is None:
        q_end = np.clip(q0 + rng.uniform(-0.6, 0.6, size=len(lb)), lb + 0.02 * span, ub - 0.02 * span)

    qs = np.linspace(q0, q_end, N_WAYPOINTS)
    Ts = [np.array(op_robot.fk(q.tolist()), dtype=np.float64) for q in qs]
    return qs, Ts


def _worker_chunk(args: tuple[str, str, str, int, int]) -> dict:
    urdf_file, base_link, ee_link, start_idx, count = args
    op_robot = optik.Robot.from_urdf_file(urdf_file, base_link, ee_link)
    lb = np.array(op_robot.joint_limits()[0], dtype=np.float64)
    ub = np.array(op_robot.joint_limits()[1], dtype=np.float64)

    solver = BranchLockedIK(
        urdf_file, base_link, ee_link,
        tool_axis_local=TOOL_AXIS, target_vec_world=TARGET_VEC,
        max_cone_angle_rad=MAX_CONE_RAD, max_step_rad=STEP_CAP_RAD,
        pos_tol_m=POS_TOL_MM / 1000.0, init_quality_time_s=0.004, init_parallelism=1,
    )

    modes: Counter[str] = Counter()
    infeasible_reasons: Counter[str] = Counter()
    mode_codes = np.zeros(count, dtype=np.int8)  # 0=direct, 1=lookahead, 2=reconfigure, 3=infeasible
    mode_map = {"direct": 0, "lookahead": 1, "reconfigure": 2, "infeasible": 3}

    silent_jumps = 0
    pos_violations = 0
    cone_violations = 0
    limit_violations = 0
    max_jump = 0.0
    max_pos_mm = 0.0
    max_cone_deg = 0.0

    for offset in range(count):
        idx = start_idx + offset
        qs, Ts = _sample_random_cone_path(op_robot, lb, ub, idx)
        poses = [mat_to_medra_pose(T) for T in Ts]
        res: PathPlanResult = solver.plan_path(poses, qs[0].tolist())
        modes[res.mode] += 1
        mode_codes[offset] = mode_map[res.mode]

        if res.status == "INFEASIBLE":
            infeasible_reasons[res.reason] += 1
            continue

        assert res.trajectory is not None and res.waypoint_indices is not None
        assert len(res.waypoint_indices) == N_WAYPOINTS
        traj = [np.array(q, dtype=np.float64) for q in res.trajectory]

        # Check joint limits & step cap on EVERY single trajectory step (incl. retract/air/approach)
        for i, q in enumerate(traj):
            if not (np.all(q >= lb - 1e-3) and np.all(q <= ub + 1e-3)):
                limit_violations += 1
            if i > 0:
                j = float(np.max(np.abs(q - traj[i - 1])))
                max_jump = max(max_jump, j)
                if j > STEP_CAP_RAD + 1e-6:
                    silent_jumps += 1

        # Check tip position & 30-deg cone at EVERY target waypoint
        for w_idx, t_idx in enumerate(res.waypoint_indices):
            T_sol = np.array(op_robot.fk(traj[t_idx].tolist()), dtype=np.float64)
            pos_mm = float(np.linalg.norm(T_sol[:3, 3] - Ts[w_idx][:3, 3])) * 1000.0
            cone_deg = math.degrees(tool_angle_rad(T_sol, TOOL_AXIS, TARGET_VEC))
            max_pos_mm = max(max_pos_mm, pos_mm)
            max_cone_deg = max(max_cone_deg, cone_deg)
            if pos_mm > POS_TOL_MM + 1e-6:
                pos_violations += 1
            if cone_deg > CONE_TOL_DEG + 1e-6:
                cone_violations += 1

    return {
        "start_idx": start_idx,
        "mode_codes": mode_codes,
        "modes": dict(modes),
        "infeasible_reasons": dict(infeasible_reasons),
        "silent_jumps": silent_jumps,
        "pos_violations": pos_violations,
        "cone_violations": cone_violations,
        "limit_violations": limit_violations,
        "max_jump": max_jump,
        "max_pos_mm": max_pos_mm,
        "max_cone_deg": max_cone_deg,
    }


def run_robot(name: str, urdf_file: str, base_link: str, ee_link: str, n_workers: int = 8) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    chunk = N_PATHS // n_workers
    tasks = []
    for w in range(n_workers):
        s = w * chunk
        c = N_PATHS - s if w == n_workers - 1 else chunk
        tasks.append((urdf_file, base_link, ee_link, s, c))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker_chunk, tasks))

    elapsed_s = time.perf_counter() - t0
    modes: Counter[str] = Counter()
    inf_reasons: Counter[str] = Counter()
    all_codes = np.zeros(N_PATHS, dtype=np.int8)
    for p in parts:
        modes.update(p["modes"])
        inf_reasons.update(p["infeasible_reasons"])
        s = p["start_idx"]
        all_codes[s : s + len(p["mode_codes"])] = p["mode_codes"]

    silent_jumps = sum(p["silent_jumps"] for p in parts)
    pos_viol = sum(p["pos_violations"] for p in parts)
    cone_viol = sum(p["cone_violations"] for p in parts)
    lim_viol = sum(p["limit_violations"] for p in parts)
    max_jump = max(p["max_jump"] for p in parts)
    max_pos = max(p["max_pos_mm"] for p in parts)
    max_cone = max(p["max_cone_deg"] for p in parts)

    assert silent_jumps == 0, f"{name}: {silent_jumps} silent jumps!"
    assert pos_viol == 0, f"{name}: {pos_viol} tip position violations!"
    assert cone_viol == 0, f"{name}: {cone_viol} cone violations!"
    assert lim_viol == 0, f"{name}: {lim_viol} joint limit violations!"

    direct = modes["direct"]
    lookahead = modes["lookahead"]
    reconf = modes["reconfigure"]
    infeas = modes["infeasible"]
    solved = direct + lookahead + reconf

    out = {
        "robot": name,
        "paths": N_PATHS,
        "waypoints_per_path": N_WAYPOINTS,
        "solved_paths": solved,
        "solved_pct": round(100.0 * solved / N_PATHS, 2),
        "direct": direct,
        "direct_pct": round(100.0 * direct / N_PATHS, 2),
        "lookahead": lookahead,
        "lookahead_pct": round(100.0 * lookahead / N_PATHS, 2),
        "reconfigure": reconf,
        "reconfigure_pct": round(100.0 * reconf / N_PATHS, 2),
        "infeasible": infeas,
        "infeasible_pct": round(100.0 * infeas / N_PATHS, 2),
        "infeasible_reasons": dict(inf_reasons.most_common()),
        "silent_jumps": silent_jumps,
        "pos_violations": pos_viol,
        "cone_violations": cone_viol,
        "max_jump_rad": round(max_jump, 4),
        "max_pos_err_mm": round(max_pos, 4),
        "max_cone_deg": round(max_cone, 2),
        "elapsed_s": round(elapsed_s, 1),
    }
    print(
        f"  PASS {name:6s} | solved={solved}/{N_PATHS} ({out['solved_pct']:5.2f}%) | "
        f"direct={direct} ({out['direct_pct']:.2f}%) | lookahead={lookahead} ({out['lookahead_pct']:.2f}%) | "
        f"reconfig={reconf} ({out['reconfigure_pct']:.2f}%) | INFEASIBLE={infeas} ({out['infeasible_pct']:.2f}%) | "
        f"jumps=0 pos<=1.5mm ({max_pos:.3f}) cone<=30.5° ({max_cone:.2f}°) | {elapsed_s:.1f}s"
    )
    print(f"              infeasible reasons: {out['infeasible_reasons']}")
    return out, all_codes


def main():
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running 10,000-path lookahead + auto-reconfig property test ({n_workers} workers)...")
    yam_res, yam_codes = run_robot("YAM", str(MODELS_DIR / "yam_kinematics.urdf"), "base_link", "link_6", n_workers)
    ur3e_res, ur3e_codes = run_robot("UR3e", str(MODELS_DIR / "ur3e_kinematics.urdf"), "ur_base_link", "ur_ee_link", n_workers)

    np.save(BENCH_DIR / "modes_10k_yam.npy", yam_codes)
    np.save(BENCH_DIR / "modes_10k_ur3e.npy", ur3e_codes)
    out = {
        "n_paths": N_PATHS,
        "waypoints_per_path": N_WAYPOINTS,
        "step_cap_rad": STEP_CAP_RAD,
        "pos_tol_mm": POS_TOL_MM,
        "cone_tol_deg": CONE_TOL_DEG,
        "robots": [yam_res, ur3e_res],
    }
    out_path = BENCH_DIR / "results_property_test.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL PROPERTY ASSERTIONS PASSED. Saved {out_path}")


if __name__ == "__main__":
    main()
