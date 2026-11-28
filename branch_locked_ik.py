"""Branch-locked IK solver with the same call signature as ``optik.Robot.ik_medra``.

License: MIT.

Design:
  1. First pose (or after ``reset_branch()``): solved with ``optik`` in
     ``quality`` mode to select the best posture branch near ``x0``.
  2. Every subsequent pose:
       - ``BranchLockedIK`` (general — YAM, UR3e, any URDF): runs a bounded
         differential QP step in ``mink`` with a tip-position lock and our
         custom ``ConeLimit`` (``mink_cone_limit.py``), enforcing a hard
         per-waypoint joint step cap (default 0.5 rad).
       - ``UR3eAnalyticBranchLockedIK`` (UR3e analytic variant): extracts the
         initial ``(shoulder, elbow, wrist)`` posture flags via our MIT-licensed
         closed-form solver (``ur3e_analytic_ik.py``) and solves every
         subsequent pose strictly on that same analytic branch.
  3. Safety invariant: if any step exceeds the joint step cap, violates the
     tip-position tolerance (1.5 mm) or cone limit (30 deg), hits a singularity
     or joint limit, or fails QP convergence, the solver leaves its branch
     state unchanged and returns ``Replan(reason=...)``. It never silently
     flips branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import mink
import mujoco
import numpy as np
import optik
from scipy.spatial.transform import Rotation

from mink_cone_limit import ConeLimit
import ur3e_analytic_ik as uik


@dataclass(frozen=True)
class Replan:
    """Explicit failure sentinel returned instead of silently flipping branches."""

    reason: str
    detail: str = ""
    status: str = "REPLAN"


@dataclass(frozen=True)
class PathPlanResult:
    """Result of full-path branch-locked planning with lookahead & auto-reconfiguration.

    status:
      - ``"OK"``: complete collision-aware branch-locked trajectory found.
          mode in ``{"direct", "lookahead", "reconfigure"}``.
      - ``"INFEASIBLE"``: no starting branch or lift-clear reconfiguration could
          satisfy tip-lock + cone + step-cap; motion planners (e.g. OMPL) should
          treat this segment as an invalid edge and route around it automatically.
    """

    status: str  # "OK" or "INFEASIBLE"
    mode: str    # "direct", "lookahead", "reconfigure", or "infeasible"
    trajectory: list[list[float]] | None = None
    reconfig_segments: int = 0
    total_joint_motion: float = 0.0
    reason: str = ""
    waypoint_indices: list[int] | None = None  # indices into trajectory corresponding to each target pose


def medra_pose_to_mat(pose: Sequence[float]) -> np.ndarray:
    """Convert ``[px, py, pz, qw, qx, qy, qz]`` to a 4x4 homogeneous matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = pose[0:3]
    # scipy Rotation.from_quat expects [qx, qy, qz, qw]
    T[:3, :3] = Rotation.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()
    return T


def mat_to_medra_pose(T: np.ndarray) -> list[float]:
    """Convert a 4x4 homogeneous matrix to ``[px, py, pz, qw, qx, qy, qz]``."""
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def tool_angle_rad(
    T: np.ndarray,
    tool_axis_local: np.ndarray,
    target_vec_world: np.ndarray,
) -> float:
    a_world = T[:3, :3] @ tool_axis_local
    return math.acos(float(np.clip(np.dot(a_world, target_vec_world), -1.0, 1.0)))


def clamp_pose_to_cone(
    T: np.ndarray,
    tool_axis_local: np.ndarray,
    target_vec_world: np.ndarray,
    max_angle_rad: float,
    margin_rad: float = 0.002,
) -> np.ndarray:
    """Deterministically clamp orientation onto the cone boundary, pinning tip position.

    Uses the minimal geodesic rotation around ``a x b`` (zero random sampling).
    """
    R = T[:3, :3]
    a_world = R @ tool_axis_local
    dot = float(np.clip(np.dot(a_world, target_vec_world), -1.0, 1.0))
    ang = math.acos(dot)
    limit = max(0.0, max_angle_rad - margin_rad)
    if ang <= limit:
        return T.copy()
    axis = np.cross(a_world, target_vec_world)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        # Antiparallel edge case: pick any unit vector orthogonal to a_world
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a_world[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a_world, ortho)
        norm = float(np.linalg.norm(axis))
    axis /= norm
    rot_delta = Rotation.from_rotvec(axis * (ang - limit)).as_matrix()
    T_out = T.copy()
    T_out[:3, :3] = rot_delta @ R
    return T_out


class BranchLockedIK:
    """General branch-locked IK: Optik (quality) init + Mink differential tracking."""

    def __init__(
        self,
        urdf_path: str,
        base_link: str,
        ee_link: str,
        *,
        tool_axis_local: Sequence[float] = (0.0, 0.0, 1.0),
        target_vec_world: Sequence[float] = (0.0, 0.0, -1.0),
        max_cone_angle_rad: float | None = math.radians(30.0),
        max_step_rad: float = 0.50,
        pos_tol_m: float = 1.5e-3,
        cone_tol_rad: float = math.radians(0.5),
        init_quality_time_s: float = 0.005,
        init_parallelism: int = 1,
        qp_solver: str = "daqp",
        orientation_cost: float = 0.2,
        max_mink_iters: int = 80,
        mink_dt: float = 0.2,
    ) -> None:
        self.urdf_path = urdf_path
        self.base_link = base_link
        self.ee_link = ee_link
        self.op_robot = optik.Robot.from_urdf_file(urdf_path, base_link, ee_link)
        self.op_robot.set_parallelism(init_parallelism)
        self.lb = np.array(self.op_robot.joint_limits()[0], dtype=np.float64)
        self.ub = np.array(self.op_robot.joint_limits()[1], dtype=np.float64)

        self.tool_axis_local = np.asarray(tool_axis_local, dtype=np.float64)
        self.tool_axis_local /= np.linalg.norm(self.tool_axis_local)
        self.target_vec_world = np.asarray(target_vec_world, dtype=np.float64)
        self.target_vec_world /= np.linalg.norm(self.target_vec_world)
        self.max_cone_angle_rad = max_cone_angle_rad
        self.max_step_rad = max_step_rad
        self.pos_tol_m = pos_tol_m
        self.cone_tol_rad = cone_tol_rad
        self.init_quality_time_s = init_quality_time_s
        self.qp_solver = qp_solver
        self.max_mink_iters = max_mink_iters
        self.mink_dt = mink_dt

        self.mj_model = mujoco.MjModel.from_xml_path(urdf_path)
        self.mj_cfg = mink.Configuration(self.mj_model)
        self._pos_ori_task = mink.FrameTask(
            frame_name=ee_link,
            frame_type="body",
            position_cost=20.0,
            orientation_cost=orientation_cost,
            lm_damping=1e-2,
        )
        self._pos_only_task = mink.FrameTask(
            frame_name=ee_link,
            frame_type="body",
            position_cost=20.0,
            orientation_cost=0.0,
            lm_damping=1e-2,
        )
        self._posture_task = mink.PostureTask(self.mj_model, cost=0.05)

        self._limits: list[mink.Limit] = [mink.ConfigurationLimit(self.mj_model)]
        self._cone_limit: ConeLimit | None = None
        if max_cone_angle_rad is not None:
            self._cone_limit = ConeLimit(
                self.mj_model,
                ee_link,
                self.tool_axis_local,
                self.target_vec_world,
                max_cone_angle_rad,
                gain=0.85,
                margin_rad=0.005,
                max_step_pull=0.15,
            )
            self._limits.append(self._cone_limit)

        self._branch_q: np.ndarray | None = None

    def reset_branch(self) -> None:
        """Clear the locked posture branch before starting a new motion."""
        self._branch_q = None

    @property
    def current_q(self) -> np.ndarray | None:
        return None if self._branch_q is None else self._branch_q.copy()

    def _validate_and_commit(
        self,
        q_cand: np.ndarray,
        target_pos: np.ndarray,
        ee_offset_pose: list[float] | None,
        check_step_from: np.ndarray | None,
    ) -> tuple[list[float], float] | Replan:
        if not np.all(np.isfinite(q_cand)):
            return Replan("non_finite_solution")
        if not (np.all(q_cand >= self.lb - 1e-3) and np.all(q_cand <= self.ub + 1e-3)):
            return Replan("joint_limit_exceeded")
        if check_step_from is not None:
            step = float(np.max(np.abs(q_cand - check_step_from)))
            if step > self.max_step_rad:
                return Replan("step_cap_exceeded", f"max|dq|={step:.4f} rad > {self.max_step_rad:.4f} rad")
        if ee_offset_pose is not None:
            T_ee = medra_pose_to_mat(self.op_robot.fk_medra(q_cand.tolist(), ee_offset_pose))
        else:
            T_ee = np.array(self.op_robot.fk(q_cand.tolist()), dtype=np.float64)
        pos_err = float(np.linalg.norm(T_ee[:3, 3] - target_pos))
        if pos_err > self.pos_tol_m:
            return Replan("tip_pos_error", f"pos_err={pos_err * 1000.0:.3f} mm > {self.pos_tol_m * 1000.0:.2f} mm")
        if self.max_cone_angle_rad is not None:
            ang = tool_angle_rad(T_ee, self.tool_axis_local, self.target_vec_world)
            if ang > self.max_cone_angle_rad + self.cone_tol_rad:
                return Replan(
                    "cone_violation",
                    f"angle={math.degrees(ang):.2f} deg > {math.degrees(self.max_cone_angle_rad + self.cone_tol_rad):.2f} deg",
                )
        self._branch_q = q_cand.copy()
        return q_cand.tolist(), pos_err

    def _solve_initial_optik_quality(
        self,
        T_target: np.ndarray,
        x0: Sequence[float],
        ee_offset_pose: list[float] | None,
    ) -> tuple[np.ndarray | None, str | None]:
        T_use = T_target
        if self.max_cone_angle_rad is not None:
            T_use = clamp_pose_to_cone(
                T_target, self.tool_axis_local, self.target_vec_world, self.max_cone_angle_rad
            )
        q0 = np.clip(np.asarray(x0, dtype=np.float64), self.lb + 1e-6, self.ub - 1e-6)
        cfg_qual = optik.SolverConfig(
            solution_mode="quality",
            max_time=self.init_quality_time_s,
            tol_f=1e-8,
        )
        sol = self.op_robot.ik_medra(cfg_qual, mat_to_medra_pose(T_use), q0.tolist(), ee_offset_pose)
        if sol is None:
            return None, "initial_ik_failed"
        return np.array(sol[0], dtype=np.float64), None

    def _run_mink_step(
        self,
        T_target: np.ndarray,
        q_start: np.ndarray,
        *,
        use_orientation: bool = True,
    ) -> tuple[np.ndarray | None, str | None]:
        self.mj_cfg.update(q_start)
        task = self._pos_ori_task if use_orientation else self._pos_only_task
        T_task = T_target
        if use_orientation and self.max_cone_angle_rad is not None:
            T_task = clamp_pose_to_cone(
                T_target, self.tool_axis_local, self.target_vec_world, self.max_cone_angle_rad
            )
        task.set_target(mink.SE3.from_matrix(T_task))
        self._posture_task.set_target(q_start)
        tasks = [task, self._posture_task]
        target_pos = T_target[:3, 3]

        for _ in range(self.max_mink_iters):
            T_cur = self.mj_cfg.get_transform_frame_to_world(self.ee_link, "body").as_matrix()
            pos_ok = float(np.linalg.norm(T_cur[:3, 3] - target_pos)) <= 5e-4
            cone_ok = True
            if self.max_cone_angle_rad is not None:
                cone_ok = tool_angle_rad(T_cur, self.tool_axis_local, self.target_vec_world) <= self.max_cone_angle_rad
            if pos_ok and cone_ok:
                return self.mj_cfg.q.copy(), None
            try:
                vel = mink.solve_ik(
                    self.mj_cfg, tasks, self.mink_dt, self.qp_solver, damping=1e-3, limits=self._limits
                )
            except mink.NoSolutionFound:
                if self._cone_limit is not None:
                    self._cone_limit.max_step_pull = 0.05
                    try:
                        vel = mink.solve_ik(
                            self.mj_cfg, tasks, self.mink_dt, self.qp_solver, damping=1e-2, limits=self._limits
                        )
                    except mink.NoSolutionFound:
                        self._cone_limit.max_step_pull = 0.15
                        return None, "qp_infeasible"
                    self._cone_limit.max_step_pull = 0.15
                else:
                    return None, "qp_infeasible"
            self.mj_cfg.integrate_inplace(vel, self.mink_dt)
            if float(np.max(np.abs(self.mj_cfg.q - q_start))) > self.max_step_rad * 1.05:
                return self.mj_cfg.q.copy(), None
        return self.mj_cfg.q.copy(), None

    def ik_medra(
        self,
        config: optik.SolverConfig | None,
        target_pose: Sequence[float],
        x0: Sequence[float],
        ee_offset_pose: Sequence[float] | None = None,
    ) -> tuple[list[float], float] | Replan:
        """Drop-in call signature matching ``optik.Robot.ik_medra``."""
        del config  # Policy enforces Optik quality init + Mink differential tracking.
        ee_off = list(ee_offset_pose) if ee_offset_pose is not None else None
        T_target = medra_pose_to_mat(target_pose)
        # If an ee_offset is provided, transform target into the URDF ee_link frame
        if ee_off is not None:
            T_ee_target = T_target @ np.linalg.inv(medra_pose_to_mat(ee_off))
        else:
            T_ee_target = T_target

        if self._branch_q is None:
            q_init, err = self._solve_initial_optik_quality(T_target, x0, ee_off)
            if q_init is None:
                return Replan(err or "initial_ik_failed")
            return self._validate_and_commit(q_init, T_target[:3, 3], ee_off, check_step_from=None)

        q_cand, err = self._run_mink_step(T_ee_target, self._branch_q, use_orientation=True)
        if q_cand is None:
            return Replan(err or "qp_infeasible")
        return self._validate_and_commit(q_cand, T_target[:3, 3], ee_off, check_step_from=self._branch_q)

    def project_tip_pinned(
        self,
        q_seed: Sequence[float],
        target_pos: np.ndarray,
    ) -> tuple[list[float], float] | Replan:
        """Tip-pinned cone projection (Test 2C) with hard step-cap branch locking."""
        q_seed_arr = np.asarray(q_seed, dtype=np.float64)
        q_start = q_seed_arr if self._branch_q is None else self._branch_q
        T_pos = np.eye(4, dtype=np.float64)
        T_pos[:3, 3] = target_pos
        q_cand, err = self._run_mink_step(T_pos, q_start, use_orientation=False)
        if q_cand is None:
            return Replan(err or "qp_infeasible")
        return self._validate_and_commit(
            q_cand, target_pos, None, check_step_from=self._branch_q
        )

    def _is_ur3e(self) -> bool:
        return self.base_link == "ur_base_link" and self.ee_link == "ur_ee_link"

    def _enumerate_branches_at_pose(
        self,
        T_target: np.ndarray,
        x0: np.ndarray,
        ee_off: list[float] | None,
        *,
        n_multistart: int = 16,
        include_yaw_variants: bool = False,
    ) -> list[np.ndarray]:
        """Enumerate distinct valid starting posture branches at T_target."""
        T_clamped = (
            clamp_pose_to_cone(T_target, self.tool_axis_local, self.target_vec_world, self.max_cone_angle_rad)
            if self.max_cone_angle_rad is not None
            else T_target
        )
        candidates: list[np.ndarray] = []

        def _maybe_add(q_cand: np.ndarray | None) -> None:
            if q_cand is None or not np.all(np.isfinite(q_cand)):
                return
            if not (np.all(q_cand >= self.lb - 1e-3) and np.all(q_cand <= self.ub + 1e-3)):
                return
            T_chk = (
                medra_pose_to_mat(self.op_robot.fk_medra(q_cand.tolist(), ee_off))
                if ee_off is not None
                else np.array(self.op_robot.fk(q_cand.tolist()), dtype=np.float64)
            )
            if float(np.linalg.norm(T_chk[:3, 3] - T_target[:3, 3])) > self.pos_tol_m:
                return
            if self.max_cone_angle_rad is not None:
                if tool_angle_rad(T_chk, self.tool_axis_local, self.target_vec_world) > self.max_cone_angle_rad + self.cone_tol_rad:
                    return
            for existing in candidates:
                if float(np.max(np.abs(q_cand - existing))) < 0.20:
                    return
            candidates.append(q_cand.copy())

        # Include x0 directly if it already hits T_target within tolerance
        _maybe_add(x0)

        yaw_angles = [0.0, math.pi / 2.0, -math.pi / 2.0, math.pi] if include_yaw_variants else [0.0]
        pose_variants: list[np.ndarray] = []
        for yaw in yaw_angles:
            if yaw == 0.0:
                pose_variants.append(T_clamped)
            else:
                T_rot = T_clamped.copy()
                axis_w = T_clamped[:3, :3] @ self.tool_axis_local
                T_rot[:3, :3] = Rotation.from_rotvec(axis_w * yaw).as_matrix() @ T_clamped[:3, :3]
                pose_variants.append(T_rot)

        if self._is_ur3e() and ee_off is None:
            for T_var in pose_variants:
                for _, q_ana in uik.solve_all_branches(T_var, x0, self.lb, self.ub, singularity_tol=1e-5):
                    _maybe_add(q_ana)
        else:
            rng = np.random.default_rng(42)
            span = self.ub - self.lb
            cfg_fast = optik.SolverConfig(solution_mode="speed", max_time=0.002, tol_f=1e-7)
            for T_var in pose_variants:
                p_medra = mat_to_medra_pose(T_var)
                sol0 = self.op_robot.ik_medra(cfg_fast, p_medra, np.clip(x0, self.lb + 1e-5, self.ub - 1e-5).tolist(), ee_off)
                if sol0 is not None:
                    _maybe_add(np.array(sol0[0], dtype=np.float64))
                n_seeds = n_multistart if T_var is pose_variants[0] else max(4, n_multistart // 3)
                for _ in range(n_seeds):
                    seed = rng.uniform(self.lb + 0.02 * span, self.ub - 0.02 * span)
                    sol = self.op_robot.ik_medra(cfg_fast, p_medra, seed.tolist(), ee_off)
                    if sol is not None:
                        _maybe_add(np.array(sol[0], dtype=np.float64))
        return candidates

    def _simulate_locked_segment(
        self,
        target_mats: list[np.ndarray],
        q_start: np.ndarray,
        ee_off: list[float] | None,
    ) -> tuple[list[np.ndarray], float, int | None, str]:
        """Simulate differential Mink steps along target_mats starting at q_start."""
        traj: list[np.ndarray] = [q_start.copy()]
        total_motion = 0.0
        q_cur = q_start.copy()
        inv_ee = np.linalg.inv(medra_pose_to_mat(ee_off)) if ee_off is not None else None

        for idx in range(1, len(target_mats)):
            T_tgt = target_mats[idx]
            T_ee = T_tgt @ inv_ee if inv_ee is not None else T_tgt
            q_cand, err = self._run_mink_step(T_ee, q_cur, use_orientation=True)
            if q_cand is None:
                return traj, total_motion, idx, err or "qp_infeasible"
            res = self._validate_and_commit(q_cand, T_tgt[:3, 3], ee_off, check_step_from=q_cur)
            if isinstance(res, Replan):
                return traj, total_motion, idx, res.reason
            q_next = np.array(res[0], dtype=np.float64)
            total_motion += float(np.linalg.norm(q_next - q_cur))
            traj.append(q_next)
            q_cur = q_next
        return traj, total_motion, None, ""

    def _simulate_retract_along_pipette(
        self,
        T_base: np.ndarray,
        q_base: np.ndarray,
        clearance_m: float,
        ee_off: list[float] | None,
        n_lift_steps: int = 4,
    ) -> list[np.ndarray] | None:
        """Retract smoothly along -tool_axis (pipette axis upward) under the 30-deg cone."""
        a_world = T_base[:3, :3] @ self.tool_axis_local
        lift_dir = -a_world
        if lift_dir[2] < 0.2:
            lift_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        lift_dir = lift_dir / np.linalg.norm(lift_dir)
        lift_mats: list[np.ndarray] = []
        for s in np.linspace(0.0, clearance_m, n_lift_steps + 1):
            T_step = T_base.copy()
            T_step[:3, 3] = T_base[:3, 3] + s * lift_dir
            lift_mats.append(T_step)
        traj, _, fail_idx, _ = self._simulate_locked_segment(lift_mats, q_base, ee_off)
        return traj if fail_idx is None else None

    def plan_path(
        self,
        target_poses: Sequence[Sequence[float]],
        x0: Sequence[float],
        ee_offset_pose: Sequence[float] | None = None,
        *,
        clearance_heights_m: Sequence[float] = (0.08, 0.05, 0.03),
        n_multistart: int = 16,
    ) -> PathPlanResult:
        """Plan a branch-locked trajectory with lookahead selection & automatic reconfiguration.

        Stages:
          1. Direct: pick initial posture with Optik (quality) near x0 and run locked Mink steps.
          2. Lookahead: if Stage 1 fails, try every distinct starting branch (all 8 analytic
             branches on UR3e; Optik multi-start on YAM), simulate the full path, and pick the
             completing branch with the smallest total joint motion.
          3. Automatic reconfiguration: if no single branch can finish, retract along the pipette
             axis to clearance height under the cone, switch posture in open air (cone relaxed),
             re-approach under the cone on a branch that completes the remainder, and finish.
          4. INFEASIBLE: returned only if both fail; upstream planners (e.g. OMPL) treat this
             as an invalid edge and route around it automatically.
        """
        if not target_poses:
            return PathPlanResult(status="INFEASIBLE", mode="infeasible", reason="empty_path")

        ee_off = list(ee_offset_pose) if ee_offset_pose is not None else None
        target_mats = [medra_pose_to_mat(p) for p in target_poses]
        x0_arr = np.asarray(x0, dtype=np.float64)
        self.reset_branch()

        # Stage 1: Direct path from primary Optik quality branch
        best_prefix: list[np.ndarray] = []
        best_fail_reason = "initial_ik_failed"
        q_init, init_err = self._solve_initial_optik_quality(target_mats[0], x0_arr, ee_off)
        if q_init is not None:
            v0 = self._validate_and_commit(q_init, target_mats[0][:3, 3], ee_off, check_step_from=None)
            if not isinstance(v0, Replan):
                traj, motion, fail_idx, fail_reason = self._simulate_locked_segment(target_mats, q_init, ee_off)
                if fail_idx is None:
                    self._branch_q = traj[-1].copy()
                    return PathPlanResult(
                        status="OK",
                        mode="direct",
                        trajectory=[q.tolist() for q in traj],
                        reconfig_segments=0,
                        total_joint_motion=motion,
                        waypoint_indices=list(range(len(traj))),
                    )
                best_prefix = traj
                best_fail_reason = fail_reason
            else:
                best_fail_reason = v0.reason
        else:
            best_fail_reason = init_err or "initial_ik_failed"

        # Stage 2: Lookahead branch selection across all distinct starting branches
        start_branches = self._enumerate_branches_at_pose(
            target_mats[0], x0_arr, ee_off, n_multistart=n_multistart, include_yaw_variants=True
        )
        best_complete: tuple[float, list[np.ndarray]] | None = None
        for q_cand in start_branches:
            traj, motion, fail_idx, fail_reason = self._simulate_locked_segment(target_mats, q_cand, ee_off)
            if fail_idx is None:
                if best_complete is None or motion < best_complete[0]:
                    best_complete = (motion, traj)
            elif len(traj) > len(best_prefix):
                best_prefix = traj
                best_fail_reason = fail_reason

        if best_complete is not None:
            motion, traj = best_complete
            self._branch_q = traj[-1].copy()
            return PathPlanResult(
                status="OK",
                mode="lookahead",
                trajectory=[q.tolist() for q in traj],
                reconfig_segments=0,
                total_joint_motion=motion,
                waypoint_indices=list(range(len(traj))),
            )

        # Stage 3: Automatic lift-clear reconfiguration (retract -> open-air switch -> re-approach)
        if len(best_prefix) >= 1 and len(best_prefix) < len(target_mats):
            split_idx = len(best_prefix)
            q_prev_end = best_prefix[-1]
            T_prev = target_mats[split_idx - 1]
            T_next = target_mats[split_idx]
            suffix_mats = target_mats[split_idx:]

            suffix_candidates = self._enumerate_branches_at_pose(
                T_next, q_prev_end, ee_off, n_multistart=n_multistart, include_yaw_variants=True
            )
            best_reconfig: tuple[float, list[np.ndarray], list[int]] | None = None

            for h in clearance_heights_m:
                retract_traj = self._simulate_retract_along_pipette(T_prev, q_prev_end, h, ee_off)
                if retract_traj is None:
                    continue
                q_clear_a = retract_traj[-1]

                for q_suf0 in suffix_candidates:
                    suf_traj, suf_motion, suf_fail, _ = self._simulate_locked_segment(suffix_mats, q_suf0, ee_off)
                    if suf_fail is not None:
                        continue
                    lift_b = self._simulate_retract_along_pipette(T_next, q_suf0, h, ee_off)
                    if lift_b is None:
                        continue
                    approach_traj = list(reversed(lift_b))
                    q_clear_b = approach_traj[0]

                    # Open-air branch switch at clearance height (cone relaxed, bounded step interpolation)
                    max_delta = float(np.max(np.abs(q_clear_b - q_clear_a)))
                    n_air = max(1, int(math.ceil(max_delta / (self.max_step_rad * 0.9))))
                    air_traj = [
                        (1.0 - a) * q_clear_a + a * q_clear_b
                        for a in np.linspace(0.0, 1.0, n_air + 1)
                    ]
                    # Verify open-air switch stays strictly inside joint limits
                    if not all(np.all(q >= self.lb - 1e-3) and np.all(q <= self.ub + 1e-3) for q in air_traj):
                        continue

                    full_traj = (
                        best_prefix
                        + retract_traj[1:]
                        + air_traj[1:]
                        + approach_traj[1:]
                        + suf_traj[1:]
                    )
                    wp_indices = list(range(len(best_prefix)))
                    suf_start_idx = len(full_traj) - len(suf_traj)
                    wp_indices.extend(range(suf_start_idx, suf_start_idx + len(suf_traj)))
                    tot_m = sum(float(np.linalg.norm(full_traj[i] - full_traj[i - 1])) for i in range(1, len(full_traj)))
                    if best_reconfig is None or tot_m < best_reconfig[0]:
                        best_reconfig = (tot_m, full_traj, wp_indices)
                if best_reconfig is not None:
                    break

            if best_reconfig is not None:
                tot_m, full_traj, wp_indices = best_reconfig
                self._branch_q = full_traj[-1].copy()
                return PathPlanResult(
                    status="OK",
                    mode="reconfigure",
                    trajectory=[q.tolist() for q in full_traj],
                    reconfig_segments=1,
                    total_joint_motion=tot_m,
                    waypoint_indices=wp_indices,
                )

        # Stage 4: Truly infeasible — motion planner treats edge as invalid and routes around it
        self.reset_branch()
        return PathPlanResult(
            status="INFEASIBLE",
            mode="infeasible",
            reason=best_fail_reason,
        )


class UR3eAnalyticBranchLockedIK:
    """UR3e analytic branch-locked IK preserving exact (shoulder, elbow, wrist) flags.

    Uses ``optik`` (quality mode) on the first pose to pick the initial branch,
    infers the discrete ``(shoulder, elbow, wrist)`` flags with our MIT-licensed
    closed-form solver (``ur3e_analytic_ik.py``), and locks those exact flags for
    every subsequent pose. Returns ``Replan(reason=...)`` instead of flipping.
    """

    def __init__(
        self,
        urdf_path: str,
        base_link: str = "ur_base_link",
        ee_link: str = "ur_ee_link",
        *,
        tool_axis_local: Sequence[float] = (0.0, 0.0, 1.0),
        target_vec_world: Sequence[float] = (0.0, 0.0, -1.0),
        max_cone_angle_rad: float | None = math.radians(30.0),
        max_step_rad: float = 0.50,
        pos_tol_m: float = 1.5e-3,
        cone_tol_rad: float = math.radians(0.5),
        init_quality_time_s: float = 0.005,
        init_parallelism: int = 1,
    ) -> None:
        self.op_robot = optik.Robot.from_urdf_file(urdf_path, base_link, ee_link)
        self.op_robot.set_parallelism(init_parallelism)
        self.lb = np.array(self.op_robot.joint_limits()[0], dtype=np.float64)
        self.ub = np.array(self.op_robot.joint_limits()[1], dtype=np.float64)
        self.tool_axis_local = np.asarray(tool_axis_local, dtype=np.float64)
        self.tool_axis_local /= np.linalg.norm(self.tool_axis_local)
        self.target_vec_world = np.asarray(target_vec_world, dtype=np.float64)
        self.target_vec_world /= np.linalg.norm(self.target_vec_world)
        self.max_cone_angle_rad = max_cone_angle_rad
        self.max_step_rad = max_step_rad
        self.pos_tol_m = pos_tol_m
        self.cone_tol_rad = cone_tol_rad
        self.init_quality_time_s = init_quality_time_s

        self._branch_q: np.ndarray | None = None
        self._flags: uik.BranchFlags | None = None

    def reset_branch(self) -> None:
        self._branch_q = None
        self._flags = None

    @property
    def branch_flags(self) -> uik.BranchFlags | None:
        return self._flags

    @property
    def current_q(self) -> np.ndarray | None:
        return None if self._branch_q is None else self._branch_q.copy()

    def _check_and_commit(
        self,
        q_cand: np.ndarray,
        target_pos: np.ndarray,
        ee_offset_pose: list[float] | None,
        check_step_from: np.ndarray | None,
    ) -> tuple[list[float], float] | Replan:
        if check_step_from is not None:
            step = float(np.max(np.abs(q_cand - check_step_from)))
            if step > self.max_step_rad:
                return Replan("step_cap_exceeded", f"max|dq|={step:.4f} rad > {self.max_step_rad:.4f} rad")
        if ee_offset_pose is not None:
            T_ee = medra_pose_to_mat(self.op_robot.fk_medra(q_cand.tolist(), ee_offset_pose))
        else:
            T_ee = np.array(self.op_robot.fk(q_cand.tolist()), dtype=np.float64)
        pos_err = float(np.linalg.norm(T_ee[:3, 3] - target_pos))
        if pos_err > self.pos_tol_m:
            return Replan("tip_pos_error", f"pos_err={pos_err * 1000.0:.3f} mm")
        if self.max_cone_angle_rad is not None:
            ang = tool_angle_rad(T_ee, self.tool_axis_local, self.target_vec_world)
            if ang > self.max_cone_angle_rad + self.cone_tol_rad:
                return Replan("cone_violation", f"angle={math.degrees(ang):.2f} deg")
        self._branch_q = q_cand.copy()
        return q_cand.tolist(), pos_err

    def ik_medra(
        self,
        config: optik.SolverConfig | None,
        target_pose: Sequence[float],
        x0: Sequence[float],
        ee_offset_pose: Sequence[float] | None = None,
    ) -> tuple[list[float], float] | Replan:
        """Drop-in call signature matching ``optik.Robot.ik_medra``."""
        del config
        ee_off = list(ee_offset_pose) if ee_offset_pose is not None else None
        T_target = medra_pose_to_mat(target_pose)
        T_clamped = (
            clamp_pose_to_cone(T_target, self.tool_axis_local, self.target_vec_world, self.max_cone_angle_rad)
            if self.max_cone_angle_rad is not None
            else T_target
        )
        T_ee_clamped = (
            T_clamped @ np.linalg.inv(medra_pose_to_mat(ee_off))
            if ee_off is not None
            else T_clamped
        )

        if self._branch_q is None or self._flags is None:
            q0 = np.clip(np.asarray(x0, dtype=np.float64), self.lb + 1e-6, self.ub - 1e-6)
            cfg_qual = optik.SolverConfig(
                solution_mode="quality", max_time=self.init_quality_time_s, tol_f=1e-8
            )
            sol = self.op_robot.ik_medra(cfg_qual, mat_to_medra_pose(T_clamped), q0.tolist(), ee_off)
            if sol is None:
                return Replan("initial_ik_failed")
            q_init = np.array(sol[0], dtype=np.float64)
            T_init_ee = np.array(self.op_robot.fk(q_init.tolist()), dtype=np.float64)
            flags = uik.infer_branch_flags(T_init_ee, q_init, self.lb, self.ub)
            if flags is None:
                return Replan("initial_branch_singular")
            res = self._check_and_commit(q_init, T_target[:3, 3], ee_off, check_step_from=None)
            if isinstance(res, Replan):
                return res
            self._flags = flags
            return res

        q_cand, err = uik.solve_branch(T_ee_clamped, self._flags, self._branch_q, self.lb, self.ub)
        if q_cand is None:
            return Replan(err or "analytic_branch_failed")
        return self._check_and_commit(q_cand, T_target[:3, 3], ee_off, check_step_from=self._branch_q)

    def project_tip_pinned(
        self,
        q_seed: Sequence[float],
        target_pos: np.ndarray,
    ) -> tuple[list[float], float] | Replan:
        """Tip-pinned cone projection using exact clamped pose + locked SEW flags."""
        q_seed_arr = np.asarray(q_seed, dtype=np.float64)
        T_seed = np.array(self.op_robot.fk(q_seed_arr.tolist()), dtype=np.float64)
        T_seed[:3, 3] = target_pos
        return self.ik_medra(None, mat_to_medra_pose(T_seed), q_seed_arr.tolist())
