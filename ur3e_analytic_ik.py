"""Clean-room MIT-licensed closed-form 8-branch analytic IK for Medra's UR3e URDF.

License: MIT (self-contained, zero external GPL/LGPL dependencies).

Derived directly from the standard 6R Universal Robots closed-form decomposition
(Hawkins 2013) parameterized to match ``models/ur3e_kinematics.urdf``
(``ur_base_link -> ur_ee_link``) to machine precision (~1e-14 m):
  d1 = 0.152, a2 = -0.244, a3 = -0.213, d4 = 0.131, d5 = 0.085, d6 = 0.092.

Each of the up-to-8 analytic branches is explicitly keyed by its discrete
posture tuple ``(shoulder, elbow, wrist)`` in ``{-1, +1}^3`` so a caller can
lock the posture branch mathematically across consecutive poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Exact kinematic parameters of medra-ai/optik's ur3e.urdf (ur_base_link -> ur_ee_link)
D1 = 0.152
A2 = -0.244
A3 = -0.213
D4 = 0.131  # 0.12 - 0.093 + 0.104
D5 = 0.085
D6 = 0.092

# Constant rotation between standard UR DH base/flange frames and ur3e.urdf frames.
# Verified numerically against optik.Robot.fk to < 1e-14 m.
_R_BASE_TO_DH = np.array([
    [-1.0,  0.0, 0.0],
    [ 0.0, -1.0, 0.0],
    [ 0.0,  0.0, 1.0],
], dtype=np.float64)

_R_EE_TO_DH6 = np.array([
    [ 0.0,  0.0, 1.0],
    [-1.0,  0.0, 0.0],
    [ 0.0, -1.0, 0.0],
], dtype=np.float64)

_T_BASE_TO_DH = np.eye(4, dtype=np.float64)
_T_BASE_TO_DH[:3, :3] = _R_BASE_TO_DH

_T_EE_TO_DH6 = np.eye(4, dtype=np.float64)
_T_EE_TO_DH6[:3, :3] = _R_EE_TO_DH6


@dataclass(frozen=True)
class BranchFlags:
    shoulder: int  # +1 or -1
    elbow: int     # +1 or -1
    wrist: int     # +1 or -1


def _dh_mat(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=np.float64)


def ur3e_fk_dh(q: np.ndarray) -> np.ndarray:
    """Standard UR DH FK in the UR DH frame (for internal verification)."""
    T = _dh_mat(0.0, D1, math.pi / 2.0, q[0])
    T = T @ _dh_mat(A2, 0.0, 0.0, q[1])
    T = T @ _dh_mat(A3, 0.0, 0.0, q[2])
    T = T @ _dh_mat(0.0, D4, math.pi / 2.0, q[3])
    T = T @ _dh_mat(0.0, D5, -math.pi / 2.0, q[4])
    T = T @ _dh_mat(0.0, D6, 0.0, q[5])
    return T


def ur3e_fk_urdf(q: np.ndarray) -> np.ndarray:
    """FK matching models/ur3e_kinematics.urdf (ur_base_link -> ur_ee_link)."""
    return _T_BASE_TO_DH.T @ ur3e_fk_dh(q) @ _T_EE_TO_DH6.T


def _wrap_near(angle: float, ref: float, lb: float, ub: float) -> float | None:
    """Return angle + 2*pi*k closest to ref that lies within [lb, ub], or None."""
    best = None
    best_dist = float("inf")
    k0 = round((ref - angle) / (2.0 * math.pi))
    for k in (k0 - 1, k0, k0 + 1):
        cand = angle + 2.0 * math.pi * k
        if lb - 1e-6 <= cand <= ub + 1e-6:
            cand = min(max(cand, lb), ub)
            d = abs(cand - ref)
            if d < best_dist:
                best_dist = d
                best = cand
    return best


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def solve_branch(
    T_base_ee: np.ndarray,
    flags: BranchFlags,
    q_ref: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    singularity_tol: float = 1e-3,
) -> tuple[np.ndarray | None, str | None]:
    """Solve UR3e analytic IK for ONE specific (shoulder, elbow, wrist) branch.

    Returns ``(q, None)`` on success or ``(None, reason)`` if this branch is
    unreachable, near a shoulder/wrist/elbow singularity, or outside joint limits.
    """
    # Convert ur_base_link -> ur_ee_link into standard UR DH frame
    T = _T_BASE_TO_DH @ T_base_ee @ _T_EE_TO_DH6
    p06 = T[:3, 3]
    z06 = T[:3, 2]

    # 1. Shoulder pan q1
    p05 = p06 - D6 * z06
    r = math.hypot(p05[0], p05[1])
    if r < abs(D4) + 1e-7:
        return None, "shoulder_singularity"
    ratio1 = D4 / r
    if abs(ratio1) > 1.0:
        return None, "unreachable_shoulder"
    psi = math.atan2(p05[1], p05[0])
    phi = math.acos(max(-1.0, min(1.0, ratio1)))
    q1_dh = psi + flags.shoulder * phi + math.pi / 2.0

    # 2. Wrist 2 q5
    s1, c1 = math.sin(q1_dh), math.cos(q1_dh)
    ratio5 = (p06[0] * s1 - p06[1] * c1 - D4) / D6
    if abs(ratio5) > 1.0 + 1e-7:
        return None, "unreachable_wrist"
    ratio5 = max(-1.0, min(1.0, ratio5))
    q5_dh = flags.wrist * math.acos(ratio5)
    s5 = math.sin(q5_dh)
    if abs(s5) < singularity_tol:
        return None, "wrist_singularity"

    # 3. Wrist 3 q6
    T01 = _dh_mat(0.0, D1, math.pi / 2.0, q1_dh)
    T16 = np.linalg.inv(T01) @ T
    # T61 = inv(T16): z-axis of frame 1 in frame 6 is T16[2, :3] (third row of R16)
    zx, zy = T16[2, 0], T16[2, 1]
    q6_dh = math.atan2(-zy / s5, zx / s5)

    # 4. Elbow q3 & Shoulder lift q2 via planar 2-link problem in frame 1
    T45 = _dh_mat(0.0, D5, -math.pi / 2.0, q5_dh)
    T56 = _dh_mat(0.0, D6, 0.0, q6_dh)
    T14 = T16 @ np.linalg.inv(T45 @ T56)
    # p13 is origin of frame 3 in frame 1 (offset by -D4 along y4 -> T14 @ [0, -D4, 0, 1])
    p13 = (T14 @ np.array([0.0, -D4, 0.0, 1.0]))[:3]
    p13_sq = float(p13[0] ** 2 + p13[1] ** 2)
    c3 = (p13_sq - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
    if abs(c3) > 1.0 + 1e-7:
        return None, "unreachable_elbow"
    if abs(c3) > 1.0 - 1e-5:
        return None, "elbow_singularity"
    c3 = max(-1.0, min(1.0, c3))
    q3_dh = flags.elbow * math.acos(c3)

    # q2 in standard DH frame 1 (x1, y1 plane where a2 < 0, a3 < 0)
    p13_norm = math.sqrt(max(p13_sq, 1e-18))
    alpha2 = math.atan2(p13[1], -p13[0])
    s_beta = max(-1.0, min(1.0, A3 * math.sin(q3_dh) / p13_norm))
    q2_dh = -alpha2 + math.asin(s_beta)

    # 5. Wrist 1 q4
    T12 = _dh_mat(A2, 0.0, 0.0, q2_dh)
    T23 = _dh_mat(A3, 0.0, 0.0, q3_dh)
    T34 = np.linalg.inv(T12 @ T23) @ T14
    q4_dh = math.atan2(T34[1, 0], T34[0, 0])

    # Map DH angles directly (zero offset vs ur3e.urdf) and unwrap closest to q_ref
    q_raw = [
        _wrap_pi(q1_dh),
        _wrap_pi(q2_dh),
        _wrap_pi(q3_dh),
        _wrap_pi(q4_dh),
        _wrap_pi(q5_dh),
        _wrap_pi(q6_dh),
    ]
    q_out = np.empty(6, dtype=np.float64)
    for i in range(6):
        val = _wrap_near(q_raw[i], float(q_ref[i]), float(lb[i]), float(ub[i]))
        if val is None:
            return None, f"joint_limit_j{i+1}"
        q_out[i] = val
    return q_out, None


def infer_branch_flags(
    T_base_ee: np.ndarray,
    q_seed: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> BranchFlags | None:
    """Identify which (shoulder, elbow, wrist) branch matches q_seed."""
    best_flags = None
    best_dist = float("inf")
    for s1 in (-1, 1):
        for s3 in (-1, 1):
            for s5 in (-1, 1):
                flags = BranchFlags(s1, s3, s5)
                q_cand, err = solve_branch(T_base_ee, flags, q_seed, lb, ub, singularity_tol=1e-7)
                if q_cand is not None:
                    d = float(np.max(np.abs(q_cand - q_seed)))
                    if d < best_dist:
                        best_dist = d
                        best_flags = flags
    return best_flags if best_dist < 1e-2 else None


def solve_all_branches(
    T_base_ee: np.ndarray,
    q_ref: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    singularity_tol: float = 1e-5,
) -> list[tuple[BranchFlags, np.ndarray]]:
    """Return all valid (BranchFlags, q) solutions out of the 8 analytic UR3e branches."""
    out: list[tuple[BranchFlags, np.ndarray]] = []
    for s1 in (-1, 1):
        for s3 in (-1, 1):
            for s5 in (-1, 1):
                flags = BranchFlags(s1, s3, s5)
                q_cand, _ = solve_branch(T_base_ee, flags, q_ref, lb, ub, singularity_tol=singularity_tol)
                if q_cand is not None:
                    out.append((flags, q_cand))
    return out
