"""Custom Mink inequality limit for a tool-axis levelness cone constraint.

Enforces that a tool-frame unit axis ``a_local`` stays within ``max_angle_rad``
of a world-frame unit direction ``target_vec_world`` (e.g., an 8-channel pipette
held within 30 deg of vertical):

    a(q) . b >= cos(max_angle_rad)

Because d(a . b) / dq = (a x b)^T J_omega_world, the exact first-order
inequality constraint in Mink's tangent-space displacement variable delta_q is:

    G delta_q <= h
    G = -(a x b)^T J_omega_world
    h = max(gain * (a . b - cos(max_angle_rad - margin_rad)), -max_step_pull)

When the current configuration violates the cone (a . b < cos_thresh), h < 0
pulls the tool axis smoothly back inside the cone without random sampling or
IK branch switches.
"""

from __future__ import annotations

import math

import mink
import mujoco
import numpy as np


class ConeLimit(mink.Limit):
    """Exact first-order QP inequality limit for a tool-axis cone constraint."""

    def __init__(
        self,
        model: mujoco.MjModel,
        frame_name: str,
        tool_axis_local: np.ndarray,
        target_vec_world: np.ndarray,
        max_angle_rad: float,
        frame_type: str = "body",
        gain: float = 0.85,
        margin_rad: float = 0.005,
        max_step_pull: float = 0.15,
    ) -> None:
        self.model = model
        self.frame_name = frame_name
        self.frame_type = frame_type
        self.tool_axis_local = np.asarray(tool_axis_local, dtype=np.float64)
        self.tool_axis_local /= np.linalg.norm(self.tool_axis_local)
        self.target_vec_world = np.asarray(target_vec_world, dtype=np.float64)
        self.target_vec_world /= np.linalg.norm(self.target_vec_world)
        self.cos_thresh = math.cos(max_angle_rad - margin_rad)
        self.gain = gain
        self.max_step_pull = max_step_pull

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.limits.Constraint:
        del dt  # Mink's QP variable is joint displacement delta_q.
        T = configuration.get_transform_frame_to_world(
            self.frame_name, self.frame_type
        ).as_matrix()
        R = T[:3, :3]
        a_world = R @ self.tool_axis_local
        b = self.target_vec_world
        dot = float(np.clip(np.dot(a_world, b), -1.0, 1.0))

        # get_frame_jacobian returns 6 x nv in the local frame ([v_local; w_local]).
        J_local = configuration.get_frame_jacobian(self.frame_name, self.frame_type)
        J_omega_world = R @ J_local[3:, :]
        cross = np.cross(a_world, b)

        G = -(cross @ J_omega_world).reshape(1, -1)
        h_val = max(self.gain * (dot - self.cos_thresh), -self.max_step_pull)
        h = np.array([h_val], dtype=np.float64)
        return mink.limits.Constraint(G=G, h=h)
