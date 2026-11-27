from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_inv,
    quat_mul,
    yaw_quat,
)

if TYPE_CHECKING:
    from mj_test.envs.env import Env

__all__ = [
    "base_ang_vel",
    "force_command",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
    "motion_body_error",
    "motion_global_goal_masks",
    "motion_global_goal_poses",
    "motion_global_goal_times",
    "motion_goal",
    "motion_local_goal_masks",
    "motion_local_goal_poses",
    "motion_local_goal_times",
    "motion_velocity_command",
    "motion_velocity_command_mask",
    "motion_style_masks",
    "motion_style_poses",
    "projected_gravity",
    "robot_local_state",
    "sim_ctx",
]


def projected_gravity(env: Env) -> torch.Tensor:
    """Gravity direction in the root frame, shape (B, 3)."""
    return env.robot.projected_gravity_b


def base_ang_vel(env: Env) -> torch.Tensor:
    """Root angular velocity in the root frame, shape (B, 3)."""
    return env.robot.root_link_ang_vel_b


def force_command(env: Env, scale: float) -> torch.Tensor:
    """Force that each force body must exert, in the heading frame, divided by the
    fixed ``scale`` (N), (B, 3 * K)."""
    return env.command.force_cmd.flatten(1) / scale


def joint_pos_rel(env: Env) -> torch.Tensor:
    """Joint positions as the encoders read them, relative to the default, (B, J)."""
    robot = env.robot
    return robot.joint_pos_biased - robot.default_joint_pos


def joint_vel_rel(env: Env) -> torch.Tensor:
    """Joint velocities, shape (B, J)."""
    return env.robot.joint_vel


def last_action(env: Env) -> torch.Tensor:
    """Raw action of the last step, shape (B, A)."""
    return env.action_term.action


def motion_goal(env: Env) -> torch.Tensor:
    """Goal window of the motion command, shape (B, goal_dim)."""
    return env.command.goal()


def motion_velocity_command(env: Env) -> torch.Tensor:
    cmd = env.command
    velocity = cmd.average_velocity()
    velocity = torch.cat([velocity, torch.zeros_like(velocity[:, :1])], dim=-1)
    heading = yaw_quat(env.robot.root_link_quat_w)
    velocity = quat_apply_inverse(heading, velocity)[:, :2]
    return torch.where(cmd.velocity_command_mask, velocity, torch.zeros_like(velocity))


def motion_velocity_command_mask(env: Env) -> torch.Tensor:
    return env.command.velocity_command_mask.float()


def motion_global_goal_poses(env: Env) -> torch.Tensor:
    """Global targets relative to the robot's current goal-stream bodies, (B, F * K * 12).
    """
    cmd = env.command
    stream = cmd.streams["global"]
    ref_pos, ref_quat = cmd.target_body_poses("global")
    ref_pos = ref_pos + env.env_origins[:, None, None]
    ids = cmd.goal_stream_body_ids
    pos = env.robot.body_link_pos_w[:, ids][:, None]
    quat = env.robot.body_link_quat_w[:, ids][:, None].expand_as(ref_quat)
    heading = _yaw(quat[:, :, :1]).expand_as(ref_quat)  # The current anchor's.
    rel_pos = quat_apply_inverse(heading, ref_pos - pos)
    rel_rot = _tan_norm(quat_mul(quat_conjugate(quat), ref_quat))

    masks = stream.body_masks
    xy, z = stream.anchor_translation_mask.unbind(-1)
    pos_mask = _with_anchor(
        masks[..., :1].expand_as(rel_pos), torch.stack([xy, xy, z], dim=-1)
    )
    target_heading = _yaw(ref_quat[:, :, 0])
    heading_rot = _tan_norm(quat_mul(quat_conjugate(heading[:, :, 0]), target_heading))
    full = stream.anchor_rotation_mask[..., :1]
    rel_rot = _with_anchor(rel_rot, torch.where(full, rel_rot[:, :, 0], heading_rot))
    poses = [rel_pos * pos_mask, torch.zeros_like(rel_pos), rel_rot * masks[..., 1:]]
    return torch.cat(poses, dim=-1).flatten(1)


def motion_global_goal_masks(env: Env) -> torch.Tensor:
    stream = env.command.streams["global"]
    masks = [
        stream.body_masks.flatten(2),
        stream.anchor_translation_mask,
        stream.anchor_rotation_mask,
    ]
    return torch.cat(masks, dim=-1).flatten(1).float()


def motion_global_goal_times(env: Env) -> torch.Tensor:
    """Seconds to each global target, (B, F)."""
    return env.command.goal_times("global")


def motion_local_goal_poses(env: Env) -> torch.Tensor:
    """Local targets relative to their own anchor, (B, F * K * 9).
    """
    cmd = env.command
    ref_pos, ref_quat = cmd.target_body_poses("local")
    return _local_poses(ref_pos, ref_quat, cmd.streams["local"].body_masks)


def motion_local_goal_masks(env: Env) -> torch.Tensor:
    return env.command.streams["local"].body_masks.flatten(1).float()


def motion_local_goal_times(env: Env) -> torch.Tensor:
    return env.command.goal_times("local")


def motion_style_poses(env: Env) -> torch.Tensor:
    """Untimed, unordered style samples, posed as the local targets,
    (B, S * K * 9)."""
    cmd = env.command
    ref_pos, ref_quat = cmd.style_body_poses()
    return _local_poses(ref_pos, ref_quat, cmd.style.body_masks)


def motion_style_masks(env: Env) -> torch.Tensor:
    """Per style sample the body masks, (B, S * 2K)."""
    return env.command.style.body_masks.flatten(1).float()


def _local_poses(
    pos: torch.Tensor, quat: torch.Tensor, masks: torch.Tensor
) -> torch.Tensor:
    """Poses (B, F, K, 3/4) relative to each frame's anchor, as Metatron's
    ``compute_local_pose_samples`` but with z relative to the anchor too: the
    position in the anchor's heading frame and the rotation without that heading
    as ``tan_norm``, masked by ``masks`` (B, F, K, 2), (B, F * K * 9)."""
    heading = _yaw(quat[:, :, :1]).expand_as(quat)  # Each frame anchor's.
    rel_pos = quat_apply_inverse(heading, pos - pos[:, :, :1])
    rel_rot = _tan_norm(quat_mul(quat_conjugate(heading), quat))
    poses = [rel_pos * masks[..., :1], rel_rot * masks[..., 1:]]
    return torch.cat(poses, dim=-1).flatten(1)


def _tan_norm(quat: torch.Tensor) -> torch.Tensor:
    """Metatron's ``quat_to_tan_norm``: the rotated x and z axes, (..., 6)."""
    matrix = matrix_from_quat(quat)
    return torch.cat([matrix[..., 0], matrix[..., 2]], dim=-1)


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    """``yaw_quat`` of any layout: it reshapes with ``view``."""
    return yaw_quat(quat.contiguous())


def _with_anchor(x: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """``x`` (B, F, K, ·) with its anchor slot replaced by ``anchor`` (B, F, ·)."""
    return torch.cat([anchor[:, :, None], x[:, :, 1:]], dim=2)


def motion_body_error(env: Env) -> torch.Tensor:
    """Pose errors of the command's goal bodies over the goal window.
    shape (B, num_goal_frames * K * 9).
    """
    cmd = env.command
    idx = cmd.goal_body_idx
    # The window caches are without env origins.
    ref_pos = cmd._body_pos_w[:, :, idx] + env.env_origins[:, None, None]
    ref_quat = cmd._body_quat_w[:, :, idx]
    pos, quat = cmd.robot_body_pos_w[:, idx], cmd.robot_body_quat_w[:, idx]
    root_quat = env.robot.root_link_quat_w[:, None, None].expand_as(ref_quat)
    pos_error = quat_apply_inverse(root_quat, ref_pos - pos[:, None])
    rot_error = quat_mul(quat_inv(quat)[:, None].expand_as(ref_quat), ref_quat)
    rot_error = matrix_from_quat(rot_error)[..., :2]
    num_envs = ref_pos.shape[0]
    return torch.cat(
        [pos_error.reshape(num_envs, -1), rot_error.reshape(num_envs, -1)], dim=-1
    )


def robot_local_state(env: Env) -> torch.Tensor:
    robot = env.robot
    height = robot.root_link_pos_w[:, 2:3] - env.env_origins[:, 2:3]
    return torch.cat(
        [
            height,
            robot.projected_gravity_b,
            robot.root_link_lin_vel_b,
            robot.root_link_ang_vel_b,
            robot.joint_pos,
            robot.joint_vel,
        ],
        dim=-1,
    )


def sim_ctx(env: Env) -> torch.Tensor:
    """Normalized sim context, shape (B, C)."""
    return env.sim_ctx
