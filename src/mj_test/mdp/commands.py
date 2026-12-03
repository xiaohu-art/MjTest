from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
    subtract_frame_transforms,
    yaw_quat,
)
from mjlab.utils.lab_api.string import resolve_matching_names_values
from omegaconf import DictConfig

from mj_test.utils.forward_kinematics import GenCoords, KinematicModel
from mj_test.utils.reset_sampler import ResetSampler

if TYPE_CHECKING:
    import viser
    from mjlab.viewer.debug_visualizer import DebugVisualizer

    from mj_test.envs.env import Env
    from mj_test.envs.sim_env import SimEnv

__all__ = ["MotionCommand", "MotionLibrary"]

_DESIRED_FRAME_COLORS = ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0))
_FORCE_COLOR = (1.0, 0.55, 0.0, 1.0)


class MotionLibrary:
    """Reference clips concatenated in the configured file order."""

    def __init__(
        self,
        motion_file: str | Sequence[str],
        kinematics: KinematicModel,
        device: str = "cpu",
    ) -> None:
        files = [motion_file] if isinstance(motion_file, str) else list(motion_file)
        if not files:
            raise ValueError("motion_file needs at least one NPZ file.")

        frame_counts: list[int] = []
        motion_ends: list[np.ndarray] = []
        self.motion_names: list[str] = []
        self.time_step_total = 0
        for path in files:
            with np.load(path) as data:
                fps = float(data["fps"])
                if frame_counts and fps != self.fps:
                    raise ValueError(f"{path} has fps={fps}, expected {self.fps}.")
                self.fps = fps
                ends = data["motion_ends"]
                frame_counts.append(int(ends[-1]))
                motion_ends.append(ends + self.time_step_total)
                self.motion_names.extend(data["motion_names"].tolist())
                self.time_step_total += frame_counts[-1]
        self.motion_ends = torch.from_numpy(np.concatenate(motion_ends)).to(device)

        num_joints = kinematics.default_joint_pos.shape[0]
        state_dim = 13 + 2 * num_joints
        states: torch.Tensor | None = None
        offset = 0
        for path, count in zip(files, frame_counts, strict=True):
            with np.load(path) as data:
                part = torch.from_numpy(data["states"])
            if part.shape != (count, state_dim):
                raise ValueError(
                    f"{path}: expected states shape {(count, state_dim)}, "
                    f"got {tuple(part.shape)}."
                )
            if states is None:
                states = torch.empty(
                    (self.time_step_total, state_dim), dtype=part.dtype, device=device
                )
            states[offset : offset + count].copy_(part)
            offset += count
            del part
        assert states is not None
        root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel = (
            states.split([3, 4, 3, 3, num_joints, num_joints], dim=-1)
        )
        self.gen = GenCoords(
            root_pos=root_pos,
            root_quat=root_quat,
            joint_pos=joint_pos,
            root_lin_vel=root_lin_vel,
            root_ang_vel=root_ang_vel,
            joint_vel=joint_vel,
            batch_size=[self.time_step_total],
        )
        self.kinematics = kinematics

    def body_state(
        self, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bodies = self.kinematics.bodies(self.gen[frames])
        return bodies.pos, bodies.quat, bodies.lin_vel, bodies.ang_vel

    def last_frame(self, frames: torch.Tensor) -> torch.Tensor:
        clip = torch.searchsorted(self.motion_ends, frames, right=True)
        return self.motion_ends[clip] - 1


class MotionCommand:
    def __init__(self, cfg: DictConfig, env: SimEnv) -> None:
        self.cfg = cfg
        self.env: Env = env
        self.entity = env.entity

        n = env.num_envs

        self.body_names = tuple(cfg.body_names)  # Anchor first.
        body_ids = self.entity.find_bodies(self.body_names, preserve_order=True)[0]
        self.body_ids = torch.tensor(body_ids, dtype=torch.long, device=env.device)
        self.anchor_id = body_ids[0]

        ids, names, max_magnitude = resolve_matching_names_values(
            dict(cfg.force.max_magnitude), self.entity.body_names
        )
        self.force_body_ids = ids
        self.force_body_names = tuple(names)
        self.force_max_magnitude = torch.tensor(
            [float(v) for v in max_magnitude], device=env.device
        )
        self.force_cmd = torch.zeros(n, len(self.force_body_ids), 3, device=env.device)

        self.force_level = 1.0

        kinematics = KinematicModel.from_entity(
            env.sim.mj_model, self.entity, self.body_names
        )
        self.motion = MotionLibrary(cfg.motion_file, kinematics, device=env.device)

        self.num_goal_frames = int(cfg.num_goal_frames)
        self.goal_frame_stride = int(cfg.goal_frame_stride)
        self.goal_offsets = (
            torch.arange(self.num_goal_frames, device=env.device)
            * self.goal_frame_stride
        )

        self.set_time_steps(torch.zeros(n, dtype=torch.long, device=env.device))

        self.sampler: ResetSampler | None = ResetSampler(
            cfg.sampler, self.motion, env.dt, n, env.max_step_reward, env.device
        )

        self.viz_mode = str(cfg.viz.mode)
        if self.viz_mode not in ("ghost", "frames"):
            raise ValueError(f"viz.mode must be ghost or frames, got {self.viz_mode}.")
        self.ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)
        self.force_length = float(cfg.viz.force_length)
        self.debug_vis_enabled = True
        self._ghost_model = None
        self._scrubber_handles: tuple[Any, ...] = ()

    def like(self, env: Env) -> MotionCommand:
        command = copy.copy(self)
        command.env = env
        command.sampler = None
        return command

    def set_time_steps(self, time_steps: torch.Tensor) -> None:
        self.time_steps = time_steps

        last = self.motion.last_frame(time_steps)
        self.goal_frames = torch.minimum(
            time_steps[:, None] + self.goal_offsets, last[:, None]
        )
        (
            self._body_pos_w,
            self._body_quat_w,
            self._body_lin_vel_w,
            self._body_ang_vel_w,
        ) = self.motion.body_state(self.goal_frames)

    # Reference at the current frames.

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.gen.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.gen.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, 0] + self.env.env_origins[:, None]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, 0]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, 0]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, 0]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, 0, 0] + self.env.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, 0, 0]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, 0, 0]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, 0, 0]

    @property
    def external_force_w(self) -> torch.Tensor:
        return heading_to_world(self.robot_anchor_quat_w, -self.force_cmd)

    @property
    def clip_end(self) -> torch.Tensor:
        return self.time_steps == self.motion.last_frame(self.time_steps)

    # Robot at the tracked bodies.

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.env.robot.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.env.robot.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.env.robot.body_link_pos_w[:, self.body_ids]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.env.robot.body_link_quat_w[:, self.body_ids]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.env.robot.body_link_lin_vel_w[:, self.body_ids]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.env.robot.body_link_ang_vel_w[:, self.body_ids]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.env.robot.body_link_pos_w[:, self.anchor_id]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.env.robot.body_link_quat_w[:, self.anchor_id]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.env.robot.body_link_lin_vel_w[:, self.anchor_id]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.env.robot.body_link_ang_vel_w[:, self.anchor_id]

    def goal(self) -> torch.Tensor:
        """The goal over ``num_goal_frames`` reference frames at stride
        ``goal_frame_stride``, clamped to the clip end.

        Returns:
            shape (B, num_goal_frames * (2 * J + 9)).
        """
        idx = self.goal_frames
        num_envs, num_frames = idx.shape
        ref = self.motion.gen[idx]
        robot = self.env.robot
        root_pos = robot.root_link_pos_w - self.env.env_origins
        root_quat = robot.root_link_quat_w
        rel_pos, rel_quat = subtract_frame_transforms(
            root_pos[:, None].expand(-1, num_frames, -1).reshape(-1, 3),
            root_quat[:, None].expand(-1, num_frames, -1).reshape(-1, 4),
            ref.root_pos.reshape(-1, 3),
            ref.root_quat.reshape(-1, 4),
        )
        rel_ori = matrix_from_quat(rel_quat)[..., :2]
        joints = torch.cat([ref.joint_pos, ref.joint_vel], dim=-1)
        return torch.cat(
            [
                joints.reshape(num_envs, -1),
                rel_pos.reshape(num_envs, -1),
                rel_ori.reshape(num_envs, -1),
            ],
            dim=-1,
        )

    def metrics(self) -> dict[str, torch.Tensor]:
        """Tracking errors of the current step, (B,) each, keyed by log name."""
        anchor_quat, robot_anchor_quat = self.anchor_quat_w, self.robot_anchor_quat_w
        errors = {
            "anchor_pos": torch.norm(
                self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
            ),
            "anchor_rot": quat_error_magnitude(anchor_quat, robot_anchor_quat),
            "anchor_lin_vel": torch.norm(
                self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
            ),
            "anchor_ang_vel": torch.norm(
                self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
            ),
            "body_pos": torch.norm(
                self.body_pos_w - self.robot_body_pos_w, dim=-1
            ).mean(-1),
            "body_rot": quat_error_magnitude(
                self.body_quat_w, self.robot_body_quat_w
            ).mean(-1),
            "body_lin_vel": torch.norm(
                self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
            ).mean(-1),
            "body_ang_vel": torch.norm(
                self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
            ).mean(-1),
            "joint_pos": torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1),
            "joint_vel": torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1),
        }
        return {f"Metrics/motion/error_{name}": v for name, v in errors.items()}

    def update_command(self) -> None:
        time_steps = self.time_steps
        if self.sampler is not None:
            env = cast("SimEnv", self.env)
            truncated = env.reset_time_outs
            clip_end = self.clip_end & truncated
            self.sampler.record(
                time_steps,
                env.reward_buf,
                env.reset_terminated & ~truncated,
                clip_end,
                truncated & ~clip_end,
            )
            self._write_external_force(None, env.robot.root_link_quat_w)
        self.set_time_steps(
            torch.minimum(time_steps + 1, self.motion.last_frame(time_steps))
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        assert self.sampler is not None, "Only the simulated env's command resets."
        frames = self.sampler.sample(len(env_ids))
        # Every env, so the forward kinematics keeps one batch size.
        self.set_time_steps(self.time_steps.index_copy(0, env_ids, frames + 1))
        ref = self.motion.gen[frames]

        root_pos = ref.root_pos + self.env.env_origins[env_ids]
        root_ori = ref.root_quat
        root_lin_vel = ref.root_lin_vel
        root_ang_vel = ref.root_ang_vel

        pose_range = self.cfg.pose_range or {}
        range_list = [
            pose_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.env.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.env.device
        )
        root_pos = root_pos + rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(
            rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
        )
        root_ori = quat_mul(orientations_delta, root_ori)

        velocity_range = self.cfg.velocity_range or {}
        range_list = [
            velocity_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.env.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.env.device
        )
        root_lin_vel = root_lin_vel + rand_samples[:, :3]
        root_ang_vel = root_ang_vel + rand_samples[:, 3:]

        joint_pos = ref.joint_pos
        joint_vel = ref.joint_vel
        joint_pos = joint_pos + sample_uniform(
            lower=self.cfg.joint_position_range[0],
            upper=self.cfg.joint_position_range[1],
            size=joint_pos.shape,
            device=joint_pos.device,
        )

        self._write_reference_state_to_sim(
            env_ids,
            root_pos,
            root_ori,
            root_lin_vel,
            root_ang_vel,
            joint_pos,
            joint_vel,
        )
        self.force_cmd = self.force_cmd.index_copy(
            0, env_ids, self._sample_force(len(env_ids))
        )
        self._write_external_force(env_ids, root_ori)

    def _sample_force(self, num: int) -> torch.Tensor:
        shape = (num, len(self.force_body_ids), 3)
        device = self.force_cmd.device
        direction = torch.randn(shape, device=device)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        high = self.force_level * self.force_max_magnitude[:, None]
        magnitude = sample_uniform(0.0, high, (*shape[:2], 1), device=device)
        return direction * magnitude

    def _write_external_force(
        self, env_ids: torch.Tensor | None, root_quat: torch.Tensor
    ) -> None:
        force_cmd = self.force_cmd if env_ids is None else self.force_cmd[env_ids]
        force_w = heading_to_world(root_quat, -force_cmd)
        self.entity.write_external_wrench_to_sim(
            force_w,
            torch.zeros_like(force_w),
            env_ids=env_ids,
            body_ids=self.force_body_ids,
        )

    def seek(self, env_ids: torch.Tensor, frame: int) -> None:
        self.set_time_steps(self.time_steps.index_fill(0, env_ids, frame))

    def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
        """Places envs exactly on the reference state of one frame, without the
        reset noise."""
        frames = torch.full_like(env_ids, frame)
        self.set_time_steps(self.time_steps.index_copy(0, env_ids, frames + 1))
        ref = self.motion.gen[frames]
        self._write_reference_state_to_sim(
            env_ids,
            ref.root_pos + self.env.env_origins[env_ids],
            ref.root_quat,
            ref.root_lin_vel,
            ref.root_ang_vel,
            ref.joint_pos,
            ref.joint_vel,
        )
        self._write_external_force(env_ids, ref.root_quat)

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        """Draws the reference and the force command of the shown envs."""
        env_indices = visualizer.get_env_indices(self.env.num_envs)
        if not self.debug_vis_enabled or not env_indices:
            return
        self.draw_forces(visualizer, env_indices)
        if self.viz_mode == "ghost":
            self.draw_ghost(visualizer, env_indices)
        else:
            self.draw_frames(visualizer, env_indices)

    def draw_ghost(
        self, visualizer: DebugVisualizer, env_indices: Sequence[int]
    ) -> None:
        """Draws the tracked reference frame as a ghost robot."""
        model = self.ghost_model()
        indexing = self.entity.indexing
        root_q = indexing.free_joint_q_adr.cpu().numpy()
        joint_q = indexing.joint_q_adr.cpu().numpy()
        ref = self.motion.gen[self.time_steps]
        root_pos = (ref.root_pos + self.env.env_origins).cpu().numpy()
        root_quat = ref.root_quat.cpu().numpy()
        joint_pos = ref.joint_pos.cpu().numpy()
        for i in env_indices:
            qpos = np.zeros(model.nq)
            qpos[root_q[0:3]] = root_pos[i]
            qpos[root_q[3:7]] = root_quat[i]
            qpos[joint_q] = joint_pos[i]
            visualizer.add_ghost_mesh(qpos, model=model, label=f"ghost_{i}")

    def draw_frames(
        self, visualizer: DebugVisualizer, env_indices: Sequence[int]
    ) -> None:
        """Draws the reference and robot frames of the tracked bodies."""
        ref_pos = self.body_pos_w.cpu().numpy()
        ref_rot = matrix_from_quat(self.body_quat_w).cpu().numpy()
        robot_pos = self.robot_body_pos_w.cpu().numpy()
        robot_rot = matrix_from_quat(self.robot_body_quat_w).cpu().numpy()
        for i in env_indices:
            for j, name in enumerate(self.body_names):
                visualizer.add_frame(
                    position=ref_pos[i, j],
                    rotation_matrix=ref_rot[i, j],
                    scale=0.08,
                    label=f"desired_{name}_{i}",
                    axis_colors=_DESIRED_FRAME_COLORS,
                )
                visualizer.add_frame(
                    position=robot_pos[i, j],
                    rotation_matrix=robot_rot[i, j],
                    scale=0.12,
                    label=f"current_{name}_{i}",
                )

    def draw_forces(
        self, visualizer: DebugVisualizer, env_indices: Sequence[int]
    ) -> None:
        """Draws each force body's commanded force as an arrow from its CoM."""
        start = self.env.robot.body_com_pos_w[:, self.force_body_ids].cpu().numpy()
        force = (-self.external_force_w).cpu().numpy()
        for i in env_indices:
            for j, name in enumerate(self.force_body_names):
                if np.linalg.norm(force[i, j]) < 1e-3:
                    continue
                visualizer.add_arrow(
                    start[i, j],
                    start[i, j] + self.force_length * force[i, j],
                    color=_FORCE_COLOR,
                    label=f"force_{name}_{i}",
                )

    def ghost_model(self) -> Any:
        """The MuJoCo model with hidden collision geoms, the rest in ``ghost_color``."""
        if self._ghost_model is None:
            model = copy.deepcopy(cast("SimEnv", self.env).sim.mj_model)
            for gi in range(model.ngeom):
                if model.geom_contype[gi] != 0 or model.geom_conaffinity[gi] != 0:
                    model.geom_rgba[gi, 3] = 0
                else:
                    model.geom_rgba[gi] = self.ghost_color
            self._ghost_model = model
        return self._ghost_model

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        """Creates the motion frame scrubber in the Viser viewer."""
        max_frame = int(self.motion.time_step_total) - 1
        with server.gui.add_folder(name.capitalize()):
            scrubber = server.gui.add_slider(
                "Frame", min=0, max=max_frame, step=1, initial_value=0
            )

            @scrubber.on_update
            def _(_) -> None:
                env_ids = torch.tensor([get_env_idx()], device=self.time_steps.device)
                self.seek(env_ids, int(scrubber.value))
                if on_change is not None:
                    on_change()

            all_envs = server.gui.add_checkbox("All envs", initial_value=True)
            start = server.gui.add_button("Start Here")

            @start.on_click
            def _(_) -> None:
                if request_action is not None:
                    request_action(
                        "CUSTOM", {"type": "gui_reset", "all_envs": all_envs.value}
                    )

        self._scrubber_handles = (scrubber, all_envs, start)
        self.on_viewer_pause(False)

    def on_viewer_pause(self, paused: bool) -> None:
        """Enables the scrubber while the viewer is paused."""
        for handle in self._scrubber_handles:
            handle.disabled = not paused

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        """Places envs on the reference state of the scrubber frame."""
        if not self._scrubber_handles:
            return False
        self.reset_to_frame(env_ids, int(self._scrubber_handles[0].value))
        cast("SimEnv", self.env).sim.forward()
        return True

    def log(self) -> dict[str, float]:
        return {} if self.sampler is None else self.sampler.log()

    def _write_reference_state_to_sim(
        self,
        env_ids: torch.Tensor,
        root_pos: torch.Tensor,
        root_ori: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> None:
        """Clip joint positions and write root + joint state to sim."""
        soft_limits = self.entity.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])
        self.entity.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.entity.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.entity.reset(env_ids=env_ids)


def heading_to_world(root_quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotates heading-frame vectors (B, K, 3) into the world frame by the yaw of
    ``root_quat`` (B, 4)."""
    heading = yaw_quat(root_quat)[:, None].expand(-1, vec.shape[1], -1)
    return quat_apply(heading, vec)
