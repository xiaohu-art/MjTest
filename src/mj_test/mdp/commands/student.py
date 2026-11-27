"""Motion command of the student: the reference plus the goals shown to it."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig

from mj_test.mdp.commands.teacher import MotionCommand
from mj_test.utils.forward_kinematics import KinematicModel

if TYPE_CHECKING:
    from mj_test.envs.env import Env
    from mj_test.envs.sim_env import SimEnv

__all__ = ["StudentCommand", "TargetStream"]

DENSE, INTERMEDIATE, SPARSE = range(3)
PROFILE_GAP_LOWER = (0.0, 0.25, 0.65)
PROFILE_GAP_UPPER = (0.25, 0.65, 1.0)
POSITION, ROTATION = 0, 1
ANCHOR = 0


@dataclass
class TargetStream:
    """Timed targets; they stay fixed until the first is reached, then all move on.

    Attributes:
        probability: Probability that an episode shows this stream.
        offsets: Target offsets from the rebase frame, (B, F).
        frames: Target frames, (B, F).
        body_masks: Position and rotation visibility per body, (B, F, K, 2).
        anchor_translation_mask: Anchor [XY, Z] visibility, global only, (B, F, 2).
        anchor_rotation_mask: Anchor [full, heading] visibility, global only, (B, F, 2).
    """

    probability: float
    offsets: torch.Tensor
    frames: torch.Tensor
    body_masks: torch.Tensor
    anchor_translation_mask: torch.Tensor
    anchor_rotation_mask: torch.Tensor

    @classmethod
    def zeros(
        cls,
        probability: float,
        num_envs: int,
        num_frames: int,
        num_bodies: int,
        device: str,
    ) -> TargetStream:
        """A stream with every target hidden, until a reset samples it."""

        def zeros(*shape: int, dtype: torch.dtype = torch.bool) -> torch.Tensor:
            return torch.zeros(num_envs, num_frames, *shape, dtype=dtype, device=device)

        return cls(
            probability,
            offsets=zeros(dtype=torch.long),
            frames=zeros(dtype=torch.long),
            body_masks=zeros(num_bodies, 2),
            anchor_translation_mask=zeros(2),
            anchor_rotation_mask=zeros(2),
        )

    def write_plan(
        self, env_ids: torch.Tensor, offsets: torch.Tensor, body_masks: torch.Tensor
    ) -> None:
        """Stores the reset envs' offsets (E, F) and body masks (E, F, K, 2)."""
        self.offsets = self.offsets.index_copy(0, env_ids, offsets)
        self.body_masks = self.body_masks.index_copy(0, env_ids, body_masks)

    def write_anchor_masks(
        self, env_ids: torch.Tensor, translation: torch.Tensor, rotation: torch.Tensor
    ) -> None:
        """Stores the reset envs' anchor sub-masks, (E, F, 2) each."""
        self.anchor_translation_mask = self.anchor_translation_mask.index_copy(
            0, env_ids, translation
        )
        self.anchor_rotation_mask = self.anchor_rotation_mask.index_copy(
            0, env_ids, rotation
        )

    def rebase(self, envs: torch.Tensor, now: torch.Tensor, last: torch.Tensor) -> None:
        """Moves the targets of ``envs`` to ``offsets`` after ``now``."""
        frames = torch.minimum(now[:, None] + self.offsets, last[:, None])
        self.frames = torch.where(envs[:, None], frames, self.frames)

    def due(self, now: torch.Tensor) -> torch.Tensor:
        """Whether each env's first target is reached, (B,)."""
        return now >= self.frames[:, 0]


@dataclass
class StylePlan:
    """Style samples, read every step at ``offsets`` after now.

    Attributes:
        offsets: Sample offsets from now, (B, S).
        body_masks: Position and rotation visibility per body, (B, S, K, 2).
    """

    offsets: torch.Tensor
    body_masks: torch.Tensor

    @classmethod
    def zeros(
        cls, num_envs: int, num_frames: int, num_bodies: int, device: str
    ) -> StylePlan:
        """A plan with every sample hidden, until a reset samples it."""
        shape = (num_envs, num_frames)
        return cls(
            torch.zeros(shape, dtype=torch.long, device=device),
            torch.zeros(*shape, num_bodies, 2, dtype=torch.bool, device=device),
        )

    def write(
        self, env_ids: torch.Tensor, offsets: torch.Tensor, body_masks: torch.Tensor
    ) -> None:
        """Stores the reset envs' offsets (E, S) and body masks (E, S, K, 2)."""
        self.offsets = self.offsets.index_copy(0, env_ids, offsets)
        self.body_masks = self.body_masks.index_copy(0, env_ids, body_masks)


class StudentCommand(MotionCommand):
    """``MotionCommand`` plus the goals shown to the student."""

    def __init__(self, cfg: DictConfig, env: SimEnv) -> None:
        super().__init__(cfg, env)
        device = env.device
        streams = cfg.goal_streams
        self.velocity_horizon = round(cfg.velocity_horizon_s / env.dt)
        self.velocity_probability = float(cfg.velocity_probability)
        self.num_goal_stream_frames = int(streams.num_frames)
        self.profile_probabilities = torch.tensor(
            list(streams.profile_probabilities), device=device
        )
        self.gap_s = tuple(float(v) for v in streams.gap_s)
        self.visible_frame_probability = float(streams.visible_frame_probability)
        style = cfg.style
        self.num_style_frames = int(style.num_frames)
        self.style_window_s = float(style.window_s)
        self.style_near_time_bias_power = float(style.near_time_bias_power)
        self.style_count_probabilities = torch.tensor(
            list(style.visible_frame_count_probabilities), device=device
        )
        if len(self.style_count_probabilities) != self.num_style_frames + 1:
            raise ValueError(
                "style needs a probability for each count 0 to num_frames."
            )

        self.goal_stream_body_names = tuple(streams.body_names)
        body_ids = self.entity.find_bodies(
            self.goal_stream_body_names, preserve_order=True
        )[0]
        self.goal_stream_body_ids = torch.tensor(body_ids, device=device)
        self.goal_stream_kinematics = KinematicModel.from_entity(
            env.sim.mj_model, self.entity, self.goal_stream_body_names
        )

        shape =(env.num_envs, self.num_goal_stream_frames, len(body_ids), device)
        self.streams = {
            "global": TargetStream.zeros(float(streams.global_probability), *shape),
            "local": TargetStream.zeros(float(streams.local_probability), *shape),
        }
        self.style = StylePlan.zeros(
            env.num_envs, self.num_style_frames, len(body_ids), device
        )
        self.velocity_command_mask = torch.zeros(
            env.num_envs, 1, dtype=torch.bool, device=device
        )

    def like(self, env: Env) -> StudentCommand:
        command = super().like(env)
        command.streams = {name: copy.copy(s) for name, s in self.streams.items()}
        command.style = copy.copy(self.style)
        return command

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        self.reset_episode_goals(env_ids)

    def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
        super().reset_to_frame(env_ids, frame)
        self.reset_episode_goals(env_ids)

    def reset_episode_goals(self, env_ids: torch.Tensor) -> None:
        """Samples the streams, style and velocity mask of new episodes."""
        self.reset_stream("global", env_ids)
        self.reset_stream("local", env_ids)
        self.style.write(env_ids, *self.sample_style_plan(len(env_ids)))
        shown = torch.rand(len(env_ids), 1, device=env_ids.device)
        self.velocity_command_mask = self.velocity_command_mask.index_copy(
            0, env_ids, shown < self.velocity_probability
        )

    def reset_stream(self, name: str, env_ids: torch.Tensor) -> None:
        """Samples stream ``name`` of new episodes and places its targets."""
        stream = self.streams[name]
        offsets, body_masks, profiles = self.sample_target_plan(
            len(env_ids), stream.probability
        )
        stream.write_plan(env_ids, offsets, body_masks)
        if name == "global":
            translation, rotation = self.sample_anchor_masks(body_masks, profiles)
            stream.write_anchor_masks(env_ids, translation, rotation)
        now = self.time_steps
        envs = torch.zeros_like(now, dtype=torch.bool).index_fill_(0, env_ids, True)
        stream.rebase(envs, now, self.motion.last_frame(now))

    def update_command(self) -> None:
        """Advances one frame and moves the streams that are due."""
        super().update_command()
        now = self.time_steps
        last = self.motion.last_frame(now)
        for stream in self.streams.values():
            stream.rebase(stream.due(now), now, last)

    def seek(self, env_ids: torch.Tensor, frame: int) -> None:
        """Jumps ``env_ids`` to ``frame`` without a reset, targets included."""
        super().seek(env_ids, frame)
        now = self.time_steps
        envs = torch.zeros_like(now, dtype=torch.bool).index_fill_(0, env_ids, True)
        last = self.motion.last_frame(now)
        for stream in self.streams.values():
            stream.rebase(envs, now, last)

    def average_velocity(self) -> torch.Tensor:
        """Reference root XY velocity over the next ``velocity_horizon_s``, (B, 2)."""
        now = self.time_steps
        future = torch.minimum(now + self.velocity_horizon, self.motion.last_frame(now))
        root_pos = self.motion.gen.root_pos
        displacement = (root_pos[future] - root_pos[now])[:, :2]
        frames = (future - now)[:, None]
        return displacement * self.motion.fps / frames.clamp_min(1)

    def reference_body_poses(
        self, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Body positions (B, F, K, 3), without env origins, and quaternions."""
        ref = self.goal_stream_kinematics.bodies(self.motion.gen[frames])
        return ref.pos, ref.quat

    def target_body_poses(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """``reference_body_poses`` at the targets of stream ``name``."""
        return self.reference_body_poses(self.streams[name].frames)

    def style_body_poses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``reference_body_poses`` at the style offsets after now."""
        now = self.time_steps
        last = self.motion.last_frame(now)
        frames = torch.minimum(now[:, None] + self.style.offsets, last[:, None])
        return self.reference_body_poses(frames)

    def goal_times(self, name: str) -> torch.Tensor:
        """Seconds from now to each target of stream ``name``, (B, F)."""
        return (self.streams[name].frames - self.time_steps[:, None]) * self.env.dt

    def sample_target_plan(
        self, num: int, probability: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns offsets (N, F), body masks (N, F, K, 2) and profiles (N,)."""
        device, dt = self.profile_probabilities.device, self.env.dt
        num_frames = self.num_goal_stream_frames
        profiles = torch.multinomial(self.profile_probabilities, num, replacement=True)
        dense, sparse = profiles == DENSE, profiles == SPARSE
        lo, hi = self.gap_s
        gap_min = (
            lo + (hi - lo) * torch.tensor(PROFILE_GAP_LOWER, device=device)[profiles]
        )
        gap_max = (
            lo + (hi - lo) * torch.tensor(PROFILE_GAP_UPPER, device=device)[profiles]
        )
        gap = gap_min + torch.rand(num, device=device) * (gap_max - gap_min)
        steps = torch.arange(1, num_frames + 1, device=device)
        offsets = (gap.clamp_min(dt)[:, None] * steps / dt).round().long()
        body_masks = self.sample_body_masks(profiles)

        visible = (
            torch.rand(num, num_frames, device=device) < self.visible_frame_probability
        )
        visible[dense] = True
        visible[sparse] = False
        visible[sparse, torch.randint(num_frames, (num,), device=device)[sparse]] = True
        body_masks = body_masks[:, None] & visible[..., None, None]

        if probability == 0:
            body_masks = torch.zeros_like(body_masks)
        elif probability < 1:
            enabled = torch.rand(num, device=device) < probability
            body_masks = body_masks & enabled[:, None, None, None]
        return offsets, body_masks, profiles

    def sample_body_masks(self, profiles: torch.Tensor) -> torch.Tensor:
        """Returns the position and rotation visibility per body, (N, K, 2)."""
        num, num_bodies = len(profiles), len(self.goal_stream_body_ids)
        device = profiles.device
        dense = profiles == DENSE
        count = (torch.rand(num, device=device) * (num_bodies - 1) + 1).round().long()
        count[dense] = num_bodies
        count[profiles == SPARSE] = 1
        kind = torch.randint(3, (num, num_bodies), device=device)
        shows_position, shows_rotation = kind <= 1, kind >= 1
        ranks = torch.rand(num, num_bodies, device=device).argsort(1).argsort(1)
        shown = ranks < count[:, None]
        masks = torch.stack([shows_position, shows_rotation], -1) & shown[..., None]
        masks[dense] = True
        return masks

    def sample_anchor_masks(
        self, body_masks: torch.Tensor, profiles: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the anchor's [XY, Z] and [full, heading] masks, (N, F, 2) each."""
        num, device = len(profiles), profiles.device
        translation_mode = torch.randint(3, (num,), device=device)
        shows_xy, shows_z = translation_mode != 1, translation_mode != 0
        translation = torch.stack([shows_xy, shows_z], -1)
        rotation_mode = torch.randint(2, (num,), device=device)
        shows_full, shows_heading = rotation_mode == 0, rotation_mode == 1
        rotation = torch.stack([shows_full, shows_heading], -1)
        dense = profiles == DENSE
        translation[dense] = True
        rotation[dense, 0] = True
        rotation[dense, 1] = False

        anchor_position_visible = body_masks[:, :, ANCHOR, POSITION, None]
        anchor_rotation_visible = body_masks[:, :, ANCHOR, ROTATION, None]
        return (
            translation[:, None] & anchor_position_visible,
            rotation[:, None] & anchor_rotation_visible,
        )

    def sample_style_plan(self, num: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns offsets (N, S) and body masks (N, S, K, 2)."""
        device, dt = self.profile_probabilities.device, self.env.dt
        num_frames = self.num_style_frames
        lookahead = torch.rand(num, num_frames, device=device)
        lookahead = lookahead.pow(self.style_near_time_bias_power) * self.style_window_s
        offsets = (lookahead / dt).round().long()
        counts = torch.multinomial(
            self.style_count_probabilities, num, replacement=True
        )
        ranks =torch.rand(num, num_frames, device=device).argsort(-1).argsort(-1)
        visible = ranks < counts[:, None]
        profiles = torch.multinomial(self.profile_probabilities, num, replacement=True)
        body_masks = self.sample_body_masks(profiles)
        return offsets, body_masks[:, None] & visible[..., None, None]
