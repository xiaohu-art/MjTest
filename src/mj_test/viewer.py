"""Adapter that runs the simulated tracking env in the mjlab viewers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    import viser
    from mjlab.viewer.debug_visualizer import DebugVisualizer

    from mj_test.envs.sim_env import SimEnv


class _RewardTerms:
    """Weighted reward terms of the last step, in the form the viewer plots."""

    def __init__(self, env: SimEnv) -> None:
        self.env = env
        self.terms = {
            name: torch.zeros(env.num_envs, device=env.device) for name in env.rewards
        }

    def get_active_iterable_terms(
        self, env_idx: int
    ) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns ``(name, [value])`` pairs of the weighted reward terms of one env."""
        rewards = self.env.rewards
        return [
            (name, [float(self.terms[name][env_idx]) * term.weight])
            for name, term in rewards.items()
        ]

    def get_visualizable_terms(self) -> list[tuple[str, Any]]:
        """Returns no reward terms with debug visualizations."""
        return []


class _CommandManager:
    """The motion command, in the form of mjlab's command manager."""

    active_terms = ["motion"]

    def __init__(self, env: SimEnv) -> None:
        self.env = env

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        self.env.command.debug_vis(visualizer)

    def create_gui(
        self,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        self.env.command.create_gui(
            "motion", server, get_env_idx, on_change, request_action
        )

    def create_debug_vis_gui(
        self, server: viser.ViserServer, on_change: Callable[[], None] | None = None
    ) -> None:
        """Adds the checkbox that shows or hides the reference and the force."""
        command = self.env.command
        checkbox = server.gui.add_checkbox(
            "Motion", initial_value=command.debug_vis_enabled
        )

        @checkbox.on_update
        def _(_) -> None:
            command.debug_vis_enabled = checkbox.value
            if on_change is not None:
                on_change()

    def on_viewer_pause(self, paused: bool) -> None:
        self.env.command.on_viewer_pause(paused)

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        """Places envs on the scrubber frame and restarts their observation history."""
        if not self.env.command.apply_gui_reset(env_ids):
            return False
        self.env.reset_history(env_ids)
        return True


class ViewerEnv:
    """Exposes a simulated tracking env through the interface of the mjlab viewers."""

    def __init__(self, env: SimEnv) -> None:
        self.env = env
        self.cfg = SimpleNamespace(viewer=env.viewer_cfg)
        self.reward_manager = _RewardTerms(env)
        self.command_manager = _CommandManager(env)

    @property
    def unwrapped(self) -> ViewerEnv:
        return self

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def device(self) -> str:
        return self.env.device

    @property
    def sim(self):
        return self.env.sim

    @property
    def scene(self):
        return self.env.scene

    @property
    def step_dt(self) -> float:
        return self.env.dt

    def get_observations(self) -> TensorDict:
        return self.env.observations()

    def step(
        self, action: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Steps the env and keeps the reward terms that the viewer plots."""
        result = self.env.step(action)
        self.reward_manager.terms = result[4]["terms"]
        return result

    def reset(self, env_ids: torch.Tensor | None = None) -> tuple[TensorDict, dict]:
        return self.env.reset(env_ids)

    def update_visualizers(self, visualizer: DebugVisualizer) -> None:
        self.command_manager.debug_vis(visualizer)
