"""DAgger distillation of the tracking teacher into the student, in the simulator."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from mj_test.envs.sim_env import SimEnv
from mj_test.policy.student.learner import StudentLearner, kl_coefficient
from mj_test.policy.student.networks import Student
from mj_test.runner.teacher import Runner

STUDENT_GROUPS = ("proprio", "goal", "masked_goal")


class ProprioHistory:

    def __init__(
        self, lags: tuple[int, ...], num_envs: int, dim: int, device: str
    ) -> None:
        self.index = torch.tensor(lags, device=device) - 1
        self.buffer = torch.zeros(num_envs, max(lags), dim, device=device)

    def get(self) -> torch.Tensor:
        return self.buffer[:, self.index]

    def push(self, proprio: torch.Tensor) -> None:
        self.buffer = torch.cat([proprio[:, None], self.buffer[:, :-1]], dim=1)

    def reset(self, fresh: torch.Tensor, proprio: torch.Tensor) -> None:
        self.buffer = torch.where(
            fresh[:, None, None], proprio[:, None].expand_as(self.buffer), self.buffer
        )


class StudentRunner(Runner):
    """The teacher's ``Runner``, whose actor is the frozen teacher, plus a student.
    """

    def __init__(
        self,
        env: SimEnv,
        cfg: DictConfig,
        teacher: Path | None = None,
        log_dir: Path | None = None,
    ) -> None:
        super().__init__(env, cfg, log_dir)
        student = cfg.student
        self.student = Student(
            env.action_term.dim,
            student.latent_dim,
            student.condition_dim,
            tuple(student.prior_dims),
            tuple(student.head_dims),
            tuple(student.posterior_dims),
            tuple(student.decoder_dims),
        ).to(self.device)
        self.history = ProprioHistory(
            tuple(student.history),
            env.num_envs,
            self.obs["proprio"].shape[-1],
            self.device,
        )
        self.noise = torch.zeros(env.num_envs, student.latent_dim, device=self.device)
        self.use_teacher = torch.zeros(
            env.num_envs, dtype=torch.bool, device=self.device
        )
        
        example = self.obs.select(*STUDENT_GROUPS)
        example["proprio_history"] = self.history.get()
        example["latent_noise"] = self.noise
        with torch.no_grad():
            self.student.distill(example)

        self.student_learner = StudentLearner(self.student, cfg.distill)

        self.teacher_path = teacher
        if teacher is not None:
            super().load(teacher, networks_only=True)
        self.actor.eval().requires_grad_(False)  # The teacher.

    def run(self) -> None:
        """Runs ``max_iterations`` iterations of collection and updates."""
        if self.log_dir is None or self.teacher_path is None:
            raise ValueError("StudentRunner.run needs a log_dir and a teacher.")
        cfg = self.cfg
        writer = SummaryWriter(self.log_dir)
        losses: dict[str, torch.Tensor] = {}
        timer = {"collect": 0.0, "learn": 0.0}
        first = self.iteration
        last = first + cfg.max_iterations
        run_start = self._now()
        for it in range(first, last):
            start = self._now()
            rollout = self.collect()
            timer["collect"] += self._now() - start
            start = self._now()
            losses = self.learn(rollout, kl_coefficient(cfg.distill.kl, it))
            timer["learn"] += self._now() - start
            self.iteration = it + 1
            if self.iteration % cfg.log_interval == 0:
                elapsed = self._now() - run_start
                self._log(writer, first, last, elapsed, losses, timer)
                timer = dict.fromkeys(timer, 0.0)
            if self.iteration % cfg.save_interval == 0:
                self.save()
        self.save()
        writer.close()

    @torch.no_grad()
    def collect(self) -> TensorDict:
        env = self.env
        teacher_share = self.cfg.distill.teacher_probability
        steps = []
        for _ in range(self.cfg.distill.num_steps):
            obs = self.obs
            fresh = self._start_episodes(obs)
            use_teacher = torch.rand_like(fresh, dtype=torch.float) < teacher_share
            self.use_teacher = torch.where(fresh, use_teacher, self.use_teacher)

            step = obs.select(*STUDENT_GROUPS)
            step["proprio_history"] = self.history.get()
            step["latent_noise"] = self.noise

            teacher_action = self.actor(obs)
            privileged_action = self.student.distill(step)["privileged_action"]
            action = torch.where(
                self.use_teacher[:, None], teacher_action, privileged_action
            )
            self.obs, _, terminated, truncated, _ = env.step(action)
            self.history.push(obs["proprio"])
            self.student.update_normalization(obs)
            step["teacher_action"] = teacher_action
            step["privileged_action"] = privileged_action
            step["done"] = terminated | truncated
            steps.append(step)
        return torch.stack(steps)

    def learn(self, rollout: TensorDict, kl_coeff: float) -> dict[str, torch.Tensor]:
        cfg = self.cfg.distill
        done = rollout["done"]
        prev_valid = torch.zeros_like(done)
        prev_valid[1:] = ~done[:-1]
        data = rollout.exclude("privileged_action", "done")
        data["prev_action"] = rollout["privileged_action"].roll(1, dims=0)
        data["prev_valid"] = prev_valid
        data = data.flatten(0, 1)
        num_batches = data.shape[0] // cfg.batch_size
        batches = (
            data[idx]
            for _ in range(cfg.num_mini_epochs)
            for idx in torch.randperm(data.shape[0], device=self.device)[
                : num_batches * cfg.batch_size
            ].view(num_batches, cfg.batch_size)
        )
        return self.student_learner.update(batches, kl_coeff)

    def save(self) -> None:
        """Saves the student's training state to ``model_<iteration>.pt`` in the
        log directory."""
        if self.log_dir is None:
            raise ValueError("StudentRunner.save needs a log_dir.")
        checkpoint = {
            "iteration": self.iteration,
            "metadata": self._metadata(),
            "teacher": str(self.teacher_path),
            "student": self.student.state_dict(),
            "optimizers": [opt.state_dict() for opt in self.student_learner.optimizers],
            **self.env.command.state_dict(),
        }
        path = self.log_dir / f"model_{self.iteration}.pt"
        torch.save(checkpoint, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def load(self, path: Path, networks_only: bool = False) -> None:
        """Loads a checkpoint written by ``save``.

        Args:
            path: Path of the checkpoint.
            networks_only: Whether to load only the student and its normalizers,
                keeping the current optimizers, reset distribution and iteration.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._check_metadata(path, checkpoint)
        self.student.load_state_dict(checkpoint["student"])
        if networks_only:
            return
        optimizers = self.student_learner.optimizers
        for optimizer, state in zip(optimizers, checkpoint["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        self.env.command.load_state_dict(checkpoint)
        self.iteration = checkpoint["iteration"]

    def get_inference_policy(self) -> Callable[[TensorDict], torch.Tensor]:
        self.student.eval()

        @torch.no_grad()
        def policy(obs: TensorDict) -> torch.Tensor:
            self._start_episodes(obs)
            student_obs = obs.select(*STUDENT_GROUPS)
            student_obs["proprio_history"] = self.history.get()
            student_obs["latent_noise"] = torch.zeros_like(self.noise)
            action = self.student(student_obs)
            self.history.push(obs["proprio"])
            return action

        return policy

    def _start_episodes(self, obs: TensorDict) -> torch.Tensor:
        fresh = self.env.episode_length_buf == 0
        self.history.reset(fresh, obs["proprio"])
        self.noise = torch.where(
            fresh[:, None], torch.randn_like(self.noise), self.noise
        )
        return fresh

    def _env_steps_per_iteration(self) -> int:
        return self.cfg.distill.num_steps
