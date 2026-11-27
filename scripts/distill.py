"""Distills a trained tracking teacher into the velocity- and force-commanded student.

Usage:
    uv run scripts/distill.py [--teacher-run <regex>] [key.sub=value ...]
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mjlab
import tyro
from mjlab.utils.os import get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from omegaconf import OmegaConf

from mj_test.envs.sim_env import SimEnv
from mj_test.runner.student import StudentRunner

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass
class DistillArgs:
    config: Path = CONFIG_DIR / "distill.yaml"
    """Distillation config, merged onto the teacher run's config."""
    teacher_name: str = "Mjtest-Tracking-G1"
    """Experiment of the teacher under logs/."""
    teacher_run: str = ".*"
    """Regex of the teacher run. The latest match is loaded."""
    teacher_checkpoint: str = r"model.*\.pt"
    """Regex of the checkpoint file in that run. The latest match is loaded."""


def main() -> None:
    """Loads the teacher and the config, then distills."""
    args, overrides = tyro.cli(
        DistillArgs, return_unknown_args=True, config=mjlab.TYRO_FLAGS
    )
    teacher = get_checkpoint_path(
        Path("logs", args.teacher_name), args.teacher_run, args.teacher_checkpoint
    )
    # The distillation config adds groups and sections the teacher's lacks.
    cfg = OmegaConf.merge(
        OmegaConf.load(teacher.parent / "params" / "config.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, True)  # Overrides may only set existing keys.
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    configure_torch_backends()
    env = SimEnv(cfg.env, device=cfg.device, seed=cfg.seed)
    log_dir = Path("logs", cfg.name) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, log_dir / "params" / "config.yaml")
    print(f"[INFO] Teacher {teacher}")
    print(f"[INFO] Logging to {log_dir}")
    StudentRunner(env, cfg.runner, teacher, log_dir).run()
    env.close()


if __name__ == "__main__":
    main()
