"""What a task's runner can add to the shared training loop, on a pendulum."""

import json

import pytest
import torch

from gym.envs.pendulum.pendulum_config import PendulumCfg, PendulumRunnerCfg
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import task_registry
from learning.runners import OnPolicyRunner

ROBOTS, STEPS, ITERATIONS = 4, 3, 2
SKIPPED = 1  # this robot does not count towards the mean


class RecordingRunner(OnPolicyRunner):
    def __init__(self, *args):
        self.calls, self.angles = [], []
        super().__init__(*args)

    def apply_schedules(self, iteration):
        self.calls.append(("schedules", iteration))

    def burn_in_normalization(self):
        self.calls.append("warm-up")
        super().burn_in_normalization(2)

    def reset_envs(self):
        self.calls.append("reset")
        self.angles.append(self.env.dof_pos[:, 0].clone())
        super().reset_envs()

    def get_metrics(self):
        counted = torch.arange(ROBOTS) != SKIPPED
        return {"angle": (self.env.dof_pos[:, 0], counted)}


@pytest.fixture
def make_runner(tmp_path):
    cfg, train_cfg = PendulumCfg(), PendulumRunnerCfg()
    cfg.seed = 7
    cfg.env.num_envs = ROBOTS
    train_cfg.log_dir = str(tmp_path)
    train_cfg.actor.normalize_obs = True
    train_cfg.algorithm.rollout_size = train_cfg.algorithm.batch_size = ROBOTS * STEPS
    train_cfg.algorithm.max_gradient_steps = 1
    train_cfg.runner.max_iterations = ITERATIONS
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    envs = []

    def make():
        envs.append(task_registry.make_env("pendulum", cfg, "cpu", True, "mujoco"))
        return RecordingRunner(envs[-1], class_to_dict(train_cfg), "cpu")

    yield make
    for env in envs:
        env._backend.close()


def test_schedules_apply_before_the_warm_up_and_each_iteration(make_runner, tmp_path):
    def expected(first):
        warm_up = [("schedules", first), "warm-up"]
        rollouts = [
            [("schedules", iteration), *["reset"] * STEPS]
            for iteration in range(first, first + ITERATIONS)
        ]
        return warm_up + sum(rollouts, [])

    runner = make_runner()
    runner.learn()
    assert runner.calls == expected(1)

    resumed = make_runner()
    resumed.load(str(tmp_path / f"model_{ITERATIONS}.pt"))
    resumed.learn()
    assert resumed.calls == expected(ITERATIONS + 1)


def test_metrics_are_averaged_over_each_iteration_before_the_resets(
    make_runner, tmp_path
):
    runner = make_runner()
    reset = runner.env._reset_idx

    def reset_to_another_angle(mask):
        reset(mask)
        runner.env.dof_pos[mask] = 100.0

    runner.env._reset_idx = reset_to_another_angle
    runner.env.max_episode_length = 1  # every step ends an episode
    runner.learn()
    angles = torch.stack(runner.angles).view(ITERATIONS, STEPS, ROBOTS)
    counted = [robot for robot in range(ROBOTS) if robot != SKIPPED]
    lines = (tmp_path / "vitals.jsonl").read_text().splitlines()
    logged = [json.loads(line)["metrics/angle"] for line in lines]
    assert logged == pytest.approx(angles[..., counted].mean((1, 2)).tolist())
