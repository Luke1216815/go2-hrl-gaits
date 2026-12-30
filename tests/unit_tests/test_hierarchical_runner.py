"""A slow policy that sets the targets of a frozen fast one, on a pendulum."""

import pytest
import torch

from gym.envs.pendulum.pendulum import Pendulum
from gym.envs.pendulum.pendulum_config import PendulumCfg, PendulumRunnerCfg
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import select_backend, task_registry
from learning.modules import Actor

ROBOTS, STEPS_PER_DECISION, DECISIONS = 4, 5, 3
WARM_UP = 100 * STEPS_PER_DECISION
FALL_STEP = 7  # rollout step (from 1): the second of the second decision
TIMEOUT_STEP = 11  # the first of the third decision
FALLEN, LATE = 1, 2


class TargetPendulum(Pendulum):
    def _init_buffers(self):
        super()._init_buffers()
        self.target = torch.zeros(self.num_envs, 1, device=self.device)
        self.rollout_step = 0
        self.torques_used = []

    def step(self):
        self.rollout_step += 1
        self.torques_used.append(self.tau_ff.clone())
        super().step()

    def _check_terminations_and_timeouts(self):
        self.terminated[FALLEN] = self.rollout_step == FALL_STEP
        self.timed_out[LATE] = self.rollout_step == TIMEOUT_STEP

    def _reward_angle(self):
        return 2.0 + torch.cos(self.dof_pos[:, 0])


class TargetPendulumRunnerCfg(PendulumRunnerCfg):
    runner_class_name = "HierarchicalRunner"

    class actor(PendulumRunnerCfg.actor):
        frequency = 5
        obs = ["dof_pos_obs", "dof_vel"]
        actions = ["target"]
        normalize_obs = True

        class noise:
            pass

    class critic(PendulumRunnerCfg.critic):
        obs = ["dof_pos_obs", "dof_vel"]

        class reward:
            class weights:
                angle = 0.5

            class termination_weight:
                termination = 10.0

    class low_level_actor(PendulumRunnerCfg.actor):
        hidden_dims = [8]
        obs = ["dof_pos_obs", "dof_vel", "target"]
        actions = ["tau_ff"]
        normalize_obs = False
        checkpoint = None

    class algorithm(PendulumRunnerCfg.algorithm):
        discount_horizon = 4.0  # [s]
        rollout_size = ROBOTS * DECISIONS
        batch_size = ROBOTS * DECISIONS
        max_gradient_steps = 2


@pytest.fixture
def trained(tmp_path, monkeypatch):
    cfg, train_cfg = PendulumCfg(), TargetPendulumRunnerCfg()
    cfg.seed = 3
    cfg.env.num_envs = ROBOTS
    train_cfg.log_dir = str(tmp_path)
    train_cfg.runner.max_iterations = 1
    train_cfg.critic.critic_class_name = "Critic"
    torch.manual_seed(3)
    low_level = Actor(4, 1, **class_to_dict(train_cfg.low_level_actor))
    train_cfg.low_level_actor.checkpoint = str(tmp_path / "low.pt")
    torch.save(
        {"actor_state_dict": low_level.state_dict()},
        train_cfg.low_level_actor.checkpoint,
    )
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    backend = select_backend("mujoco")
    env = TargetPendulum(cfg, "cpu", True, backend)
    runner = task_registry.make_alg_runner(env, train_cfg)
    seen = {"calls": []}

    def record(owner, name, after=None):
        original = getattr(owner, name)

        def recorded(*args):
            seen["calls"].append(name)
            result = original(*args)
            if after is not None:
                after()
            return result

        monkeypatch.setattr(owner, name, recorded)

    def start_of_rollout():
        seen["warm_up"] = list(seen["calls"])
        seen["calls"].clear()
        env.rollout_step = 0
        env.torques_used.clear()

    record(runner, "burn_in_normalization", start_of_rollout)
    record(runner, "set_actions")
    record(env, "step")
    record(runner, "fill_rewards")
    record(env, "randomize_commands_and_pushes")
    record(runner, "reset_envs")
    update = runner.alg.update

    def recorded_update(data):
        seen["data"] = {name: value.clone() for name, value in data.items()}
        update(data)

    monkeypatch.setattr(runner.alg, "update", recorded_update)
    before = {k: v.clone() for k, v in runner.alg.actor.state_dict().items()}
    try:
        runner.learn()
        yield env, runner, low_level, before, seen
    finally:
        backend.close()


def test_two_rate_rollout_keeps_order_rewards_and_endings(trained):
    env, runner, low_level, before, seen = trained
    step = ["step", "randomize_commands_and_pushes"]
    last = ["step", "fill_rewards", "randomize_commands_and_pushes"]
    decision = ["set_actions", *step * (STEPS_PER_DECISION - 1), *last, "reset_envs"]
    assert seen["calls"] == decision * DECISIONS
    warm_up = ["set_actions", *step * STEPS_PER_DECISION]
    assert seen["warm_up"] == ["burn_in_normalization", *warm_up * 100, "step"]

    data = seen["data"]
    fell = torch.zeros(DECISIONS, ROBOTS, dtype=torch.bool)
    late = fell.clone()
    fell[1, FALLEN] = late[2, LATE] = True  # both happened early in the decision
    assert torch.equal(data["terminated"], fell)
    assert torch.equal(data["timed_out"], late)
    assert torch.equal(data["dones"], fell | late)

    cosine = data["next_actor_obs"][..., 1]
    period = STEPS_PER_DECISION / 25
    expected = torch.where(fell, 0.0 * cosine, 0.5 * period * (2.0 + cosine))
    expected[1, FALLEN] = 10.0 * period * -1.0
    torch.testing.assert_close(data["rewards"], expected)

    torques = torch.stack(env.torques_used)
    off = torch.zeros_like(torques[..., 0], dtype=torch.bool)
    off[FALL_STEP : 2 * STEPS_PER_DECISION, FALLEN] = True  # until its reset
    assert torch.equal(torques[..., 0] == 0.0, off)


def test_only_the_slow_policy_learns_and_its_discount_uses_its_own_period(trained):
    _, runner, low_level, before, _ = trained
    for name, value in low_level.state_dict().items():
        assert torch.equal(runner.low_level_actor.state_dict()[name], value), name
    assert not any(p.requires_grad for p in runner.low_level_actor.parameters())
    after = runner.alg.actor.state_dict()
    assert not torch.equal(after["NN.0.weight"], before["NN.0.weight"])
    assert runner.alg.gamma == pytest.approx(1 - 0.2 / 4.0)
