"""The Go2 oscillator tasks: shared-code additions and centre-of-mass states."""

import copy

import mujoco
import numpy as np
import pytest
import torch

import gym.envs  # noqa: F401 — registers the tasks
from gym import GYM_ROOT_DIR
from gym.envs.go2.go2_osc_low import omega_band
from gym.utils.task_registry import resolve_device, task_registry
from learning.modules.utils import update_normalization

ENGINES = [
    "mujoco",
    pytest.param("warp", marks=pytest.mark.warp),
    pytest.param("vsim", marks=pytest.mark.vsim),
]
SHIPPED = {
    "go2_osc_low": "model_3500.pt",
    "go2_osc_triangle": "model_360.pt",
    "go2_osc_autopilot": "model_400.pt",
    "go2_osc_partial_autopilot": "model_400.pt",
}


def make(task, backend="mujoco", num_envs=2):
    env_cfg, train_cfg = copy.deepcopy(task_registry.get_cfgs(task))
    env_cfg.env.num_envs = num_envs
    env_cfg.seed = 0
    train_cfg.runner.device = resolve_device(backend)
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg, log_root=None)
    env = task_registry.make_env(task, env_cfg, backend=backend)
    return env, train_cfg


@pytest.fixture
def low_env(request):
    env, _ = make("go2_osc_low", request.param)
    yield env
    if hasattr(env._backend, "close"):
        env._backend.close()


@pytest.mark.parametrize("low_env", ENGINES, indirect=True)
def test_root_wrench_is_held_until_replaced(low_env):
    """In free flight a held force changes the robot's momentum by force x time."""
    backend, dt, steps = low_env._backend, low_env.cfg.sim_dt, 5
    everyone = torch.ones(2, dtype=torch.bool, device=low_env.device)
    mass = backend.link_mass
    wrench = torch.zeros(2, 6, device=low_env.device)
    wrench[1, 0] = 60.0

    def momentum_x():
        velocity = backend.rigid_body_states.view(2, -1, 13)[..., 7]
        return (mass * velocity).sum(1)

    backend.root_states[:, 2] = 2.0
    backend.root_states[:, 7:13] = 0.0
    backend.dof_vel[:] = 0.0
    backend.reset_state(everyone)
    for force, expected in ((wrench, 60.0), (torch.zeros_like(wrench), 0.0)):
        before = momentum_x()
        backend.set_root_wrench(force)
        for _ in range(steps):
            backend.step(torch.zeros_like(backend.dof_pos))
        gain = (momentum_x() - before) / (steps * dt)
        assert gain[0].item() == pytest.approx(0.0, abs=1.0)
        assert gain[1].item() == pytest.approx(expected, abs=1.0)


def test_knee_height_is_the_knee_and_not_the_calf_centre_of_mass():
    env, _ = make("go2_osc_low")
    env.dof_pos_target[:] = 0.3 * torch.randn_like(env.dof_pos_target)
    for _ in range(20):
        env.step()
    backend = env._backend
    names = [
        name.replace("foot", "calf") for name in env.robot_layout.body_groups["feet"]
    ]
    ids = [
        mujoco.mj_name2id(backend._mjm, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in names
    ]
    knees = np.stack([data.xpos[ids, 2] for data in backend._datas])
    np.testing.assert_allclose(env._knee_height().cpu().numpy(), knees, atol=1e-5)


@torch.no_grad()
def test_only_the_training_loop_changes_the_low_levels_timing_and_disturbances():
    env, _ = make("go2_osc_low")
    env.common_step_counter = 10**6  # past every ramp
    env.reset()
    timers = ("osc", "offset", "push", "shove", "change")
    for name in timers:
        getattr(env, f"{name}_timer")[:] = 2
    env.episode_length_buf[:] = int(env.cfg.commands.resampling_time / env.dt) - 2
    now = ("commands", "omega_frac", "duty_frac", "drift")
    drawn = ("cmd_target", "frac_goal", "duty_goal", "lag_goal")
    drawn += ("motor_strength", "payload_kg", "shove_force")

    def read(names):
        return {name: getattr(env, name).clone() for name in names}

    for due in (False, True):
        before = read(now + drawn)
        env.step()
        for name, value in read(now + drawn).items():
            assert torch.equal(value, before[name]), name

        velocity = env.root_states[:, 7:9].clone()
        env.randomize_commands_and_pushes()
        assert (env.root_states[:, 7:9] != velocity).all() == due
        for name, value in read(drawn).items():
            changed = (value != before[name]).view(env.num_envs, -1).any(1)
            assert (changed == due).all(), name

    speed = env.commands[:, 0].clone()
    env.randomize_commands_and_pushes()
    glided = env.cfg.commands.accel * env.dt
    torch.testing.assert_close((env.commands[:, 0] - speed).abs(), speed * 0 + glided)


@torch.no_grad()
def test_playback_keeps_the_commanded_speed_and_steps_at_its_frequency():
    env, _ = make("go2_osc_low")
    env.commands[:] = torch.tensor([2.0, 0.0, 0.0])  # as the keyboard sets it
    for _ in range(50):
        env.step()
    assert (env.commands == torch.tensor([2.0, 0.0, 0.0])).all()
    slowest, fastest = omega_band(
        env.commands[:, 0], env.cfg.osc.omega_limits, env.cfg.osc.cycle_length
    )
    expected = slowest + (fastest - slowest) * env.omega_frac[:, 0]
    torch.testing.assert_close(env.osc_omega[:, 0], expected)


@torch.no_grad()
@pytest.mark.parametrize("task", SHIPPED)
def test_shipped_model_loads_and_controls_the_robot(task):
    env, train_cfg = make(task)
    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.load(f"{GYM_ROOT_DIR}/models/{task}/{SHIPPED[task]}", load_optimizer=False)
    runner.switch_to_eval()
    for step in range(100):
        if step % runner.n_policy_steps == 0:
            actions = runner.get_inference_actions()
            runner.set_actions(runner.actor_cfg["actions"], actions)
        runner.step_env()
        assert not env.terminated.any()


def test_low_level_actor_stays_symmetric_when_its_statistics_are_not():
    env, train_cfg = make("go2_osc_low")
    actor = task_registry.make_alg_runner(env, train_cfg).alg.actor
    obs = torch.randn(64, actor.obs_perm.numel()) + 0.5
    update_normalization(actor, obs)
    mirrored = actor.act_inference(actor.mirror_obs(obs))
    torch.testing.assert_close(mirrored, actor.mirror_act(actor.act_inference(obs)))


def test_masked_actions_leave_the_log_probability():
    env, train_cfg = make("go2_osc_autopilot")
    alg = task_registry.make_alg_runner(env, train_cfg).alg
    alg.actor.update_distribution(torch.zeros(3, alg.actor.num_obs))
    actions = torch.randn(3, alg.actor.num_actions)
    mask = torch.ones_like(actions)
    torch.testing.assert_close(alg._log_prob(actions, mask), alg._log_prob(actions))
    mask[:, 0] = 0.0
    changed = actions.clone()
    changed[:, 0] += 5.0
    torch.testing.assert_close(
        alg._log_prob(actions, mask), alg._log_prob(changed, mask)
    )
