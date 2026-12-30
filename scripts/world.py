"""The test world of gait_share.py and landscape.py.

The go2_osc_triangle world (flat, nominal robot) without pushes. Every robot holds
its own commanded speed for the whole run and starts at that speed, with its
oscillators at given lags. The high level acts every second (policy mean), or, for
the low level alone, the settings are held at neutral values from the start.
"""

import math
from pathlib import Path

import numpy as np
import torch

from gym.utils.helpers import set_seed
from gym.utils.task_registry import resolve_device, task_registry

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "low": ROOT / "models/go2_osc_low/model_3500.pt",
    "triangle": ROOT / "models/go2_osc_triangle/model_360.pt",
    "autopilot": ROOT / "models/go2_osc_autopilot/model_400.pt",
    "partial": ROOT / "models/go2_osc_partial_autopilot/model_400.pt",
}
TASKS = {
    "triangle": "go2_osc_triangle",
    "autopilot": "go2_osc_autopilot",
    "partial": "go2_osc_partial_autopilot",
}


def make(high, n, seconds, device, backend, model=None, low=None):
    """Environment and runner for n robots. high: "triangle", "autopilot",
    "partial" or "none" (the low level alone, in the triangle world). model: the
    high level's checkpoint (default: models/), low: the low level's."""
    device = resolve_device(backend, device)
    task = TASKS.get(high, "go2_osc_triangle")
    env_cfg, train_cfg = task_registry.get_cfgs(task)
    env_cfg.env.num_envs = n
    env_cfg.env.episode_length_s = seconds + 10.0
    env_cfg.high.push_prob = 0.0
    env_cfg.seed = 2
    train_cfg.low_level_actor.checkpoint = str(Path(low or MODELS["low"]).resolve())
    train_cfg.runner.resume = False
    train_cfg.runner.device = device
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg, log_root=None)
    set_seed(2)
    env = task_registry.make_env(
        task, env_cfg, device=device, headless=True, backend=backend
    )
    runner = task_registry.make_alg_runner(env, train_cfg)
    if high != "none":
        runner.load(str(Path(model or MODELS[high]).resolve()), load_optimizer=False)
    runner.switch_to_eval()
    return env, runner


def start(env, speeds, lags, rf_phase, weights=(1 / 3, 1 / 3, 1 / 3)):
    """Reset every robot: commanded and body speed speeds (n,) [m/s], oscillator
    lags (n, 3) [cycles] of LF, RH, LH behind RF, RF phase rf_phase (n,) [rad],
    goal weights (speed, energy, steady)."""
    dev = env.device
    v0 = torch.as_tensor(speeds, device=dev, dtype=torch.float32)
    env._reset_idx(torch.ones(env.num_envs, dtype=torch.bool, device=dev))
    env.weights[:] = torch.tensor(weights, device=dev)
    env.push_on[:] = False
    env.cmd_target[:, 0] = v0
    env.hold_timer[:] = 10**9
    env.commands[:, 0] = v0
    env.root_states[:, 7] = v0
    env._backend.set_all_root_states()
    env.motion_sum[:, 0] = v0  # the first sample of the episode
    set_lags(env, lags, rf_phase)
    return v0


def set_lags(env, lags, rf_phase):
    """Oscillator phases: RF at rf_phase [rad], the others lags [cycles] behind it."""
    order, n = env.leg_order, env.num_envs
    phase = torch.as_tensor(rf_phase, device=env.device, dtype=torch.float32)
    phase = phase.reshape(n, 1).expand(n, 4).clone()
    lag = torch.as_tensor(lags, device=env.device, dtype=torch.float32)
    phase[:, order[1:]] -= 2 * math.pi * lag
    env.osc_phase[:] = torch.remainder(phase, 2 * math.pi)
    env._update_omega()
    env._refresh_osc_obs()


def hold_neutral(env, sigma):
    """The low level alone: settings held from now at the step frequency's band
    middle, load feedback sigma and no tilt feedback. Returns the high-level
    actions that keep them."""
    held = torch.tensor([0.5, sigma, 0.0, 0.0], device=env.device)
    env.settings[:] = held
    env._apply_settings()
    env._update_omega()
    env._refresh_osc_obs()
    action = 2 * (held - env.bottom) / (env.top - env.bottom) - 1
    return action.expand(env.num_envs, 4).clone()


def decide_and_step(env, runner, hold, after_step):
    runner.set_actions(runner.actor_cfg["actions"], actions(runner, hold))
    for _ in range(runner.n_policy_steps):
        runner.step_env()
        after_step()
        env.hold_heading()


def actions(runner, hold):
    """The high level's actions (policy mean), or the held ones."""
    a = runner.get_inference_actions()
    if hold is not None:
        a[:, -4:] = hold
    return a


def lag_grid(k):
    """k^3 leg timings i / k (LF, RH, LH behind RF) [cycles]; every named gait is
    one of them when k is a multiple of 4."""
    c = np.arange(k) / k
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
