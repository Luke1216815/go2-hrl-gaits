"""Short deterministic runs of the Go2 oscillator tasks, recorded as named arrays.

test_go2_osc_hierarchy.py asserts what these runs must always satisfy, and
scripts/compare_hrl_revisions.py compares them between two revisions. The recorded
names say when a value was read:

    setup/    before the run
    warmup/   after the runner's normalisation warm-up
    begin/    (run, robot, ...) as each run of an evaluation script begins
    start/    (decision, robot, ...) as a decision is made
    tick/     (low-level step, robot, ...) after every low-level step
    end/      (decision, robot, ...) after the decision's last step, before any reset
    after/    after the run
"""

import argparse
import copy
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import gym.envs  # noqa: F401 — registers the tasks
from gym import GYM_ROOT_DIR
from gym.utils.helpers import class_to_dict, set_seed
from gym.utils.task_registry import task_registry

sys.path.insert(0, str(Path(GYM_ROOT_DIR) / "scripts"))

import gait_share  # noqa: E402
import landscape  # noqa: E402
import play  # noqa: E402
import world  # noqa: E402

CHECKPOINTS = {
    "go2_osc_low": 3500,
    "go2_osc_triangle": 360,
    "go2_osc_autopilot": 400,
    "go2_osc_partial_autopilot": 400,
}
TICKS = 100  # low-level steps per high-level decision
PHYSICS_HZ = 500  # of the recorded runs, whatever rate the config trains with
UPSIDE_DOWN = (1.0, 0.0, 0.0, 0.0)  # orientation, x y z w

# replay: decision (from 0) and low-level step (from 1) of each event
REPLAY_DECISIONS = 8
NEW_SPEED_TICK = 250  # robot 0 draws a new commanded speed
PUSH_TICK = 150  # robot 1
FALL_TICK = 430  # robot 1 is turned over after this step
UP_AGAIN_TICK = 432  # and set back on its feet, so only a remembered fall counts
FALL_DECISION = (FALL_TICK - 1) // TICKS

# update: rollout steps (from 0) of each event
FALL_STEP, TIMEOUT_STEP = 2, 3  # robot 1 falls, robot 2 times out


class Recording(dict):
    """Lists of arrays by name; stacked when the run is over."""

    def add(self, phase, /, **values):
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy().copy()
            self.setdefault(f"{phase}/{name}", []).append(np.asarray(value))

    def arrays(self):
        once = ("setup/", "warmup/", "after/")
        return {k: v[0] if k.startswith(once) else np.stack(v) for k, v in self.items()}


@contextmanager
def isolated():
    """Own copies of the registered configs, and one thread. The scripts edit the
    registered configs in place."""
    configs = task_registry.env_cfgs, task_registry.train_cfgs
    threads = torch.get_num_threads()
    task_registry.env_cfgs, task_registry.train_cfgs = copy.deepcopy(configs)
    for task in CHECKPOINTS:
        task_registry.env_cfgs[task].control.desired_sim_frequency = PHYSICS_HZ
    torch.set_num_threads(1)
    try:
        yield
    finally:
        task_registry.env_cfgs, task_registry.train_cfgs = configs
        torch.set_num_threads(threads)


def begin_afresh(env, seed):
    """What happened while the environment was built no longer matters: neither the
    random numbers it drew nor the forces that MuJoCo starts its next solve from."""
    for data in env._backend._datas:
        data.qacc_warmstart[:] = 0.0
    torch.manual_seed(seed)


# The reference revision's names of the settings, and today's.
RENAMED = {
    "omega_frac": "step_frequency",
    "sigma": "load_feedback_gain",
    "k_roll": "roll_feedback_gain",
    "k_pitch": "pitch_feedback_gain",
}


# The reference revision wraps the robot in an environment whose step lasts a second.
def is_reference(env):
    return hasattr(env, "robot")


def robot_of(env):
    return env.robot if is_reference(env) else env


def steps_per_decision(env, runner):
    return getattr(runner, "n_policy_steps", 1)


def after_every_tick(env, fn):
    if is_reference(env):
        world.on_low_step(env, fn)
        return
    step = env.step

    def step_and_call():
        step()
        fn(env)

    env.step = step_and_call


def run_decision(env, runner):
    if is_reference(env):
        env.step()
        return
    for _ in range(runner.n_policy_steps):
        runner.step_env()
        env.randomize_commands_and_pushes()


def turn_over(robot, index):
    robot.root_states[index, 3:7] = torch.tensor(UPSIDE_DOWN)
    robot._backend.set_all_root_states()


def record_ticks(env, log):
    """Record the low-level robot after every low-level step."""
    physics = {"steps": 0}
    step = env._backend.step

    def counted_step(torques):
        physics["steps"] += 1
        step(torques)

    env._backend.step = counted_step

    tilt_gains = ("roll_feedback_gain", "pitch_feedback_gain")
    if is_reference(env):
        tilt_gains = ("k_roll", "k_pitch")

    def record(r):
        log.add(
            "tick",
            command=r.commands,
            omega_frac=r.omega_frac,
            fb_gain=r.fb_gain,
            roll_feedback_gain=getattr(r, tilt_gains[0]),
            pitch_feedback_gain=getattr(r, tilt_gains[1]),
            joint_target=r.dof_pos_target,
            torque=r.torques,
            physics_steps=physics["steps"],
            root=r.root_states,
            bodies=r._backend.rigid_body_states.view(len(r.root_states), -1, 13),
            joint_pos=r.dof_pos,
            joint_vel=r.dof_vel,
            foot_force=r.contact_forces[:, r.feet_indices],
            power=r.batt_power_sum,
            phase=r.osc_phase,
            rate=r.osc_rate,
            fell=r.terminated,
        )

    after_every_tick(env, record)


def total_reward(runner):
    weights = runner.critic_cfg["reward"]["weights"]
    return torch.stack(list(runner.get_rewards(weights).values())).sum(0)


@torch.no_grad()
def replay(high):
    """Check A: two robots under a shipped high level ("triangle", "autopilot",
    "partial"), or under the low level alone ("none"). Both speed up; robot 0 is then
    left alone, robot 1 is pushed, falls partway through a second, gets up and is
    reset when the second is over."""
    log = Recording()
    with isolated():
        env, runner = world.make(high, 2, 30.0, "cpu", "mujoco")
        begin_afresh(env, 4)
        lags = [[0.5, 0.5, 0.0], [0.1, 0.35, 0.8]]
        world.start(env, [1.0, 1.6], lags, [0.3, 2.0])
        hold = world.hold_neutral(env, 10.0) if high == "none" else None
        env.weights[:] = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
        if is_reference(env):
            env._refresh_obs()
            env.target += 0.8
        else:
            env.cmd_target += 0.8
        env.hold_timer[0] = NEW_SPEED_TICK
        env.push_on[1] = True
        env.push_timer[1] = PUSH_TICK
        torch.manual_seed(5)
        record_ticks(env, log)
        log.add("setup", weight=robot_of(env).weight)

        upright = {}

        def fall(robot):
            tick = len(log["tick/fell"])
            if tick == FALL_TICK:
                upright["state"] = robot.root_states[1].clone()
                upright["state"][7:] = 0.0
                turn_over(robot, 1)
            elif tick == UP_AGAIN_TICK:
                robot.root_states[1] = upright["state"]
                robot._backend.set_all_root_states()

        after_every_tick(env, fall)
        for decision in range(REPLAY_DECISIONS):
            obs = runner.get_obs(runner.actor_cfg["obs"])
            critic_obs = runner.get_obs(runner.critic_cfg["obs"])
            critic_value = {}
            if high != "none":  # else the critic is untrained
                critic_value["value"] = runner.alg.critic.evaluate(critic_obs)
            action = runner.get_inference_actions() if hold is None else hold
            runner.set_actions(runner.actor_cfg["actions"], action)
            log.add(
                "start",
                actor_obs=obs,
                critic_obs=critic_obs,
                action=action,
                **critic_value,
                **runner._extra_transition(),
            )
            run_decision(env, runner)
            log.add(
                "end",
                settings=env.settings,
                reward=total_reward(runner),
                terminated=env.terminated,
                timed_out=env.timed_out,
                next_actor_obs=runner.get_obs(runner.actor_cfg["obs"]),
            )
            runner.reset_envs()
        env._backend.close()
    return log.arrays()


def update(task, actor_without=(), reward=None, actions=None, start=None):
    """Check C: a short rollout and one PPO update of a fresh network, starting
    partway through the practice fade. Robot 1 falls and robot 2 times out.
    actor_without: inputs to leave out of the actor's config. reward: weights of the
    reward terms; those not named are set to 0. actions: names for the actor's config.
    start: settings for the config's high.start."""
    log = Recording()
    low = task == "go2_osc_low"
    robots, steps = 8, 12 if low else 6
    with isolated(), tempfile.TemporaryDirectory() as log_dir:
        env_cfg, train_cfg = task_registry.get_cfgs(task)
        env_cfg.env.num_envs = robots
        env_cfg.seed = train_cfg.seed = 3
        if low:  # no wrench on the body: MuJoCo reports one as body contact
            env_cfg.disturbances.payload_kg = [0.0, 0.0]
            env_cfg.robust.shove_n = 0.0
        train_cfg.actor.obs = [x for x in train_cfg.actor.obs if x not in actor_without]
        if actions is not None:
            train_cfg.actor.actions = actions
        for name, value in (start or {}).items():
            setattr(env_cfg.high.start, name, value)
        if reward is not None:
            weights = train_cfg.critic.reward.weights
            for term in class_to_dict(weights):
                setattr(weights, term, reward.get(term, 0.0))
        train_cfg.algorithm.rollout_size = robots * steps
        train_cfg.algorithm.batch_size = robots * steps // 2
        train_cfg.algorithm.max_gradient_steps = 4
        train_cfg.runner.max_iterations = 1
        train_cfg.log_dir = log_dir
        task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
        set_seed(3)
        env = task_registry.make_env(task, env_cfg, "cpu", True, "mujoco")
        begin_afresh(env, 3)
        env.reset()
        runner = task_registry.make_alg_runner(env, train_cfg)
        begin_afresh(env, 4)
        robot = robot_of(env)
        if low:
            env.common_step_counter = 10**6  # past every ramp
        runner.it = 150
        env.episode_length_buf[:] = torch.arange(robots)

        def record_frozen(phase):
            if not low:
                holder = env.low_policy if is_reference(env) else runner
                actor = holder.actor if is_reference(env) else holder.low_level_actor
                state = actor.state_dict()
                log.add(phase, **{f"frozen/{k}": v for k, v in state.items()})

        def record_networks(phase):
            for name in ("actor", "critic"):
                state = getattr(runner.alg, name).state_dict()
                log.add(phase, **{f"{name}/{k}": v for k, v in state.items()})

        record_frozen("setup")
        log.add("setup", obs=runner.get_obs(runner.actor_cfg["obs"]))

        warm_up, act, learn = (
            runner.burn_in_normalization,
            runner.set_actions,
            runner.alg.update,
        )
        taken = {"steps": None}  # None until the rollout starts

        def short_warm_up():
            warm_up(2)
            log.add(
                "warmup",
                episode_length=env.episode_length_buf,
                obs=runner.get_obs(runner.actor_cfg["obs"]),
            )
            record_networks("warmup")
            left = (TIMEOUT_STEP + 1) * steps_per_decision(env, runner)
            env.episode_length_buf[2] = int(env.max_episode_length) - left
            taken["steps"] = 0

        def act_with_fall(*args):
            act(*args)
            if taken["steps"] == FALL_STEP:
                turn_over(robot, 1)
            if taken["steps"] is not None:
                taken["steps"] += 1

        def recorded_update(data):
            starts = ("actor_obs", "critic_obs", "actions", "action_mask")
            for k, v in data.items():
                log[f"{'start' if k in starts else 'end'}/{k}"] = list(v.numpy().copy())
            learn(data)
            computed = ("values", "advantages", "returns", "old_actions_log_prob_batch")
            computed += ("old_mu_batch", "old_sigma_batch")
            log.add("after", **{k: data[k] for k in computed})

        runner.burn_in_normalization = short_warm_up
        runner.set_actions = act_with_fall
        runner.alg.update = recorded_update
        runner.learn()
        record_networks("after")
        record_frozen("after")
        if not low:
            stats = {RENAMED.get(k, k): v for k, v in vars(env.stats).items()}
            log.add("after", **{f"stats/{k}": v for k, v in stats.items()})
        env._backend.close()
    return log.arrays()


def evaluation(high):
    """Check D: the evaluation scripts, which override speed, phase and goal."""
    log = Recording()
    made = {}
    make, start, hold_neutral = world.make, world.start, world.hold_neutral
    out_dir = landscape.OUT

    def recorded_make(*args):
        made["env"], made["runner"] = make(*args)
        begin_afresh(made["env"], 4)
        record_ticks(made["env"], log)
        return made["env"], made["runner"]

    def recorded(fn):
        def call(env, *args):
            result = fn(env, *args)
            obs = made["runner"].get_obs(made["runner"].actor_cfg["obs"])
            log.add("begin", first_obs=obs, settings=env.settings)
            return result

        return call

    with isolated(), tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        world.make, world.start = recorded_make, recorded(start)
        world.hold_neutral = recorded(hold_neutral)
        landscape.OUT = folder / "landscape"
        common = {"high": high, "model": None, "low": None, "sigma": 10.0}
        common |= {"device": "cpu", "backend": "mujoco", "speeds": [1.0, 2.0]}
        try:
            args = argparse.Namespace(
                robots=1, seconds=3.0, seed=11, out=folder, goals=None, **common
            )
            if high != "none":
                args.goals = ["speed", "equal"]
            gait_share.run(args)
            made["env"]._backend.close()
            gaits = {k: v[:] for k, v in log.items()}
            log.clear()
            args = argparse.Namespace(
                goal="energy", grid=1, seconds=3.0, cycles=20, **common
            )
            landscape.run(args)
            made["env"]._backend.close()
        finally:
            world.make, world.start = make, start
            world.hold_neutral = hold_neutral
            landscape.OUT = out_dir
        arrays = {}
        for script, signals in (("gait_share", gaits), ("landscape", log)):
            for key, value in Recording(signals).arrays().items():
                phase, name = key.split("/", 1)
                arrays[f"{phase}/{script}/{name}"] = value
        for path in sorted(folder.rglob("*.npz")):
            with np.load(path) as saved:
                for key in saved.files:
                    name = "landscape" if path.parent != folder else "gait_share"
                    arrays[f"after/{name}/{path.stem}/{key}"] = saved[key]
    return arrays


@torch.no_grad()
def playback(task):
    """Check D: play.py on a shipped model, without the viewer."""
    log = Recording()
    with isolated():
        args = ["--task", task, "--num_envs", "2", "--seed", "4", "--headless"]
        args += ["--experiment_name", "../models", "--load_run", task]
        args += ["--checkpoint", str(CHECKPOINTS[task])]
        env, runner = play.setup(play.get_play_args(args))
        begin_afresh(env, 4)
        env.reset()
        robot = robot_of(env)
        if is_reference(env):  # it still changes its commands while it plays
            env.target[:] = robot.commands[:, 0]
            env.hold_timer[:] = 10**9
            env.push_on[:] = False
            env.cfg.high.heading_gain = 0.0
        act = runner.get_inference_actions

        def recorded_actions():
            obs = runner.get_obs(runner.actor_cfg["obs"])
            log.add("start", actor_obs=obs)
            log.add("start", root=robot.root_states, joint_target=robot.dof_pos_target)
            return act()

        runner.get_inference_actions = recorded_actions
        # play() then acts 10 times
        env.max_episode_length = steps_per_decision(env, runner)
        play.play(env, runner)
        log.add("after", root=robot.root_states, joint_target=robot.dof_pos_target)
        env._backend.close()
    return log.arrays()


SCENARIOS = {
    **{f"replay:{h}": (replay, h) for h in (*world.TASKS, "none")},
    **{f"update:{t}": (update, t) for t in CHECKPOINTS},
    **{f"evaluation:{h}": (evaluation, h) for h in (*world.TASKS, "none")},
    **{f"playback:{t}": (playback, t) for t in CHECKPOINTS},
}


def run(name):
    function, argument = SCENARIOS[name]
    return function(argument)
