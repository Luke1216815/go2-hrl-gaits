"""What the Go2 hierarchy must keep doing: inputs, actions, rewards and event order.

Expected values are worked out by hand or, for the inputs, recomputed in numpy from
the robot's recorded state. The runs are in go2_osc_scenarios.py.
"""

import functools
import math

import numpy as np
import pytest
import torch

from gym.envs.go2.go2_osc_autopilot import practice_schedule
from gym.envs.go2.go2_osc_triangle import SETTINGS, log_scores, triangle_reward
from gym.envs.go2.go2_osc_triangle_config import HIGH_ACTIONS
from tests.unit_tests import go2_osc_scenarios as scenarios
from tests.unit_tests.go2_osc_scenarios import (
    FALL_DECISION,
    FALL_STEP,
    FALL_TICK,
    REPLAY_DECISIONS,
    TICKS,
    TIMEOUT_STEP,
)
from tests.unit_tests.test_go2_osc import make

HIGH_LEVELS = ("triangle", "autopilot", "partial")
HIGH_TASKS = [task for task in scenarios.CHECKPOINTS if task != "go2_osc_low"]
# Where the oscillators read the four settings, in the order of SETTINGS.
APPLIED = ("omega_frac", "fb_gain", "roll_feedback_gain", "pitch_feedback_gain")
AUTOPILOTS = ("go2_osc_autopilot", "go2_osc_partial_autopilot")

recorded = functools.cache(scenarios.run)  # one run per scenario, never modified


# ----- inputs (check A) -----
FL, FR, RL, RR = range(4)
LEGS = [FR, FL, RR, RL]  # timing is measured behind the right front leg
LOW_DT = 0.01


def base_motion(root):
    """Body-frame velocity, turn rate and gravity direction from world-frame states."""
    root = root.astype(np.float64)
    axis, w = root[..., 3:6], root[..., 6:7]

    def to_body(vector):
        turn = 2 * np.cross(axis, vector)
        return vector - w * turn + np.cross(axis, turn)

    down = np.broadcast_to([0.0, 0.0, -1.0], axis.shape)
    return to_body(root[..., 7:10]), to_body(root[..., 10:13]), to_body(down)


def expected_inputs(run, robot, decision, sigma_min):
    """The packed inputs after a decision, by name, from the recorded ticks."""
    # A decision sees the speed that its first tick will use.
    t = {k[5:]: v[:, robot] for k, v in run.items() if k[:5] == "tick/" and v.ndim > 1}
    end = (decision + 1) * TICKS
    second = slice(end - TICKS, end)
    velocity, turn_rate, gravity = base_motion(t["root"])
    lags = t["phase"][end - 1, FR] - t["phase"][end - 1, LEGS[1:]]

    rate = t["rate"].mean(1, dtype=np.float64)
    force = np.linalg.norm(t["foot_force"], axis=-1)
    contact = (force > 0.05 * run["setup/weight"])[end - 2 * TICKS : end, LEGS]
    time = LOW_DT * np.arange(2 * TICKS)
    wave = np.exp(-2j * np.pi * max(rate[second].mean(), 0.8) * time)
    foot = (contact * wave[:, None]).mean(0)
    foot_lags = np.angle(foot[0] * foot[1:].conj())

    tilt = np.arcsin(gravity[second][:, [1, 0]])  # roll, pitch
    settings = np.concatenate([t[k][end - 1] for k in APPLIED])
    low, high = np.array([0, sigma_min, 0, 0]), np.array([1, 20, 30, 30])

    motion = np.concatenate([velocity, 0.3 * turn_rate], 1)
    last_rate = max(rate[end - 2 * TICKS : end - TICKS].mean(), 0.8)
    period = round(1 / (last_rate * LOW_DT))
    change = motion[second] - motion[end - TICKS - period : end - period]
    stride = np.sqrt((change**2).sum(1).mean()) / t["command"][second, 0].mean()
    return {
        "commanded speed now": t["command"][end, :1],
        "mean velocity": velocity[second, :2].mean(0),
        "goal weights": np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])[robot],
        "clock timing, cos": np.cos(lags),
        "clock timing, sin": np.sin(lags),
        "feet timing, cos": np.cos(foot_lags),
        "feet timing, sin": np.sin(foot_lags),
        "mean roll and pitch": tilt.mean(0),
        "swing of roll and pitch": tilt.std(0),
        "current settings, -1 to 1": 2 * (settings - low) / (high - low) - 1,
        "stride distance": np.log1p([stride]),
    }


@pytest.mark.parametrize("high", HIGH_LEVELS)
def test_each_input_column_holds_the_quantity_it_is_named_for(high):
    run = recorded(f"replay:{high}")
    # From the third second on, so that both seconds of contacts are recorded.
    cases = [(0, d) for d in range(2, REPLAY_DECISIONS - 1)]
    cases += [(1, d) for d in range(2, FALL_DECISION)]
    for robot, decision in cases:
        packed = run["end/next_actor_obs"][decision, robot]
        inputs = expected_inputs(run, robot, decision, 0 if high == "triangle" else 15)
        if high == "triangle":
            del inputs["stride distance"]
        assert packed.size == sum(value.size for value in inputs.values())
        start = 0
        for name, expected in inputs.items():
            np.testing.assert_allclose(
                packed[start : start + expected.size],
                expected,
                atol=2e-4,
                err_msg=f"{name}, robot {robot}, decision {decision}",
            )
            start += expected.size


@pytest.mark.parametrize("task", HIGH_TASKS)
def test_the_config_can_hide_contact_timing_from_the_actor_alone(task):
    run = scenarios.update(task, actor_without=("feet_cos", "feet_sin"))
    actor_obs, critic_obs = run["start/actor_obs"], run["start/critic_obs"]
    assert critic_obs.shape[-1] == (26 if task == "go2_osc_triangle" else 27)
    np.testing.assert_array_equal(actor_obs, np.delete(critic_obs, range(12, 18), -1))
    for network, obs in (("actor", actor_obs), ("critic", critic_obs)):
        weights = run[f"after/{network}/NN.0.weight"]
        assert weights.shape[1] == obs.shape[-1]
        assert not np.array_equal(weights, run[f"warmup/{network}/NN.0.weight"])
        assert all(np.isfinite(v).all() for k, v in run.items() if network in k)


# ----- between decisions (check A) -----


@pytest.mark.parametrize("high", HIGH_LEVELS)
def test_settings_glide_to_each_decision_over_one_second(high):
    run = recorded(f"replay:{high}")
    settings = np.concatenate([run[f"tick/{name}"] for name in APPLIED], -1)
    first = np.tile([0.5, 0 if high == "triangle" else 15, 0, 0], (1, 2, 1))
    reached = np.concatenate([first, run["end/settings"]])[: FALL_DECISION + 2]
    share = np.arange(1, TICKS + 1)[:, None, None] / TICKS
    for decision, (start, end) in enumerate(zip(reached, reached[1:])):
        second = settings[decision * TICKS :][:TICKS]
        np.testing.assert_allclose(second, start + share * (end - start), atol=1e-5)
    changed = np.abs(np.diff(reached, axis=0)).max() > 1
    assert changed == (high != "autopilot")  # which leaves them alone in this run


def turn_rates_that_hold_heading_zero(root):
    x, y, z, w = np.moveaxis(root[..., 3:7].astype(np.float64), -1, 0)
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.clip(-heading, -0.5, 0.5)


@pytest.mark.parametrize("high", HIGH_LEVELS)
def test_only_the_autopilots_hold_their_heading_in_training_and_evaluation(high):
    training, evaluation = recorded(f"replay:{high}"), recorded(f"evaluation:{high}")
    for root, command in (
        (training["tick/root"][:, :1], training["tick/command"][:, :1]),
        (
            evaluation["tick/landscape/root"],
            evaluation["tick/landscape/command"],
        ),
    ):
        expected = turn_rates_that_hold_heading_zero(root[:-1])
        assert np.abs(expected).max() > 0.01
        if high == "triangle":
            expected[:] = 0
        np.testing.assert_allclose(command[1:, :, 2], expected, atol=1e-5)


@torch.no_grad()
def test_only_chosen_robots_are_pushed_and_at_full_strength():
    env, _ = make("go2_osc_autopilot", num_envs=200)
    chosen = torch.arange(200) % 2 == 0
    env.push_on[:] = chosen
    env.push_timer[:] = 1
    before = env.root_states[:, 7:9].clone()
    env.randomize_commands_and_pushes()
    kick = (env.root_states[:, 7:9] - before).abs()
    assert not kick[~chosen].any()
    assert (kick[chosen] > 0).all()
    assert 1.8 < kick.max() <= 2.0  # [m/s] uniform up to disturbances.push_speed
    assert torch.equal(env.since_push == 0, chosen)


@torch.no_grad()
def test_decisions_are_sorted_by_the_seconds_since_each_event():
    env, _ = make("go2_osc_autopilot", num_envs=7)
    seconds = torch.tensor(
        [  # episode, new speed, push
            [4, 9, 9],
            [4, 1, 1],
            [5, 9, 9],
            [9, 3, 1],
            [9, 4, 3],
            [9, 4, 4],
            [0, 0, 99],
        ]
    )
    steps = seconds * TICKS
    env.episode_length_buf[:], env.since_speed[:], env.since_push[:] = steps.unbind(1)
    env._note_situation()
    start, speed, push, other = torch.eye(4, dtype=torch.bool)
    expected = [start, start, other, speed, push, other, start]
    assert torch.equal(env.situation, torch.stack(expected))


# ----- event order (check A) -----
@pytest.mark.parametrize("high", [*HIGH_LEVELS, "none"])
def test_a_fallen_robot_gets_zero_targets_until_the_interval_ends(high):
    run = recorded(f"replay:{high}")
    assert len(run["tick/fell"]) == TICKS * REPLAY_DECISIONS
    np.testing.assert_array_equal(np.diff(run["tick/physics_steps"]), 5)

    first = int(run["tick/fell"][:, 1].argmax())  # counted from 0
    assert first == FALL_TICK  # the step after it was turned over
    end = (FALL_DECISION + 1) * TICKS
    assert not run["tick/fell"][end - 1, 1]  # up again, yet the fall still counts
    targets = run["tick/joint_target"]
    assert not targets[first + 1 : end, 1].any()
    assert np.abs(targets[: first + 1, 1]).max(1).all()
    assert np.abs(targets[:, 0]).max(1).all()  # robot 0 is never switched off
    expected = np.zeros((REPLAY_DECISIONS, 2), dtype=bool)
    expected[FALL_DECISION, 1] = True
    np.testing.assert_array_equal(run["end/terminated"], expected)
    assert not run["end/timed_out"].any()


@pytest.mark.parametrize("high", [*HIGH_LEVELS, "none"])
def test_resetting_one_robot_leaves_the_other_one_alone(high):
    run = recorded(f"replay:{high}")
    before = run["end/next_actor_obs"][:-1]
    after = run["start/actor_obs"][1:]
    np.testing.assert_array_equal(before[:, 0], after[:, 0])
    changed = (before[:, 1] != after[:, 1]).any(1)
    np.testing.assert_array_equal(
        changed, np.arange(REPLAY_DECISIONS - 1) == FALL_DECISION
    )
    # The reset robot's inputs describe its new episode.
    inputs = after[FALL_DECISION, 1]
    command = run["tick/command"][(FALL_DECISION + 1) * TICKS, 1, 0]
    assert inputs[0] == command  # it starts at its new speed and stays there
    np.testing.assert_array_equal(inputs[12:18], [1, 1, 1, 0, 0, 0])  # no contacts yet
    np.testing.assert_allclose(inputs[22:26], [0, -1, -1, -1], atol=1e-6)


# ----- actions and costs (check B) -----
def shifted(names, shift):
    """Another order of the actions, in which no action keeps its column."""
    return [*names[shift:], *names[:shift]]


RAW_SETTINGS = (-1.5, -0.5, 0.0, 0.6)
START = np.array([0.5, 15.0, 0.0, 0.0])  # in the order of SETTINGS
TARGET = np.array([0.0, 16.25, 15.0, 24.0])
CONTROL = [
    # high_level_gain, forced, chance to act, share applied: switch, partial
    (-3.0, False, 0.0, 0.0, 0.00247262),
    (-0.1, False, 0.0, 0.0, 0.45016600),
    (0.0, False, 0.0, 0.0, 0.5),
    (0.1, False, 0.0, 1.0, 0.54983400),
    (3.0, False, 0.0, 1.0, 0.99752738),
    (3.0, True, 0.0, 0.0, 0.0),  # forced to hold
    (-3.0, True, 1.0, 1.0, 1.0),  # forced to update
]


@torch.no_grad()
@pytest.mark.parametrize(
    "iteration, full_cost, shift",
    [(None, 0.08, 0), (150, 0.04, 0), (90, 0, 0), (150, 0.04, 1)],
)
@pytest.mark.parametrize("task", AUTOPILOTS)
def test_taking_control_sets_targets_mask_and_cost(task, iteration, full_cost, shift):
    env, train_cfg = make(task, num_envs=len(CONTROL))
    train_cfg.actor.actions = shifted(train_cfg.actor.actions, shift)
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    raw, forced, chance, *shares = np.array(CONTROL, dtype=np.float32).T
    share = shares[AUTOPILOTS.index(task)]
    if iteration is not None:  # else outside training
        runner.apply_schedules(iteration)
    env.forced[:] = torch.tensor(forced, dtype=torch.bool)
    env.act_prob[:] = torch.tensor(chance)
    sample = torch.tensor([[take, *RAW_SETTINGS] for take in raw]).roll(-shift, 1)
    actions = sample.clone()

    runner.set_actions(runner.actor_cfg["actions"], actions)
    mask = runner._extra_transition()["action_mask"].roll(shift, 1).numpy()
    np.testing.assert_array_equal(mask[:, 0], 1 - forced)
    np.testing.assert_allclose(mask[:, 1:], np.tile(share[:, None], 4), atol=1e-6)

    scenarios.run_decision(env, runner)
    assert not env.terminated.any()
    np.testing.assert_allclose(
        env.settings, START + share[:, None] * (TARGET - START), atol=1e-5
    )
    cost = full_cost * share * (1 - forced)
    goal = np.prod(env.scores.numpy() ** env.weights.numpy(), axis=1)
    np.testing.assert_allclose(scenarios.total_reward(runner), goal - cost, atol=1e-6)

    env.timed_out[:] = True
    runner.reset_envs()
    assert torch.equal(actions, sample)  # PPO learns from what was sampled


@torch.no_grad()
@pytest.mark.parametrize("shift", [0, 1])
def test_targets_are_bounded_and_the_settings_glide_to_them(shift):
    env, train_cfg = make("go2_osc_triangle", num_envs=3)
    train_cfg.actor.actions = shifted(train_cfg.actor.actions, shift)
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    actions = torch.tensor([[-9.0] * 4, [9.0] * 4, [-0.5, 0.0, 0.5, 1.0]])
    sample = actions.roll(-shift, 1)
    runner.set_actions(runner.actor_cfg["actions"], sample)
    expected = [[0, 0, 0, 0], [1, 20, 30, 30], [0.25, 10, 22.5, 30]]
    np.testing.assert_allclose(env.settings_to, expected, atol=1e-5)
    np.testing.assert_allclose(env.settings, [[0.5, 0, 0, 0]] * 3)
    scenarios.run_decision(env, runner)
    np.testing.assert_allclose(env.settings, expected, atol=1e-5)
    assert torch.equal(sample, actions.roll(-shift, 1))  # PPO learns from it


def test_the_autopilots_refuse_a_config_without_high_level_gain():
    env, train_cfg = make("go2_osc_autopilot")
    train_cfg.actor.actions = [*HIGH_ACTIONS]
    with pytest.raises(ValueError, match="high_level_gain"):
        scenarios.task_registry.make_alg_runner(env, train_cfg)


def test_a_start_outside_the_range_of_a_setting_is_refused():
    with pytest.raises(ValueError, match="high.start"):
        scenarios.update("go2_osc_autopilot", start={"load_feedback_gain": 0.0})


@pytest.mark.parametrize(
    "velocity, command, power, shake, scores",
    [
        ((1.0, 0.0), 1.0, 2.0, 0.1, (1.0, 0.5, 0.904837)),
        ((0.5, 0.0), 1.0, 1.0, 0.1, (0.606531, 0.5, 0.818731)),  # too slow
        ((0.7, 0.4), 1.0, 1.4, 0.07, (0.606531, 0.5, 0.904837)),  # drifts sideways
        ((0.0, 0.0), 1.0, 1.0, 0.001, (0.367879, 0.001, 0.367879)),  # stands still
    ],
)
def test_scores_of_one_second(velocity, command, power, shake, scores):
    log_s = log_scores(
        torch.tensor([velocity]), *(torch.tensor([x]) for x in (command, power, shake))
    )
    np.testing.assert_allclose(log_s.exp()[0], scores, rtol=1e-5)
    goals = torch.eye(3)
    each = triangle_reward(log_s.expand(3, 3), goals)
    np.testing.assert_allclose(each, scores, rtol=1e-5)


def test_mixed_goals_weigh_each_robots_own_scores():
    log_s = torch.tensor([[1.0, 0.5, 0.904837], [0.606531, 0.5, 0.818731]]).log()
    equal = triangle_reward(log_s, torch.full((2, 3), 1 / 3))
    np.testing.assert_allclose(equal, [0.767680, 0.628523], rtol=1e-5)
    mixed = triangle_reward(log_s, torch.tensor([[0.5, 0.3, 0.2], [0.0, 0.5, 0.5]]))
    np.testing.assert_allclose(mixed, [0.796167, 0.639817], rtol=1e-5)


@pytest.mark.parametrize(
    "iteration, forced, cost_share",
    [(1, 1.0, 0.0), (100, 1.0, 0.0), (150, 0.5, 0.5), (200, 0.0, 1.0), (400, 0.0, 1.0)],
)
def test_practice_fades_out_as_the_cost_comes_in(iteration, forced, cost_share):
    assert practice_schedule(iteration, 100, 100) == pytest.approx((forced, cost_share))


# ----- rollout and update (check C) -----
@pytest.mark.parametrize("task", scenarios.CHECKPOINTS)
def test_rollout_stores_the_state_reached_before_a_reset(task):
    run = recorded(f"update:{task}")
    fell, timed_out = run["end/terminated"], run["end/timed_out"]
    assert np.argwhere(fell).tolist() == [[FALL_STEP, 1]]
    assert np.argwhere(timed_out).tolist() == [[TIMEOUT_STEP, 2]]
    np.testing.assert_array_equal(run["end/dones"], fell | timed_out)
    for name in ("actor_obs", "critic_obs"):
        reached, seen = run[f"end/next_{name}"][:-1], run[f"start/{name}"][1:]
        replaced = (reached != seen).any(-1)
        np.testing.assert_array_equal(replaced, run["end/dones"][:-1])
    reached = run["end/next_critic_obs"]
    if task == "go2_osc_low":  # a reset would zero the joint targets
        np.testing.assert_allclose(reached[..., 36:48], run["start/actions"], atol=1e-6)
    else:
        # A reset would draw a new goal. The first stored observation is older than
        # the reset that ends the normalisation warm-up, so it has another goal.
        goals = reached[1:, :, 3:6], run["start/critic_obs"][1:, :, 3:6]
        np.testing.assert_array_equal(*goals)
        rewards = run["end/rewards"]
        assert rewards[FALL_STEP, 1] == 0
        # Without forward speed the steadiness is 0, and with it the reward.
        rewarded = ~fell & (reached[..., 1] > 0.1)
        assert rewarded[TIMEOUT_STEP, 2]
        assert rewards[rewarded].all()


@pytest.mark.parametrize("switch", [0, 4])
@pytest.mark.parametrize("task", AUTOPILOTS)
def test_the_update_leaves_out_what_the_policy_did_not_decide(task, switch):
    if switch == 0:
        run = recorded(f"update:{task}")
    else:
        run = scenarios.update(task, actions=[*HIGH_ACTIONS, "high_level_gain"])
    mask, actions = run["start/action_mask"], run["start/actions"]
    free = mask[..., switch] == 1
    applied = mask[..., 1]
    assert free.any() and not free.all()
    assert (np.delete(mask, switch, -1) == applied[..., None]).all()
    decided = actions[..., switch]
    if task == "go2_osc_autopilot":
        expected = decided > 0
    else:
        expected = 0.5 * (1 + np.tanh(decided))
    np.testing.assert_allclose(applied[free], expected[free], atol=1e-6)
    assert set(np.unique(applied[~free])) == {0.0, 1.0}  # forced: on or off

    mean, std = run["after/old_mu_batch"], run["after/old_sigma_batch"]
    each = -(((actions - mean) / std) ** 2) / 2 - np.log(std * math.sqrt(2 * math.pi))
    np.testing.assert_allclose(
        run["after/old_actions_log_prob_batch"], (each * mask).sum(-1), rtol=1e-4
    )


FIXED = dict(zip(SETTINGS, (0.3, 17.0, 6.0, 21.0)))


@pytest.mark.parametrize(
    "task, left_out",
    [
        *(("go2_osc_triangle", name) for name in SETTINGS),
        ("go2_osc_autopilot", "load_feedback_gain"),
        ("go2_osc_partial_autopilot", "roll_feedback_gain"),
    ],
)
def test_a_setting_without_a_target_keeps_its_configured_value(task, left_out):
    names = [name for name in HIGH_ACTIONS if name != f"{left_out}_target"]
    if task in AUTOPILOTS:
        names.append("high_level_gain")
    run = scenarios.update(task, actions=names, start={left_out: FIXED[left_out]})
    before, after = (
        run[name][..., 22:26] for name in ("start/critic_obs", "end/next_critic_obs")
    )
    low = np.array([0, 15 if task in AUTOPILOTS else 0, 0, 0])
    top = np.array([1, 20, 30, 30])
    fixed = (2 * (np.array(list(FIXED.values())) - low) / (top - low) - 1).tolist()

    actions = run["start/actions"]
    assert actions.shape[-1] == len(names)
    share = run.get("start/action_mask", np.ones_like(actions))
    assert share.shape == actions.shape
    for column, name in enumerate(SETTINGS):
        if name == left_out:
            # The run has two resets, which begin at the same value.
            np.testing.assert_allclose(before[..., column], fixed[column], atol=1e-6)
            np.testing.assert_allclose(after[..., column], fixed[column], atol=1e-6)
            continue
        i = names.index(f"{name}_target")
        way = np.clip(actions[..., i], -1, 1) - before[..., column]
        expected = before[..., column] + share[..., i] * way
        np.testing.assert_allclose(after[..., column], expected, atol=1e-5)
        assert np.ptp(after[..., column]) > 0.1
    weights = run["after/actor/NN.0.weight"]
    assert not np.array_equal(weights, run["warmup/actor/NN.0.weight"])
    assert all(np.isfinite(v).all() for k, v in run.items() if k[:6] == "after/")


# These runs differ only in their reward weights, so their rollouts are the same.
def test_the_config_selects_and_weighs_the_reward_terms():
    task = "go2_osc_triangle"
    default = recorded(f"update:{task}")
    speed, energy, more_steady = runs = [
        scenarios.update(task, reward=weights)
        for weights in ({"speed": 1}, {"energy": 2}, {"triangle": 1, "steady": 0.5})
    ]
    for run in runs:
        np.testing.assert_array_equal(run["start/actions"], default["start/actions"])
        assert run["end/rewards"][FALL_STEP, 1] == 0
        assert all(np.isfinite(v).all() for k, v in run.items() if k[:6] == "after/")
    goal_reward = default["end/rewards"]
    steady = 2 * (more_steady["end/rewards"] - goal_reward)
    scores = np.stack([speed["end/rewards"], energy["end/rewards"] / 2, steady], -1)
    alive = ~default["end/terminated"]
    walked = alive & (default["end/next_critic_obs"][..., 1] > 0.1)
    assert (scores[walked] > 0).all()
    goals = default["end/next_critic_obs"][..., 3:6]
    np.testing.assert_allclose(
        goal_reward[alive], np.prod(scores**goals, -1)[alive], rtol=1e-5
    )


@pytest.mark.parametrize("task", AUTOPILOTS)
def test_the_stored_reward_charges_for_control_exactly_once(task):
    default = recorded(f"update:{task}")
    unpriced = scenarios.update(task, reward={"triangle": 1})
    mask = default["start/action_mask"]
    np.testing.assert_array_equal(unpriced["start/action_mask"], mask)
    share = 0.51  # of the full price: iteration 151, one past the middle of the fade
    price = 0.08 * share * mask[..., 1] * mask[..., 0]  # forced robots pay nothing
    price[FALL_STEP, 1] = 0
    assert price.any()
    paid = unpriced["end/rewards"] - default["end/rewards"]
    np.testing.assert_allclose(paid, price, atol=1e-6)


def test_the_price_of_control_rises_while_training(tmp_path):
    env, train_cfg = make("go2_osc_autopilot")
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    env.cfg.high.practice_iterations, env.cfg.high.fade_iterations = 1, 2
    runner.num_learning_iterations, runner.num_steps_per_env = 4, 1
    runner.log_dir = str(tmp_path)
    runner.burn_in_normalization = lambda: None
    prices, act = [], runner.set_actions

    def recorded_act(*args):
        assert prices or env.forced.all()  # everyone practises from the start
        prices.append(runner.critic_cfg["reward"]["weights"]["intervention"])
        act(*args)

    runner.set_actions = recorded_act
    runner.learn()
    assert prices == pytest.approx([0, 0.04, 0.08, 0.08])


@pytest.mark.parametrize(
    "iteration, practising, price",
    [
        (None, 0, 0.08),
        (100, 1, 0),
        (150, 0.5, 0.04),
        (180, 0.2, 0.064),
        (400, 0.2, 0.08),
    ],
)
def test_some_robots_practise_until_the_end_of_training(iteration, practising, price):
    env, train_cfg = make("go2_osc_autopilot", num_envs=400)
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    if iteration is not None:  # else outside training
        runner.apply_schedules(iteration)
    env.draw_practice(torch.ones(env.num_envs, dtype=torch.bool))
    assert env.forced.float().mean().item() == pytest.approx(practising, abs=0.08)
    weights = runner.critic_cfg["reward"]["weights"]
    assert weights["intervention"] == pytest.approx(price)


@pytest.mark.parametrize("task", HIGH_TASKS)
def test_logged_means_describe_the_robots_that_they_are_named_for(task):
    run = recorded(f"update:{task}")
    logged = {k[12:]: float(v) for k, v in run.items() if k.startswith("after/stats/")}
    alive = ~run["end/terminated"]
    assert logged["falls"] == pytest.approx(1 / alive.size)
    end = run["end/next_critic_obs"].astype(np.float64)
    low = np.array([0, 15 if task in AUTOPILOTS else 0, 0, 0])
    top = np.array([1, 20, 30, 30])
    settings = low + (top - low) * (end[..., 22:26] + 1) / 2
    for name, value in zip(SETTINGS, settings[alive].mean(0)):
        assert logged[name] == pytest.approx(value, rel=1e-5), name
    if task not in AUTOPILOTS:
        rewards = run["end/rewards"][alive]
        assert logged["speed"] > rewards.min() and "in_control" not in logged
        return
    free, control = (
        run["start/action_mask"][..., 0] == 1,
        run["start/action_mask"][..., 1],
    )
    counted = alive & free
    assert logged["forced"] == pytest.approx((~free)[alive].mean())
    assert logged["in_control"] == pytest.approx(control[counted].mean())
    age = np.arange(len(alive))[:, None] - np.zeros(alive.shape[1])  # [s]
    age[:, 2] += 100  # this robot starts just before its time limit
    for step, robot in ((FALL_STEP, 1), (TIMEOUT_STEP, 2)):
        age[step + 1 :, robot] = np.arange(len(age) - step - 1)
    starting = counted & (age < 5)
    assert starting.sum() < counted.sum()
    assert logged["in_control_start"] == pytest.approx(control[starting].mean())
    distance = np.expm1(end[..., 26])[alive].mean()
    assert logged["stride_distance"] == pytest.approx(distance, rel=1e-5)
    if task == "go2_osc_partial_autopilot":
        assert logged["hold"] == pytest.approx((control[counted] < 0.05).mean())
    else:
        assert "hold" not in logged


@pytest.mark.parametrize(
    "iteration, disturbances, top_speed, timing, body",
    [
        (1, 1 / 900, 1 + 2.5 / 1500, 0.5, 0),
        (450, 0.5, 1.75, 0.5, 0),
        (1500, 1, 3.5, 0.75, 0),
        (2500, 1, 3.5, 1, 0.5),
        (3000, 1, 3.5, 1, 1),
    ],
)
def test_the_low_levels_ramps_follow_the_iteration_when_training_resumes(
    tmp_path, iteration, disturbances, top_speed, timing, body
):
    def make_runner():
        env, train_cfg = make("go2_osc_low")
        train_cfg.log_dir = str(tmp_path)
        train_cfg.runner.max_iterations = 1
        return scenarios.task_registry.make_alg_runner(env, train_cfg)

    first, resumed = make_runner(), make_runner()
    first.it = iteration - 1
    first.save()
    resumed.load(str(tmp_path / f"model_{iteration - 1}.pt"))
    env, seen = resumed.env, []

    def ramps():
        full = env.cfg.commands.ranges.lin_vel_x[1]
        seen.append((env.level(), env.top_speed(full)))
        seen[-1] += (env._timing_scale(), env._body_scale())

    resumed.burn_in_normalization = ramps
    resumed.num_steps_per_env = 1
    act = resumed.set_actions
    resumed.set_actions = lambda *args: (ramps(), act(*args))
    resumed.learn()
    expected = pytest.approx((disturbances, top_speed, timing, body))
    assert seen == [expected, expected]  # in the warm-up and in the rollout


@pytest.mark.parametrize(
    "iteration, sharp", [(3000, False), (3001, True), (3200, True)]
)
def test_the_low_level_sharpens_after_iteration_3000(iteration, sharp):
    env, train_cfg = make("go2_osc_low")
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    weights = runner.critic_cfg["reward"]["weights"]
    timing, entropy = weights["gait_match"], runner.alg.entropy_coef
    runner.apply_schedules(iteration)
    assert runner.alg.actor.std.requires_grad == (not sharp)
    assert (runner.alg.actor.std == 0.3).all() == sharp
    assert runner.alg.entropy_coef == (0.0 if sharp else entropy)
    assert weights["gait_match"] == timing * (3 if sharp else 1)
    assert env.cfg.disturbances.push_speed == (2.0 if sharp else 1.5)


@pytest.mark.parametrize("task", HIGH_TASKS)
def test_learning_the_high_level_leaves_the_low_level_frozen(task):
    run = recorded(f"update:{task}")
    frozen = [name[6:] for name in run if name.startswith("setup/frozen/")]
    assert any("weight" in name for name in frozen)
    assert any("running_mean" in name for name in frozen)
    for name in frozen:
        np.testing.assert_array_equal(run[f"after/{name}"], run[f"setup/{name}"])


# ----- evaluation and playback (check D) -----
@pytest.mark.parametrize("high", [*HIGH_LEVELS, "none"])
def test_evaluation_starts_as_requested_and_reads_the_feet(high):
    run = recorded(f"evaluation:{high}")
    speeds = np.array([1.0, 2.0], dtype=np.float32)
    lags = 2 * np.pi * np.random.default_rng(11).random((2, 3))
    equal = [1 / 3] * 3
    goals = [equal, equal] if high == "none" else [[1, 0, 0], equal]
    for goal, obs in zip(goals, run["begin/gait_share/first_obs"], strict=True):
        np.testing.assert_allclose(obs[:, 0], speeds)
        np.testing.assert_allclose(obs[:, 1:3], np.stack([speeds, 0 * speeds], 1))
        np.testing.assert_allclose(obs[:, 3:6], [goal, goal], rtol=1e-6)
        np.testing.assert_allclose(obs[:, 6:9], np.cos(lags), atol=1e-5)
        np.testing.assert_allclose(obs[:, 9:12], np.sin(lags), atol=1e-5)
    command = run["tick/gait_share/command"]
    assert (command[..., 0] == speeds).all()  # held for the whole run

    label = "low" if high == "none" else "equal"
    contact = np.unpackbits(run[f"after/gait_share/{label}/contact"], axis=1)
    force = np.linalg.norm(run["tick/gait_share/foot_force"], axis=-1)[-300:]
    weight = recorded("replay:none")["setup/weight"]
    expected = np.moveaxis(force[..., LEGS] > 0.05 * weight, 0, 1)
    np.testing.assert_array_equal(contact[:, :300], expected)


def test_the_low_level_alone_keeps_neutral_settings():
    run = recorded("evaluation:none")
    for script in ("gait_share", "landscape"):
        held = [run[f"tick/{script}/{name}"] for name in APPLIED]
        held = np.concatenate(held, -1)
        np.testing.assert_allclose(held, np.broadcast_to([0.5, 10, 0, 0], held.shape))


@pytest.mark.parametrize("task", scenarios.CHECKPOINTS)
def test_playback_decides_ten_times_and_walks_forward(task):
    run = recorded(f"playback:{task}")
    assert len(run["start/actor_obs"]) == 10
    if task != "go2_osc_low":  # 10 s; the low level's playback lasts 0.1 s
        assert (run["after/root"][:, 0] - run["start/root"][0, :, 0] > 3.0).all()


@torch.no_grad()
@pytest.mark.parametrize("task", HIGH_TASKS)
def test_playback_keeps_the_keyboards_command_and_finite_inputs(task):
    env, train_cfg = make(task)
    runner = scenarios.task_registry.make_alg_runner(env, train_cfg)
    env.commands[:] = torch.tensor([[2.0, 0.0, 0.3], [0.0, 0.0, 0.0]])
    commands = env.commands.clone()
    for _ in range(2):
        runner.set_actions(runner.actor_cfg["actions"], runner.get_inference_actions())
        for _ in range(runner.n_policy_steps):
            runner.step_env()
            # What the low level sees next is what the oscillators will do.
            assert torch.equal(env.leg_frequency, env._osc_rate())
        assert torch.equal(env.commands, commands)
        assert torch.isfinite(runner.get_obs(runner.actor_cfg["obs"])).all()
