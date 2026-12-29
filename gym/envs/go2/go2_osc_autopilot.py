"""Go2 goal-triangle high level with an autopilot (extends go2_osc_triangle.py).

Every second the high level either takes control and sets the four oscillator settings,
or stays on autopilot and the last settings stay. Each second in control costs the
weight of the reward term intervention (critic.reward.weights in the runner config),
the same price at every goal.

Actions (5): take control (> 0), then the four settings of Go2OscTriangle, with the
feedback gain sigma kept between high.sigma_min = 15 and 20: the load feedback is always
on, so the gaits are limit cycles of the oscillators and the body.
Inputs: Go2OscTriangle's, and stride_obs (1), the stride distance as log(1 + d):
d = rms over the second of x(t) - x(t - T) divided by v_cmd, x = (v_x, v_y, v_z,
L roll rate, L pitch rate, L yaw rate) in the body frame and T one period of the
oscillators as they ran in the previous second: near 0 when the body repeats itself
every stride (a limit cycle), larger after a push or during a gait change.

The turn-rate command holds each robot's start heading (high.heading_gain), in training
and in tests.

Training from scratch (Go2OscAutopilotRunner sets training_iteration): each episode a
robot is forced with probability p. A forced robot takes control on a random timetable
(each second with probability q, q drawn per episode from high.forced_act_prob), pays no
cost, and its switch is left out of the learning update (action_mask). p is 1 for the
first high.practice_iterations, then falls linearly over high.fade_iterations to
high.practice_floor, where it stays, while the runner raises the weight of intervention
from 0 to its configured value: some robots keep practising the settings in every
situation (after pushes too) for the whole run. The four settings enter the learning
update only in seconds they are applied (action_mask), so seconds on autopilot do not
train them. Outside training (training_iteration left at its default) no robot is
forced and the full cost applies.
"""

import torch

from gym.envs.go2.go2_osc_triangle import (
    Go2OscTriangle,
    Go2OscTriangleRunner,
    settings_from_action,
)
from learning.runners import RUNNER_CLASSES

RING = 128  # low-level steps kept for the stride distance (one period at >= 0.8 Hz)
SITUATIONS = ("start", "speed", "push", "other")
START_S = 5  # [s] episode start
AFTER_S = 3  # [s] decisions this long after a speed change or a push count as after it


def practice_schedule(it, practice, fade):
    """(probability that a robot is forced, share of the full cost) at iteration it."""
    if fade <= 0:
        x = float(it > practice)
    else:
        x = min(1.0, max(0.0, (it - practice) / fade))
    return 1.0 - x, x


class Go2OscAutopilot(Go2OscTriangle):
    num_actions = 5
    stat_names = Go2OscTriangle.stat_names + ("goal", "forced", "stride_distance")
    control_keys = ("in_control",) + tuple(f"in_control_{s}" for s in SITUATIONS)
    training_iteration = 10**9  # set by Go2OscAutopilotRunner during training

    def __init__(self, cfg, device, headless, backend):
        n = cfg.env.num_envs

        def zeros(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=device, dtype=dtype)

        self.in_control = zeros()
        self.forced = zeros(dtype=torch.bool)
        self.act_prob = zeros()  # forced robots' chance to act each second
        self.action_mask = torch.ones(n, self.num_actions, device=device)
        self.since_speed = zeros()  # [low-level steps] since a new target speed
        self.since_push = zeros()  # [low-level steps] since the last push
        self.situation = zeros(len(SITUATIONS), dtype=torch.bool)
        self.stride_distance = zeros()
        self.ring = zeros(RING, 6)
        self.ring_i = 0
        self._stride_sq = zeros()
        self._control_sums = None
        self.take = zeros(dtype=torch.bool)  # in control this second
        self._take_fresh = False
        super().__init__(cfg, device, headless, backend)
        for key in self.control_keys:
            setattr(self.stats, key, 0.0)

    # ----- practice schedule -----
    def schedule(self):
        """(probability that a robot is forced, share of the full cost) now: in training
        never below high.practice_floor; outside training no robot is forced."""
        h = self.cfg.high
        it = self.training_iteration
        p, share = practice_schedule(it, h.practice_iterations, h.fade_iterations)
        if it < Go2OscAutopilot.training_iteration:
            p = max(p, h.practice_floor)
        return p, share

    def draw_practice(self, mask):
        """Draw which robots are forced this episode, and their timetables."""
        k = int(mask.sum())
        if k == 0:
            return
        lo, hi = self.cfg.high.forced_act_prob
        self.forced[mask] = self._rand(k) < self.schedule()[0]
        self.act_prob[mask] = lo + (hi - lo) * self._rand(k)
        self.action_mask[mask] = 1.0
        self.action_mask[mask, 0] = (~self.forced[mask]).float()

    # ----- world events -----
    def _new_targets(self, mask):
        super()._new_targets(mask)
        self.since_speed[mask] = 0.0

    def _push_step(self):
        due = self.push_on & (self.push_timer <= 1)  # pushed in this low step
        super()._push_step()
        self.since_push[due] = 0.0

    # ----- step -----
    def _decide(self):
        """Who takes control this second: free robots by their switch, forced robots by
        their timetable. The switch is learned only for free robots, the settings only
        where they are applied."""
        free_take = self.high_action[:, 0] > 0
        forced_take = self._rand(self.num_envs) < self.act_prob
        self.take = torch.where(self.forced, forced_take, free_take)
        self.action_mask[:, 0] = (~self.forced).float()
        self.action_mask[:, 1:] = self.take[:, None].float()
        self._take_fresh = True

    def set_states(self, state_list, values):
        super().set_states(state_list, values)
        if "high_action" in state_list:
            self._decide()  # before the runner stores this step's action_mask

    def _body_velocity(self):
        r, length = self.robot, self.cfg.high.body_length
        return torch.cat([r.base_lin_vel, length * r.base_ang_vel], 1)

    def _goal(self, start):
        if not self._take_fresh:  # actions written directly, not through set_states
            self._decide()
        self._take_fresh = False
        take = self.take
        self.in_control = take.float()
        early = self.episode_length_buf < START_S
        after = AFTER_S * self.low_steps
        speed = ~early & (self.since_speed <= after)
        push = ~early & ~speed & (self.since_push <= after)
        other = ~early & ~speed & ~push
        self.situation = torch.stack([early, speed, push, other], 1)
        new = settings_from_action(self.high_action[:, 1:], self.top, self.bottom)
        return torch.where(take[:, None], new, start)

    def _before_second(self):
        period = 1.0 / (self.stride_hz.clamp(min=0.8) * self.low_dt)
        self._period = period.round().long().clamp(1, RING - 1)
        self._rows = torch.arange(self.num_envs, device=self.device)
        self._stride_sq.zero_()

    def _after_low_step(self, r):
        x = self._body_velocity()
        self.ring_i += 1
        self.ring[:, self.ring_i % RING] = x
        past = self.ring[self._rows, (self.ring_i - self._period) % RING]
        self._stride_sq += (x - past).square().sum(1)
        self.since_speed += 1
        self.since_push += 1

    def _finish_second(self, acc, samples):
        super()._finish_second(acc, samples)
        self.stride_distance = (self._stride_sq / samples).sqrt() / self.v_cmd

    def _refresh_obs(self):
        super()._refresh_obs()
        self.stride_obs = torch.log1p(self.stride_distance)[:, None]

    def _reset_extra(self, mask):
        self.in_control[mask] = 0.0
        self.stride_distance[mask] = 0.0
        self.since_push[mask] = 1e9
        self.ring[mask] = self._body_velocity()[mask, None, :]
        self.draw_practice(mask)

    # ----- learning -----
    def _reward_intervention(self):
        """Free robots pay for a second in control, forced robots do not."""
        return -self.in_control * (~self.forced).float()

    # ----- statistics -----
    def _stat_values(self):
        return super()._stat_values() + [
            self.goal_reward,
            self.forced.float(),
            self.stride_distance,
        ]

    def _add_stats(self, alive):
        super()._add_stats(alive)
        free = alive & ~self.forced
        rows = [free] + [free & s for s in self.situation.unbind(1)]
        sums = torch.stack(
            [torch.stack([(self.in_control * c).sum(), c.sum()]) for c in rows]
        ).float()
        if self._control_sums is None:
            self._control_sums = sums
        else:
            self._control_sums += sums

    def close_iteration_stats(self):
        """Also the in-control share of free robots, overall and by situation."""
        if self._control_sums is not None:
            num, den = self._control_sums.unbind(1)
            for key, value in zip(self.control_keys, (num / den.clamp(min=1)).tolist()):
                setattr(self.stats, key, value)
            self._control_sums = None
        super().close_iteration_stats()


class Go2OscAutopilotRunner(Go2OscTriangleRunner):
    """Go2OscTriangleRunner that also follows the practice schedule (its iteration and
    the weight of intervention) and stores the action mask with each action."""

    def _set_up_alg(self):
        super()._set_up_alg()
        weights = self.critic_cfg["reward"]["weights"]  # without those set to 0
        self.full_intervention_weight = weights.get("intervention")
        update = self.alg.update

        def update_then_advance(data):
            result = update(data)
            self._start_iteration(self.it + 1)
            return result

        self.alg.update = update_then_advance

    def learn(self, *args, **kwargs):
        self._start_iteration(self.it + 1)
        everyone = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        self.env.draw_practice(everyone)
        return super().learn(*args, **kwargs)

    def _start_iteration(self, it):
        self.env.training_iteration = it
        if self.full_intervention_weight is not None:
            share = self.env.schedule()[1]
            weights = self.critic_cfg["reward"]["weights"]
            weights["intervention"] = self.full_intervention_weight * share

    def _extra_transition(self):
        return {"action_mask": self.env.action_mask.clone()}


RUNNER_CLASSES.setdefault(Go2OscAutopilotRunner.__name__, Go2OscAutopilotRunner)
