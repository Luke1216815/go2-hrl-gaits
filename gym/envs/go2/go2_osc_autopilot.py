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

    def _init_buffers(self):
        super()._init_buffers()
        n, dev = self.num_envs, self.device

        def zeros(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=dev, dtype=dtype)

        self.take = zeros(dtype=torch.bool)  # in control since the last decision
        self.in_control = zeros()
        self.forced = zeros(dtype=torch.bool)
        self.act_prob = zeros()  # forced robots' chance to act at each decision
        self.action_mask = torch.ones(n, self.num_actions, device=dev)
        self.since_speed = zeros()  # [steps] since a new target speed
        self.since_push = zeros()  # [steps] since the last push
        self.situation = zeros(len(SITUATIONS), dtype=torch.bool)
        self.robots = torch.arange(n, device=dev)
        self.ring = zeros(RING, 6)
        self.ring_i = 0
        self.stride_sum = zeros()
        self.stride_period = torch.ones(n, dtype=torch.long, device=dev)
        self._control_sums = None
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

    # ----- commands and pushes -----
    def _resample_commands(self, command_mask):
        super()._resample_commands(command_mask)
        self.since_speed[command_mask] = 0.0

    def _push(self, mask):
        super()._push(mask)
        self.since_push[mask] = 0.0

    # ----- decisions -----
    def _start_decision(self):
        self._decide()
        self._note_situation()
        self._update_stride_period()
        self.stride_sum.zero_()
        super()._start_decision()

    def _decide(self):
        """Who takes control: free robots by their switch, forced robots by their
        timetable. The switch is learned only for free robots, the settings only where
        they are applied."""
        free_take = self.high_action[:, 0] > 0
        self.take = torch.where(self.forced, self._forced_take(), free_take)
        self.in_control = self.take.float()
        self._mask_actions()

    def _forced_take(self):
        return self._rand(self.num_envs) < self.act_prob

    def _mask_actions(self):
        self.action_mask[:, 0] = (~self.forced).float()
        self.action_mask[:, 1:] = self.in_control[:, None]

    def _note_situation(self):
        after = AFTER_S / self.dt
        early = self.episode_length_buf < START_S / self.dt
        speed = ~early & (self.since_speed <= after)
        push = ~early & ~speed & (self.since_push <= after)
        other = ~early & ~speed & ~push
        self.situation = torch.stack([early, speed, push, other], 1)

    def _new_settings(self):
        return settings_from_action(self.high_action[:, 1:], self.top, self.bottom)

    def _chosen_settings(self):
        return torch.where(self.take[:, None], self._new_settings(), self.settings)

    # ----- stride distance -----
    def _update_stride_period(self):
        period = 1.0 / (self.stride_hz.clamp(min=0.8) * self.dt)
        self.stride_period = period.round().long().clamp(1, RING - 1)

    def _body_velocity(self):
        length = self.cfg.high.body_length
        return torch.cat([self.base_lin_vel, length * self.base_ang_vel], 1)

    def _measure(self):
        super()._measure()
        x = self._body_velocity()
        self.ring_i += 1
        self.ring[:, self.ring_i % RING] = x
        past = self.ring[self.robots, (self.ring_i - self.stride_period) % RING]
        self.stride_sum += (x - past).square().sum(1)
        self.since_speed += 1
        self.since_push += 1

    @property
    def stride_distance(self):
        mean_square = self.stride_sum / self.motion_steps[:, 0]
        # Only the keyboard commands less than 0.3 m/s.
        return mean_square.sqrt() / self.v_cmd.clamp(min=0.1)

    @property
    def stride_obs(self):
        return torch.log1p(self.stride_distance)[:, None]

    # ----- reset -----
    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self.in_control[reset_mask] = 0.0
        self.since_push[reset_mask] = 1e9
        self.ring[reset_mask] = self._body_velocity()[reset_mask, None, :]
        self.stride_sum[reset_mask] = 0.0
        self.draw_practice(reset_mask)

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

    def add_stats(self):
        super().add_stats()
        free = ~self.terminated & ~self.forced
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
