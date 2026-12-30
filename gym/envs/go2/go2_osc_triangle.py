"""Go2 goal-triangle high level: shapes the oscillators of the frozen go2_osc_low
low level.

The robot and its 100 Hz step are go2_osc_low's. HierarchicalRunner runs both policies:
once a second the high level sets four oscillator settings, and the low level acts in
every step. Each leg's oscillator runs at

    rate_i = clock(omega, stance share) - load_feedback_gain load_i cos(phase_i) / 2pi
    load_i = F_i + roll_feedback_gain side_i roll + pitch_feedback_gain end_i pitch

(F_i the foot's load in body weights; side_i +1 left, end_i +1 front;
roll = asin g_y, pitch = asin g_x). With load_feedback_gain 0 the legs run as pure
clocks, as in the low level's training, and the tilt gains do nothing. There are no
per-leg offsets: the gait comes from the oscillators and the body. The stance share
sits at the middle of the low level's speed-dependent band.

The settings are step_frequency (fraction of the low level's step-frequency band) and
the three gains above. Each follows its own state <setting>_target, where -1 to 1 spans
the setting's range (high.*_min and high.*_max; the minimum is 0 where none is given).
Writing the targets starts a new decision: values beyond -1 to 1 count as the range's
ends, and the settings glide to the new values over high.glide_s, as the low level only
ever saw its step frequency change over at least 1 s. Every episode starts from the
settings in high.start, and a setting whose target is never written stays there.

Reward terms, one value per decision each, chosen and weighted by critic.reward.weights
in the runner config:
    speed  = exp(-|v - v_cmd| / v_cmd)    v the mean body velocity since the decision
    energy = m g v_x / battery power      (1 / CoT: distance per energy)
    steady = exp(-shake / v_x)            shake = rms(v_z, L roll rate, L pitch rate)
    triangle = speed^w1 energy^w2 steady^w3
with v_x the actual forward speed (at least 1 mm/s), so energy and steadiness count per
metre travelled and standing still scores 0 on both; L = body_length. The triangle
weights w are each robot's own (one point of the triangle per episode, an input), while
critic.reward.weights are the same for every robot. The default reward is triangle
alone. A second with a fall earns nothing, and the fall ends the episode.

Inputs: any of the states below, chosen and ordered by actor.obs and critic.obs in the
runner config.
    speed_command (1)         commanded speed now
    v_mean (2)                measured v_x, v_y, mean since the last decision
    weights (3)               goal weights: speed, energy, steady
    clock_cos, clock_sin (3)  clock timing: lags of three legs behind the first
    feet_cos, feet_sin (3)    feet timing: the same lags, from the foot contacts of the
                              last feet_window_s
    tilt_mean, tilt_swing (2) roll and pitch since the last decision: mean and swing
    settings_obs (4)          the current settings, each scaled to [-1, 1]
"""

import math
from types import SimpleNamespace

import torch

from gym.envs.go2.go2_osc_low import Go2OscLow, tegotae_rate
from gym.envs.go2.go2_osc_sym import SymActor
from learning.runners import RUNNER_CLASSES, HierarchicalRunner
from learning.runners.on_policy_runner import logger

SETTINGS = (
    "step_frequency",
    "load_feedback_gain",
    "roll_feedback_gain",
    "pitch_feedback_gain",
)
TARGETS = tuple(f"{name}_target" for name in SETTINGS)
MIN_SPEED = 1e-3  # [m/s] keeps the per-metre scores finite when the robot stops


def phase_lags(phase, leg_order):
    """Lags of legs 1-3 behind leg 0 of leg_order [cycles, 0-1)."""
    ref, others = leg_order[0], leg_order[1:]
    lag = phase[:, ref : ref + 1] - phase[:, others]
    return torch.remainder(lag, 2 * math.pi) / (2 * math.pi)


def first_harmonic_lags(contact, t, f):
    """Feet timing from contacts: contact (n, 4, L) in leg order (reference leg
    first), t (L,) sample times [s], f (n,) step frequency [Hz]. With the first
    harmonic C_j = mean(c_j exp(-i 2 pi f t)) of each foot's contact signal, returns
    the lags of legs 1-3 behind leg 0, angle(C_0 conj(C_j)) / 2 pi [cycles, 0-1), and
    |C_j| (about 1/pi for a foot stepping cleanly at f with stance share 0.5)."""
    ang = 2 * math.pi * f[:, None, None] * t[None, None, :]
    re = (contact * torch.cos(ang)).mean(2)
    im = -(contact * torch.sin(ang)).mean(2)
    c = torch.complex(re, im)
    lag = torch.angle(c[:, :1] * c[:, 1:].conj()) / (2 * math.pi)
    return torch.remainder(lag, 1.0), c.abs()


def sample_weights(n, corner_prob, device):
    """Triangle weights (n, 3): uniform over the triangle, or with corner_prob at a
    corner."""
    w = torch.distributions.Dirichlet(torch.ones(3, device=device)).sample((n,))
    corner = torch.rand(n, device=device) < corner_prob
    pick = torch.randint(0, 3, (n,), device=device)
    w[corner] = torch.nn.functional.one_hot(pick[corner], 3).float()
    return w


def settings_from_targets(targets, top, bottom=0.0):
    """Targets in [-1, 1] (n, 4) -> settings from bottom to top (n, 4)."""
    return bottom + (top - bottom) * (targets.clamp(-1, 1) + 1) / 2


def log_scores(v_mean, v_cmd, power_per_weight, shake):
    """Logs of the speed, energy and steady scores (n, 3). v_mean (n, 2) body
    velocity, v_cmd (n,) commanded speed, power_per_weight (n,) battery power / m g
    [m/s], shake (n,) rms(v_z, L roll rate, L pitch rate) [m/s], all over the second."""
    target = torch.stack([v_cmd, torch.zeros_like(v_cmd)], 1)
    speed = -(v_mean - target).norm(dim=1) / v_cmd
    v = v_mean[:, 0].clamp(min=MIN_SPEED)
    energy = torch.log(v / power_per_weight.clamp(min=1e-6))
    steady = -shake / v
    return torch.stack([speed, energy, steady], 1)


def triangle_reward(log_s, weights):
    """prod_k scores_k^weights_k from the scores' logs."""
    return (weights * log_s).sum(1).exp()


class Go2OscTriangle(Go2OscLow):
    stat_names = (  # per-decision means of each iteration (logged), plus falls
        "speed",
        "energy",
        "steady",
        "change",
        *SETTINGS,
    )

    def _init_buffers(self):
        super()._init_buffers()
        n, dev, h = self.num_envs, self.device, self.cfg.high

        def zeros(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=dev, dtype=dtype)

        feet = [name.split("_")[0] for name in self.robot_layout.body_groups["feet"]]
        self.leg_side = torch.tensor(
            [1.0 if f[1] == "L" else -1.0 for f in feet], device=dev
        )
        self.leg_end = torch.tensor(
            [1.0 if f[0] == "F" else -1.0 for f in feet], device=dev
        )
        gains_max = [getattr(h, f"{name}_max") for name in SETTINGS[1:]]
        self.top = torch.tensor([1.0, *gains_max], device=dev)
        self.bottom = torch.tensor([0.0, h.load_feedback_gain_min, 0, 0], device=dev)
        self.start = torch.tensor([getattr(h.start, s) for s in SETTINGS], device=dev)
        if ((self.start < self.bottom) | (self.start > self.top)).any():
            raise ValueError("high.start must lie within the ranges of the settings")
        # decisions
        (
            self.step_frequency_target,
            self.load_feedback_gain_target,
            self.roll_feedback_gain_target,
            self.pitch_feedback_gain_target,
        ) = self.scaled(self.start).repeat(n, 1).split(1, 1)
        self.settings = zeros(4)  # in the order of SETTINGS
        self.settings_from, self.settings_to = zeros(4), zeros(4)
        self.roll_feedback_gain, self.pitch_feedback_gain = zeros(1), zeros(1)
        self.change = zeros()  # settings change of the last decision [target units]
        self.steps_since_decision = 0
        self.glide_steps = round(h.glide_s / self.dt)
        # episode
        self.weights = zeros(3)
        self.heading0 = zeros()  # [rad] heading held when high.heading_gain > 0
        self.hold_timer = zeros(dtype=torch.long)
        self.push_on = zeros(dtype=torch.bool)
        # measured since the last decision: v_x, v_y, command, battery power, shake^2,
        # roll, pitch, roll^2, pitch^2, oscillator rate (mean over the legs)
        self.motion_sum = zeros(10)
        self.motion_steps = zeros(1)
        feet_steps = max(2, round(h.feet_window_s / self.dt))
        self.feet = zeros(4, feet_steps)
        self.feet_t = torch.zeros(feet_steps, device=dev)
        self.feet_i = 0
        self.clock = 0.0
        self.stats = SimpleNamespace(**dict.fromkeys(self.stat_names + ("falls",), 0.0))
        self._stat_sums = None
        self._stat_count = 0.0
        self._fell_count = 0.0

    # ----- decisions -----
    def set_states(self, state_list, values):
        super().set_states(state_list, values)
        if not set(TARGETS).isdisjoint(state_list):
            self._start_decision()

    def _start_decision(self):
        self.settings_from = self.settings.clone()
        self.settings_to = self._chosen_settings()
        step = self.settings_to - self.settings_from
        self.change = (step * 2 / (self.top - self.bottom)).abs().mean(1)
        self.steps_since_decision = 0
        self.motion_sum.zero_()
        self.motion_steps.zero_()

    def _new_settings(self):
        targets = torch.cat([getattr(self, name) for name in TARGETS], 1)
        return settings_from_targets(targets, self.top, self.bottom)

    def _chosen_settings(self):
        return self._new_settings()

    # ----- step -----
    def _tilt(self):
        roll = torch.asin(self.gravity_obs[:, 1:2].clamp(-1, 1))
        pitch = torch.asin(self.gravity_obs[:, 0:1].clamp(-1, 1))
        return roll, pitch

    def _osc_rate(self):
        roll, pitch = self._tilt()
        load = (
            self.load_sensed
            + self.roll_feedback_gain * self.leg_side * roll
            + self.pitch_feedback_gain * self.leg_end * pitch
        )
        return tegotae_rate(
            self.osc_phase,
            self.osc_omega,
            self.osc_duty,
            self.drift,
            self.fb_gain,
            load,
        )

    def _post_decimation_step(self):
        self._glide_settings()
        super()._post_decimation_step()
        self._measure()

    def _glide_settings(self):
        self.steps_since_decision += 1
        share = min(self.steps_since_decision / self.glide_steps, 1.0)
        self.settings = (
            self.settings_from + (self.settings_to - self.settings_from) * share
        )
        self._apply_settings()

    def _apply_settings(self):
        self.omega_frac[:, 0] = self.settings[:, 0]
        self.fb_gain[:, 0] = self.settings[:, 1]
        self.roll_feedback_gain[:, 0] = self.settings[:, 2]
        self.pitch_feedback_gain[:, 0] = self.settings[:, 3]

    def _measure(self):
        tilt = torch.cat(self._tilt(), 1)
        length = self.cfg.high.body_length
        rates = self.base_ang_vel[:, :2].square().sum(1, keepdim=True)
        shake = self.root_states[:, 9:10].square() + length**2 * rates
        self.motion_sum += torch.cat(
            [
                self.base_lin_vel[:, :2],
                self.commands[:, :1],
                self.batt_power_sum[:, None],
                shake,
                tilt,
                tilt.square(),
                self.osc_rate.mean(1, keepdim=True),
            ],
            1,
        )
        self.motion_steps += 1
        newton = torch.linalg.vector_norm(
            self.contact_forces[:, self.feet_indices], dim=-1
        )
        down = (newton > self.cfg.reward_settings.contact * self.weight).float()
        self.clock += self.dt
        self.feet[:, :, self.feet_i] = down[:, self.leg_order]
        self.feet_t[self.feet_i] = self.clock
        self.feet_i = (self.feet_i + 1) % self.feet.shape[2]

    # ----- commands and pushes -----
    def randomize_commands_and_pushes(self):
        self._glide_speed()
        self.hold_heading()
        self.hold_timer -= 1
        self._resample_commands(self.hold_timer <= 0)
        self._update_omega()
        self._refresh_osc_obs()
        self.push_timer -= 1
        self._push(self.push_on & (self.push_timer <= 0))

    def hold_heading(self):
        h = self.cfg.high
        if h.heading_gain > 0:
            error = self.heading0 - self.heading()
            error = torch.remainder(error + math.pi, 2 * math.pi) - math.pi
            turn_rate = (h.heading_gain * error).clamp(-h.heading_max, h.heading_max)
            self.commands[:, 2] = turn_rate

    def heading(self):
        x, y, z, w = self.base_quat.unbind(1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _resample_commands(self, command_mask):
        k = int(command_mask.sum())
        if k == 0:
            return
        lo, hi = self.cfg.commands.ranges.lin_vel_x
        self.cmd_target[command_mask, 0] = lo + (hi - lo) * self._rand(k)
        self.hold_timer[command_mask] = self._timer(self.cfg.high.speed_hold_s, k)

    def level(self):
        return 1.0

    def _draw_offsets(self, mask):
        pass

    def _draw_disturbances(self, mask):
        k = int(mask.sum())
        self.push_on[mask] = self._rand(k) < self.cfg.high.push_prob
        self.push_timer[mask] = self._timer(self.cfg.disturbances.push_interval_s, k)

    # ----- reset -----
    def _start_at_goals(self, mask):
        self.commands[mask, :1] = self.cmd_target[mask]
        self.commands[mask, 1:] = 0.0
        for settings in (self.settings, self.settings_from, self.settings_to):
            settings[mask] = self.start
        self._apply_settings()
        self._update_omega()

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        k, m = int(reset_mask.sum()), reset_mask
        if k == 0:
            return
        self.heading0[m] = self.heading()[m]
        self.weights[m] = sample_weights(k, self.cfg.high.corner_prob, self.device)
        self.change[m] = 0.0
        self.feet[m] = 0.0
        # The state at the reset is the first sample of the new episode.
        self.motion_sum[m] = 0.0
        self.motion_sum[m, 0:2] = self.base_lin_vel[m, :2]
        self.motion_sum[m, 2] = self.commands[m, 0]
        self.motion_sum[m, 9] = self.osc_omega[m, 0]
        self.motion_steps[m] = 1.0

    # ----- inputs -----
    @property
    def motion_mean(self):
        return self.motion_sum / self.motion_steps

    @property
    def v_mean(self):
        return self.motion_mean[:, 0:2]

    @property
    def v_cmd(self):
        return self.motion_mean[:, 2]

    @property
    def tilt_mean(self):
        return self.motion_mean[:, 5:7]

    @property
    def tilt_swing(self):
        variance = self.motion_mean[:, 7:9] - self.tilt_mean.square()
        return variance.clamp(min=0).sqrt()

    @property
    def stride_hz(self):
        return self.motion_mean[:, 9]

    @property
    def speed_command(self):
        return self.commands[:, :1]

    def scaled(self, settings):
        return 2 * (settings - self.bottom) / (self.top - self.bottom) - 1

    @property
    def settings_obs(self):
        return self.scaled(self.settings)

    def _clock_lags(self):
        return 2 * math.pi * phase_lags(self.osc_phase, self.leg_order)

    @property
    def clock_cos(self):
        return torch.cos(self._clock_lags())

    @property
    def clock_sin(self):
        return torch.sin(self._clock_lags())

    def _feet_lags(self):
        rate = self.stride_hz.clamp(min=0.8)
        lags, _ = first_harmonic_lags(self.feet, self.feet_t, rate)
        return 2 * math.pi * lags

    @property
    def feet_cos(self):
        return torch.cos(self._feet_lags())

    @property
    def feet_sin(self):
        return torch.sin(self._feet_lags())

    # ----- rewards -----
    def _log_scores(self):
        mean = self.motion_mean
        power_per_weight = mean[:, 3] / self.weight
        return log_scores(mean[:, 0:2], mean[:, 2], power_per_weight, mean[:, 4].sqrt())

    @property
    def scores(self):
        return self._log_scores().exp()

    @property
    def goal_reward(self):
        return triangle_reward(self._log_scores(), self.weights)

    def _reward_triangle(self):
        return self.goal_reward

    def _reward_speed(self):
        return self.scores[:, 0]

    def _reward_energy(self):
        return self.scores[:, 1]

    def _reward_steady(self):
        return self.scores[:, 2]

    # ----- statistics -----
    def _stat_values(self):
        """This decision's values of stat_names, (n,) each."""
        return [*self.scores.unbind(1), self.change, *self.settings.unbind(1)]

    def add_stats(self):
        alive = ~self.terminated
        values = torch.stack(self._stat_values(), 1)
        w = alive.float()
        sums = (values * w[:, None]).sum(0)
        self._stat_sums = sums if self._stat_sums is None else self._stat_sums + sums
        self._stat_count += float(w.sum())
        self._fell_count += float((~alive).sum())

    def close_iteration_stats(self):
        """Means over the decisions since the last call; falls per decision."""
        if self._stat_sums is None:
            return
        count = max(self._stat_count, 1.0)
        for key, value in zip(self.stat_names, self._stat_sums.tolist()):
            setattr(self.stats, key, value / count)
        self.stats.falls = self._fell_count / (count + self._fell_count)
        self._stat_sums, self._stat_count, self._fell_count = None, 0.0, 0.0


class Go2OscTriangleRunner(HierarchicalRunner):
    """HierarchicalRunner that also logs the high level's means of each iteration
    (env.stats: the three scores, settings change, the settings, falls)."""

    low_level_actor_class = SymActor

    def _set_up_alg(self):
        super()._set_up_alg()
        update = self.alg.update

        def update_then_close(data):
            result = update(data)
            self.env.close_iteration_stats()
            return result

        self.alg.update = update_then_close

    def update_rewards_dict(self, rewards_dict, step):
        super().update_rewards_dict(rewards_dict, step)
        if step + 1 == self.n_policy_steps:
            self.env.add_stats()

    def set_up_logger(self, dt=None):
        super().set_up_logger(dt)
        logger.register_category("high", self.env.stats, list(vars(self.env.stats)))


RUNNER_CLASSES.setdefault(Go2OscTriangleRunner.__name__, Go2OscTriangleRunner)
