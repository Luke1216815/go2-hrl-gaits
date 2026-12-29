"""Go2 goal-triangle high level: shapes the oscillators of the frozen go2_osc_low
low level.

Every second the high level sets four oscillator settings. Each leg's oscillator runs at

    rate_i = clock(omega, stance share)
             - sigma (F_i + k_roll side_i roll + k_pitch end_i pitch) cos(phase_i) / 2pi

(F_i the foot's load in body weights; side_i +1 left, end_i +1 front;
roll = asin g_y, pitch = asin g_x). With sigma 0 the legs run as pure clocks, as in
the low level's training, and the tilt gains do nothing. There are no per-leg
offsets: the gait comes from the oscillators and the body. The stance share sits at
the middle of the low level's speed-dependent band.

Actions (4, in [-1, 1]): omega (fraction of the low level's speed band), sigma, k_roll,
k_pitch, each mapped linearly onto its range (high.sigma_min to high.sigma_max for
sigma, 0 to the maximum for the others). A new setting glides in linearly over the
second, as the low level only ever saw its step frequency change over at least 1 s.

Each of the second's 100 steps starts with the low level's action. After the step, the
settings move on, then the commanded speed, and then the pushes come.

Reward terms, one value per second each, chosen and weighted by critic.reward.weights in
the runner config:
    speed  = exp(-|v - v_cmd| / v_cmd)    v the mean body velocity of the second
    energy = m g v_x / battery power      (1 / CoT: distance per energy)
    steady = exp(-shake / v_x)            shake = rms(v_z, L roll rate, L pitch rate)
    triangle = speed^w1 energy^w2 steady^w3
with v_x the actual forward speed (at least 1 mm/s), so energy and steadiness count per
metre travelled and standing still scores 0 on both; L = body_length. The triangle
weights w are each robot's own (one point of the triangle per episode, an input), while
critic.reward.weights are the same for every robot. The default reward is triangle
alone. A second with a fall earns nothing, and the fall ends the episode.

Inputs: any of the states below, chosen and ordered by actor.obs and critic.obs in the
runner config. They are refreshed after every second and every reset.
    speed_command (1)         commanded speed now
    v_mean (2)                measured v_x, v_y, mean of the last second
    weights (3)               goal weights: speed, energy, steady
    clock_cos, clock_sin (3)  clock timing: lags of three legs behind the first
    feet_cos, feet_sin (3)    feet timing: the same lags, from the foot contacts of the
                              last feet_window_s
    tilt_mean, tilt_swing (2) roll and pitch over the last second: mean and swing
    settings_obs (4)          the current settings, each scaled to [-1, 1]
"""

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from gym import GYM_ROOT_DIR
from gym.envs.base.task_skeleton import TaskSkeleton
from gym.envs.go2.go2_osc_low import Go2OscLow, tegotae_rate
from gym.envs.go2.go2_osc_low_config import Go2OscLowRunnerCfg
from gym.envs.go2.go2_osc_sym import SymActor
from gym.utils import masked_update
from gym.utils.helpers import class_to_dict
from learning.runners import RUNNER_CLASSES, OnPolicyRunner
from learning.runners.on_policy_runner import logger

MIN_SPEED = 1e-3  # [m/s] keeps the per-metre scores finite when the robot stops


class FrozenLowLevel:
    """The trained low level: robot observations -> joint targets, no learning."""

    def __init__(self, path, device):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"No go2_osc_low checkpoint at {path}")
        cfg = class_to_dict(Go2OscLowRunnerCfg.actor)
        self.obs = cfg["obs"]
        state = torch.load(path, weights_only=True, map_location="cpu")
        state = state["actor_state_dict"]
        width = state["NN.0.weight"].shape[1]
        with torch.random.fork_rng(devices=[]):  # leave the random stream as it is
            self.actor = SymActor(width, 12, **cfg).to(device)
        self.actor.load_state_dict(state, strict=True)
        self.actor.requires_grad_(False)
        self.actor.eval()

    @torch.no_grad()
    def actions(self, robot):
        return self.actor.act_inference(robot.get_states(self.obs))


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


def settings_from_action(action, top, bottom=0.0):
    """Actions in [-1, 1] (n, 4) -> settings from bottom to top (n, 4)."""
    return bottom + (top - bottom) * (action.clamp(-1, 1) + 1) / 2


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


class Go2OscTiltLow(Go2OscLow):
    """The low level's robot with the body tilt added to the load feedback."""

    draw_targets = None  # the high level's, called where a robot draws its commands

    def _resample_commands(self, command_mask):
        if self.draw_targets is not None:
            self.draw_targets(command_mask)

    def _init_buffers(self):
        super()._init_buffers()
        n, dev = self.num_envs, self.device
        feet = [name.split("_")[0] for name in self.robot_layout.body_groups["feet"]]
        self.leg_side = torch.tensor(
            [1.0 if f[1] == "L" else -1.0 for f in feet], device=dev
        )
        self.leg_end = torch.tensor(
            [1.0 if f[0] == "F" else -1.0 for f in feet], device=dev
        )
        self.k_roll = torch.zeros(n, 1, device=dev)
        self.k_pitch = torch.zeros(n, 1, device=dev)
        self.tilt_gravity = self.projected_gravity.clone()

    def _post_decimation_step(self):
        self.tilt_gravity = self.projected_gravity  # held for the next control step
        super()._post_decimation_step()

    def _refresh_base_velocities(self, reset_mask):
        super()._refresh_base_velocities(reset_mask)
        masked_update(self.tilt_gravity, self.projected_gravity, reset_mask)

    def _osc_rate(self):
        g = self.tilt_gravity
        roll = torch.asin(g[:, 1:2].clamp(-1, 1))
        pitch = torch.asin(g[:, 0:1].clamp(-1, 1))
        load = (
            self.load_sensed
            + self.k_roll * self.leg_side * roll
            + self.k_pitch * self.leg_end * pitch
        )
        return tegotae_rate(
            self.osc_phase,
            self.osc_omega,
            self.osc_duty,
            self.drift,
            self.fb_gain,
            load,
        )


class Go2OscTriangle(TaskSkeleton):
    robot_class = Go2OscTiltLow
    num_actions = 4
    stat_names = (  # per-decision means of each iteration (logged), plus falls
        "speed",
        "energy",
        "steady",
        "change",
        "omega_frac",
        "sigma",
        "k_roll",
        "k_pitch",
    )

    def __init__(self, cfg, device, headless, backend):
        self.cfg = cfg
        h = cfg.high
        high_hz, low_hz = cfg.control.ctrl_frequency, h.low_frequency_hz
        if low_hz % high_hz or cfg.control.desired_sim_frequency % low_hz:
            raise ValueError("High, low and physics frequencies must divide exactly")
        self.low_steps = int(low_hz // high_hz)
        self.low_dt = 1.0 / low_hz
        path = Path(h.low_level_checkpoint)
        if not path.is_absolute():
            path = Path(GYM_ROOT_DIR) / path
        self.low_policy = FrozenLowLevel(path, device)
        rc = copy.deepcopy(cfg)
        rc.control.ctrl_frequency = low_hz
        rc.control.ctrl_dt = self.low_dt
        rc.control.decimation = int(cfg.control.desired_sim_frequency // low_hz)
        rc.sim_dt = 1.0 / cfg.control.desired_sim_frequency
        rc.env.episode_length_s = 1e9
        rc.commands.resampling_time = 1e9
        self.robot = self.robot_class(rc, device, headless, backend)
        r = self.robot
        r.redraw_osc = False  # the high level sets the oscillators
        r.redraw_offsets = False  # no per-leg drift
        r.use_disturbances = False  # nominal robot; pushes below
        r.duty_frac[:] = 0.5  # middle of the stance-share band
        r.draw_targets = self._new_targets
        self._backend = r._backend
        self.leg_order = r.leg_order
        super().__init__(cfg.env.num_envs, device)
        self._parse_cfg(cfg)
        n, dev = self.num_envs, device

        def zeros(*shape):
            return torch.zeros(n, *shape, device=dev)

        self.top = torch.tensor(
            [1.0, h.sigma_max, h.k_roll_max, h.k_pitch_max], device=dev
        )
        self.bottom = torch.tensor([0.0, h.sigma_min, 0.0, 0.0], device=dev)
        self.high_action = zeros(self.num_actions)
        self.settings = zeros(4)  # omega fraction, sigma, k_roll, k_pitch
        self.change = zeros()  # settings change of the last decision [action units]
        self.heading0 = zeros()  # [rad] heading held when high.heading_gain > 0
        self.weights = zeros(3)
        self.scores = zeros(3)  # speed, energy, steady of the last second
        self.goal_reward = zeros()  # the scores combined with the robot's weights
        self.target = zeros()
        self.hold_timer = torch.zeros(n, dtype=torch.long, device=dev)
        self.push_on = torch.zeros(n, dtype=torch.bool, device=dev)
        self.push_timer = torch.zeros(n, dtype=torch.long, device=dev)
        self.weight = r.weight
        # measured over the last second (inputs)
        self.v_mean = zeros(2)
        self.v_cmd = zeros()
        self.tilt_mean = zeros(2)
        self.tilt_swing = zeros(2)
        self.stride_hz = zeros()  # oscillators' mean rate over the last second
        feet_steps = max(2, round(h.feet_window_s / self.low_dt))
        self.feet = zeros(4, feet_steps)
        self.feet_t = torch.zeros(feet_steps, device=dev)
        self.feet_i = 0
        self.clock = 0.0
        self.stats = SimpleNamespace(**dict.fromkeys(self.stat_names + ("falls",), 0.0))
        self._stat_sums = None
        self._stat_count = 0.0
        self._fell_count = 0.0
        self.reset()

    @property
    def dof_state(self):
        return self.robot.dof_state

    @property
    def torques(self):
        return self.robot.torques

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def _seconds(self, interval, k):
        lo, hi = interval
        return ((lo + (hi - lo) * self._rand(k)) / self.low_dt).long()

    # ----- world -----
    def _new_targets(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        lo, hi = self.cfg.commands.ranges.lin_vel_x
        self.target[mask] = lo + (hi - lo) * self._rand(k)
        self.hold_timer[mask] = self._seconds(self.cfg.high.speed_hold_s, k)

    def _command_step(self):
        """Commanded speed glides to its target at the low level's acceleration. With
        high.heading_gain > 0 the turn-rate command holds the start heading
        (gain x heading error, at most high.heading_max), a command the low level
        trained on; else it is 0."""
        cmd = self.robot.commands
        step = self.cfg.commands.accel * self.low_dt
        cmd[:, 0] += (self.target - cmd[:, 0]).clamp(-step, step)
        cmd[:, 1:] = 0.0
        h = self.cfg.high
        if h.heading_gain > 0:
            err = (
                torch.remainder(self.heading0 - self.heading() + math.pi, 2 * math.pi)
                - math.pi
            )
            cmd[:, 2] = (h.heading_gain * err).clamp(-h.heading_max, h.heading_max)
        self.hold_timer -= 1
        self._new_targets(self.hold_timer <= 0)

    def heading(self):
        """Yaw of the body [rad] (root quaternion x, y, z, w)."""
        x, y, z, w = self.robot.root_states[:, 3:7].unbind(1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _push_step(self):
        """Velocity kicks as the low level's training pushes (uniform per axis)."""
        d = self.cfg.disturbances
        self.push_timer -= 1
        due = self.push_on & (self.push_timer <= 0)
        k = int(due.sum())
        if k == 0:
            return
        r = self.robot
        r.root_states[due, 7:9] += d.push_speed * (2 * self._rand(k, 2) - 1)
        r._backend.set_all_root_states()
        self.push_timer[due] = self._seconds(d.push_interval_s, k)

    def _apply_settings(self):
        r, s = self.robot, self.settings
        r.omega_frac[:, 0] = s[:, 0]
        r.fb_gain[:, 0] = s[:, 1]
        r.k_roll[:, 0] = s[:, 2]
        r.k_pitch[:, 0] = s[:, 3]
        r._update_omega()

    # ----- step -----
    def _goal(self, start):
        """Settings at the end of this second."""
        return settings_from_action(self.high_action, self.top, self.bottom)

    def _before_second(self):
        """Called before the low-level steps of a second."""

    def _after_low_step(self, r):
        """Called after every low-level step."""

    def check_exit(self):
        """Playback: the viewer and its exit key belong to the low-level robot."""
        self.robot.check_exit()

    @torch.no_grad()
    def step(self):
        self._reset_buffers()
        r = self.robot
        start = self.settings.clone()
        goal = self._goal(start)
        self.change = ((goal - start) * 2 / (self.top - self.bottom)).abs().mean(1)
        self._before_second()
        acc = torch.zeros(self.num_envs, 10, device=self.device)
        fell = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for j in range(1, self.low_steps + 1):
            actions = self.low_policy.actions(r)
            actions[fell] = 0.0
            r.set_states(["dof_pos_target"], actions)
            r.step()
            fell |= r.terminated
            acc += self._measure(r)
            self.settings = start + (goal - start) * (j / self.low_steps)
            self._apply_settings()
            self._after_low_step(r)
            self._command_step()
            self._push_step()
            r._update_omega()
            r._refresh_osc_obs()
        self._finish_second(acc, self.low_steps)
        self.terminated |= fell
        self.episode_length_buf += 1
        self.timed_out = (self.episode_length_buf >= self.max_episode_length) & ~fell
        self._add_stats(~fell)
        self._refresh_obs()

    def randomize_commands_and_pushes(self):
        pass  # step() still changes the speed and pushes, 100 times a second

    def _measure(self, r):
        """One low-level step's samples: v_x, v_y, command, battery power, shake^2,
        roll, pitch, roll^2, pitch^2, oscillator rate (mean over the legs); also fills
        the feet record."""
        g = r.projected_gravity
        roll = torch.asin(g[:, 1].clamp(-1, 1))
        pitch = torch.asin(g[:, 0].clamp(-1, 1))
        length = self.cfg.high.body_length
        rates = r.base_ang_vel[:, :2].square().sum(1)
        shake = r.root_states[:, 9].square() + length**2 * rates
        newton = torch.linalg.vector_norm(r.contact_forces[:, r.feet_indices], dim=-1)
        down = (newton > r.cfg.reward_settings.contact * r.weight).float()
        self.clock += self.low_dt
        self.feet[:, :, self.feet_i] = down[:, self.leg_order]
        self.feet_t[self.feet_i] = self.clock
        self.feet_i = (self.feet_i + 1) % self.feet.shape[2]
        return torch.stack(
            [
                r.base_lin_vel[:, 0],
                r.base_lin_vel[:, 1],
                r.commands[:, 0],
                r.batt_power_sum,
                shake,
                roll,
                pitch,
                roll.square(),
                pitch.square(),
                r.osc_rate.mean(1),
            ],
            1,
        )

    def _finish_second(self, acc, samples):
        acc = acc / samples
        self.v_mean = acc[:, 0:2]
        self.v_cmd = acc[:, 2]
        log_s = log_scores(
            self.v_mean, self.v_cmd, acc[:, 3] / self.weight, acc[:, 4].sqrt()
        )
        self.scores = log_s.exp()
        self.goal_reward = triangle_reward(log_s, self.weights)
        self.tilt_mean = acc[:, 5:7]
        self.tilt_swing = (acc[:, 7:9] - self.tilt_mean.square()).clamp(min=0).sqrt()
        self.stride_hz = acc[:, 9]

    def _refresh_obs(self):
        """Refresh the inputs that are computed from other states. Call it after
        writing to those states directly."""
        r = self.robot
        clock = 2 * math.pi * phase_lags(r.osc_phase, self.leg_order)
        feet, _ = first_harmonic_lags(
            self.feet, self.feet_t, self.stride_hz.clamp(min=0.8)
        )
        feet = 2 * math.pi * feet
        self.speed_command = r.commands[:, :1].clone()
        self.clock_cos, self.clock_sin = torch.cos(clock), torch.sin(clock)
        self.feet_cos, self.feet_sin = torch.cos(feet), torch.sin(feet)
        span = self.top - self.bottom
        self.settings_obs = 2 * (self.settings - self.bottom) / span - 1

    # ----- reset -----
    def reset(self):
        self.to_be_reset.fill_(True)
        self._reset_idx(self.to_be_reset)
        self._before_second()
        start = torch.zeros(self.num_envs, 10, device=self.device)
        start[:, 0:2] = self.v_mean
        start[:, 2] = self.robot.commands[:, 0]
        start[:, 9] = self.stride_hz
        self.robot.step()
        start += self._measure(self.robot)
        self._after_low_step(self.robot)
        self._finish_second(start, samples=2)
        self._refresh_obs()
        self.episode_length_buf[:] = 0

    def _reset_idx(self, reset_mask):
        r, h, m = self.robot, self.cfg.high, reset_mask
        r._reset_idx(m)
        k = int(m.sum())
        if k == 0:
            return
        self.heading0[m] = self.heading()[m]
        r.commands[m, 0] = self.target[m]
        r.commands[m, 1:] = 0.0
        self.push_on[m] = self._rand(k) < h.push_prob
        self.push_timer[m] = self._seconds(self.cfg.disturbances.push_interval_s, k)
        self.weights[m] = sample_weights(k, h.corner_prob, self.device)
        self.settings[m] = self.bottom
        self.settings[m, 0] = 0.5  # middle of the step-frequency band
        self.high_action[m] = 0.0
        self._apply_settings()
        r._refresh_osc_obs()
        self.v_mean[m] = r.base_lin_vel[m, :2]
        self.tilt_mean[m] = 0.0
        self.tilt_swing[m] = 0.0
        self.stride_hz[m] = r.osc_omega[m, 0]
        self.feet[m] = 0.0
        self.scores[m] = 0.0
        self.goal_reward[m] = 0.0
        self.change[m] = 0.0
        self._reset_extra(m)
        self.episode_length_buf[m] = 0
        self.to_be_reset[m] = False
        self._refresh_obs()

    def _reset_extra(self, mask):
        """Resets of subclass buffers."""

    # ----- learning -----
    def set_states(self, state_list, values):
        super().set_states(state_list, values)
        self.high_action = self.high_action.clamp(-1, 1)

    def _reward_triangle(self):
        return self.goal_reward

    def _reward_speed(self):
        return self.scores[:, 0]

    def _reward_energy(self):
        return self.scores[:, 1]

    def _reward_steady(self):
        return self.scores[:, 2]

    def _reward_termination(self):
        # Called once by the runner with weight 0; a fall ends the episode.
        return -torch.ones(self.num_envs, device=self.device)

    def _stat_values(self):
        """This decision's values of stat_names, (n,) each."""
        return [*self.scores.unbind(1), self.change, *self.settings.unbind(1)]

    def _add_stats(self, alive):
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


class Go2OscTriangleRunner(OnPolicyRunner):
    """OnPolicyRunner that also logs the high level's means of each iteration
    (env.stats: the three scores, settings change, the settings, falls)."""

    def _set_up_alg(self):
        super()._set_up_alg()
        update = self.alg.update

        def update_then_close(data):
            result = update(data)
            self.env.close_iteration_stats()
            return result

        self.alg.update = update_then_close

    def burn_in_normalization(self, *args, **kwargs):
        super().burn_in_normalization(*args, **kwargs)
        self.env.close_iteration_stats()  # so that they describe the rollout alone

    def set_up_logger(self, dt=None):
        super().set_up_logger(dt)
        logger.register_category("high", self.env.stats, list(vars(self.env.stats)))


RUNNER_CLASSES.setdefault(Go2OscTriangleRunner.__name__, Go2OscTriangleRunner)
