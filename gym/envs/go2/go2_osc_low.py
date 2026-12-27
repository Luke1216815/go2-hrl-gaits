"""Go2 low level with one phase oscillator per leg (task go2_osc_low).

Oscillators. Each leg i has a phase in [0, 2 pi): swing in [0, pi), stance in
[pi, 2 pi). It advances at

    rate_i = clock(omega, stance share) + drift_i - sigma F_i cos(phase_i) / 2 pi   [Hz]

with clock = omega / (2 (1 - stance share)) in swing and omega / (2 stance share) in
stance, F_i the foot's load in body weights, and sigma the load feedback gain
(Tegotae). The legs are not coupled to each other. The low level is trained with
sigma = 0 (pure clocks); the high levels set omega, sigma and the body-tilt gains.

Training timing. Each episode draws a goal for the leg lags (LF, RH, LH behind RF),
uniformly over all timings, and starts there; a new goal follows every
osc.offset_redraw_s. Per-leg drifts steer the lags to the goal and hold them. The
step frequency (as a fraction of a speed-dependent band), the stance share (as a
fraction of its band) and the commanded speed glide between random values.

Robustness. Pushes, steady shoves, payload, motor strength and a weak leg, control
delay, foot-load sensing gain and noise, a gravity-sensor bias, PD-gain and friction
randomisation; all ramp in over robust.curriculum_iters.

Reward. Each foot follows its own oscillator: gait_match (contact against the
clock's stance), touchdown (phase error at each touchdown) and foot_height (the
swing foot at the clock's height). Speed, turn rate,
tilt and height are read over exactly one stride, so no steady gait is favoured.
Body-motion terms ramp in over reward_settings.body_ramp. Energy and torque are not
rewarded.

Training schedule (Go2OscLowRunner): iterations 1-3000 learn with learned action
noise and an entropy bonus; from 3001 the noise is fixed at 0.3, the entropy bonus
is off, the timing weights triple and the pushes grow ("sharpen").

Actor inputs (119): body velocity and turn rate, gravity direction (with sensor
bias), commands, joint positions, velocities and targets, oscillator cos and sin,
leg rates, stance share, sensed foot loads, and two steps of joint and turn-rate
history. Actions: 12 joint targets (PD). The actor is left-right symmetric
(go2_osc_sym.py).
"""

import math

import torch

from gym.envs.base.legged_robot import LeggedRobot
from gym.envs.go2.go2_osc_sym import Go2SymRunner
from gym.utils import masked_update
from gym.utils.torch_quat import quat_apply
from learning.runners import RUNNER_CLASSES

BATT_HEAT = 0.3  # motor heat coefficient for battery power [W / (N m)^2]
STRIDE_MAX = 128  # control steps kept for one-stride means (one stride at 1 Hz = 100)


def glide(x, goal, step):
    """Move x toward goal by at most step."""
    return x + torch.maximum(torch.minimum(goal - x, step), -step)


def ramp(iteration, start_iter, end_iter, start_value):
    """start_value until start_iter, rising linearly to 1 at end_iter."""
    t = min(max((iteration - start_iter) / (end_iter - start_iter), 0.0), 1.0)
    return start_value + (1.0 - start_value) * t


def omega_band(vx, omega_limits, cycle_length):
    """Step-frequency band (lo, hi) [Hz] at speed vx: stride lengths within
    cycle_length [m], frequencies within omega_limits, at least 0.5 Hz wide."""
    lo_lim, hi_lim = omega_limits
    short, long = cycle_length
    lo = (vx / long).clamp(lo_lim, hi_lim - 0.5)
    hi = torch.maximum((vx / short).clamp(max=hi_lim), lo + 0.5)
    return lo, hi


def duty_band(vx, omega, duty_range, sweep):
    """Stance-share band (lo, hi) at speed vx and step frequency omega: hi keeps
    the foot's travel on the ground, vx * stance / omega, within sweep [m], but
    never below 0.5 nor above duty_range[1]; lo = duty_range[0]."""
    lo, hi = duty_range
    top = (sweep * omega / vx.clamp(min=1e-3)).clamp(min=0.5, max=hi)
    return torch.full_like(top, lo), top


def tegotae_rate(phase, omega, duty, drift, gain, load):
    """Phase rate [Hz]: stance-share clock plus drift minus load feedback."""
    swing = phase < math.pi
    base = torch.where(swing, omega / (2 * (1 - duty)), omega / (2 * duty))
    return base + drift - gain * load * torch.cos(phase) / (2 * math.pi)


class Go2OscLow(LeggedRobot):
    training_iteration = 0  # set by Go2OscLowRunner before each rollout

    def _init_buffers(self):
        super()._init_buffers()
        n, dev = self.num_envs, self.device

        def zeros(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=dev, dtype=dtype)

        # oscillators
        self.osc_phase = zeros(4)
        self.osc_omega = torch.ones(n, 1, device=dev)
        self.osc_duty = torch.full((n, 1), 0.5, device=dev)
        self.osc_rate = zeros(4)
        self.osc_cos = torch.ones(n, 4, device=dev)
        self.osc_sin = zeros(4)
        self.leg_frequency = torch.ones(n, 4, device=dev)
        self.fb_gain = zeros(1)
        self.drift = zeros(4)
        self.load_sensed = zeros(4)
        # training timing: goals and glide steps
        self.omega_frac = torch.full((n, 1), 0.5, device=dev)
        self.duty_frac = torch.full((n, 1), 0.5, device=dev)
        self.frac_goal, self.frac_step = self.omega_frac.clone(), zeros(1)
        self.duty_goal, self.duty_step = torch.full((n, 1), 0.5, device=dev), zeros(1)
        self.lag_goal = zeros(3)
        self.lag_tau = torch.ones(n, 1, device=dev)
        self.cmd_target = zeros(1)
        self.osc_timer = zeros(dtype=torch.long)
        self.offset_timer = zeros(dtype=torch.long)
        # disturbances
        self.motor_strength = torch.ones(n, self.num_actuators, device=dev)
        self.payload_kg = zeros()
        self.payload_offset = zeros(3)
        self.payload_on = False
        self.shove_force = zeros(3)
        self.shove_timer = zeros(dtype=torch.long)
        self.shove_left = zeros(dtype=torch.long)
        self.change_timer = zeros(dtype=torch.long)
        self.push_timer = zeros(dtype=torch.long)
        self.delay = zeros(dtype=torch.long)
        self.target_old, self.target_new = zeros(12), zeros(12)
        self._substep = 0
        self.load_gain = torch.ones(n, 4, device=dev)
        self.gravity_bias = zeros(3)
        self.p_nominal, self.d_nominal = self.p_gains.clone(), self.d_gains.clone()
        # observations
        self.actions = zeros(self.num_actuators)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_actions2 = torch.zeros_like(self.actions)
        self.gravity_obs = zeros(3)
        self.foot_load_obs = zeros(4)
        self.prev1, self.prev2 = zeros(27), zeros(27)  # joint pos, joint vel, ang vel
        self.dof_pos_hist, self.dof_vel_hist = zeros(24), zeros(24)
        self.ang_vel_hist = zeros(6)
        self.foot_load = zeros(4)
        self.yaw_avg = zeros(1)
        self.privileged = zeros(47)
        # per control step sums and one-stride means
        self.batt_power_sum = zeros()
        self.body_contact_max = zeros()
        self.foot_slip = zeros()
        self.foot_height_sum = zeros()
        self.match_sum = zeros()
        self.td_score = zeros(4)
        self.td_since = zeros(4)  # clock cycles since the last touchdown
        self.td_air = zeros(4)  # time in the air [s]
        self.stride_buf = zeros(STRIDE_MAX, 6)  # vx, vy, yaw rate, gx, gy, height
        self.stride_mean = zeros(6)
        self.stride_ptr = 0
        self.stride_slot = torch.arange(STRIDE_MAX, device=dev)

        self.weight = 9.81 * self._backend.link_mass[0].sum().item()
        self.hip_indices = torch.tensor(
            [i for i, name in enumerate(self.actuated_dof_names) if "hip" in name],
            device=dev,
        )
        self.body_contact_indices = self.termination_contact_indices
        feet = list(self.robot_layout.body_groups["feet"])
        self.leg_order = [feet.index(name) for name in self.cfg.osc.leg_order]
        bodies = list(self._backend.body_names)
        calves = [bodies.index(name.replace("foot", "calf")) for name in feet]
        self.calf_ids = torch.tensor(calves, device=dev)  # same leg order as the feet
        # The high levels switch these off and set the oscillators themselves.
        self.redraw_osc = True  # training timing of omega, sigma, stance share
        self.redraw_offsets = True  # lag goals and per-leg drift
        self.use_disturbances = True

    # ----- helpers -----
    def _rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def _timer(self, interval, k):
        a, b = interval
        return ((a + (b - a) * self._rand(k)) / self.dt).long()

    def _glide_steps(self, k):
        a, b = self.cfg.osc.glide_s
        return ((a + (b - a) * self._rand(k, 1)) / self.dt).clamp(min=1.0)

    def _iteration(self):
        """Training iteration, from the control steps taken."""
        return self.common_step_counter / self.cfg.robust.steps_per_iter

    def level(self):
        """Disturbance strength in [0, 1], ramped over robust.curriculum_iters."""
        r = self.cfg.robust
        return min(
            1.0, self.common_step_counter / (r.curriculum_iters * r.steps_per_iter)
        )

    def top_speed(self, full):
        """Highest commanded speed: rises from commands.speed_curriculum[0] to full
        by iteration commands.speed_curriculum[1] (training only)."""
        if not self.redraw_osc:
            return full
        start, end_iter = self.cfg.commands.speed_curriculum
        return start + (full - start) * min(1.0, self._iteration() / end_iter)

    def osc_lags(self):
        """Lags of LF, RH, LH behind RF [cycles]."""
        ref, others = self.leg_order[0], self.leg_order[1:]
        lag = self.osc_phase[:, ref : ref + 1] - self.osc_phase[:, others]
        return torch.remainder(lag / (2 * math.pi), 1.0)

    # ----- oscillators -----
    def _osc_rate(self):
        return tegotae_rate(
            self.osc_phase,
            self.osc_omega,
            self.osc_duty,
            self.drift,
            self.fb_gain,
            self.load_sensed,
        )

    def _refresh_osc_obs(self):
        self.osc_cos = torch.cos(self.osc_phase)
        self.osc_sin = torch.sin(self.osc_phase)
        self.leg_frequency = self._osc_rate()

    def _update_omega(self):
        """Step frequency and stance share from their fractions of their bands."""
        o, vx = self.cfg.osc, self.commands[:, :1].abs()
        lo, hi = omega_band(vx[:, 0], o.omega_limits, o.cycle_length)
        self.osc_omega[:, 0] = lo + (hi - lo) * self.omega_frac[:, 0]
        dlo, dhi = duty_band(vx, self.osc_omega, o.duty_range, o.duty_sweep)
        self.osc_duty[:] = dlo + (dhi - dlo) * self.duty_frac

    # ----- training timing -----
    def _resample_commands(self, command_mask):
        k = int(command_mask.sum())
        if k == 0:
            return
        lo, hi = self.command_ranges["lin_vel_x"]
        hi = self.top_speed(hi)
        self.cmd_target[command_mask, 0] = lo + (hi - lo) * self._rand(k)
        self.commands[command_mask, 1] = 0.0
        top = self.cfg.commands.ranges.yaw_vel
        yaw = top * (2 * self._rand(k) - 1)
        straight = self._rand(k) < self.cfg.commands.straight_prob
        self.commands[command_mask, 2] = torch.where(straight, 0.0, yaw)
        if self.redraw_osc:
            self._draw_omega(command_mask)

    def _draw_omega(self, mask):
        """New goals for the step frequency and stance share (as fractions of their
        bands), reached by gliding."""
        k = int(mask.sum())
        if k == 0:
            return
        o = self.cfg.osc
        steps = self._glide_steps(k)
        self.frac_goal[mask] = self._rand(k, 1)
        self.duty_goal[mask] = self._rand(k, 1)
        for x, goal, step in (
            (self.omega_frac, self.frac_goal, self.frac_step),
            (self.duty_frac, self.duty_goal, self.duty_step),
        ):
            step[mask] = (goal[mask] - x[mask]).abs() / steps
        self.osc_timer[mask] = self._timer(o.omega_redraw_s, k)

    def _draw_offsets(self, mask):
        """New lag goal, uniform over all timings, and the time to steer to it."""
        k = int(mask.sum())
        if k == 0:
            return
        o = self.cfg.osc
        self.lag_goal[mask] = self._rand(k, 3)
        a, b = o.glide_s
        self.lag_tau[mask] = a + (b - a) * self._rand(k, 1)
        self.offset_timer[mask] = self._timer(o.offset_redraw_s, k)

    def _steer(self):
        """Per-leg drift that moves the lags to the goal with time constant lag_tau:
        e = lag error [cycles], drift_RF = sum(e) / (4 tau), drift_j = drift_RF
        - e_j / tau (zero mean, so the mean step frequency stays omega), all four
        scaled down together so none exceeds drift_hz."""
        e = torch.remainder(self.lag_goal - self.osc_lags() + 0.5, 1.0) - 0.5
        ref = e.sum(1, keepdim=True) / (4 * self.lag_tau)
        drift = ref.expand(-1, 4).clone()
        drift[:, self.leg_order[1:]] = ref - e / self.lag_tau
        top = drift.abs().amax(1, keepdim=True).clamp(min=1e-9)
        return drift * (self.cfg.osc.drift_hz / top).clamp(max=1.0)

    # ----- disturbances -----
    def _draw_body(self, mask):
        """Motor strength (with a possible weak leg) and payload."""
        k = int(mask.sum())
        d, lv = self.cfg.disturbances, self.level()
        lo, hi = d.motor_strength
        lo, hi = 1 + lv * (lo - 1), 1 + lv * (hi - 1)
        strength = lo + (hi - lo) * self._rand(k, 12)
        p, weak_lo = d.weak_leg
        weak = self._rand(k) < p * lv
        leg = (4 * self._rand(k)).long().clamp(max=3)
        scale = weak_lo + (1 - weak_lo) * self._rand(k)
        joint = torch.arange(12, device=self.device)[None] // 3 == leg[:, None]
        sel = joint & weak[:, None]
        strength[sel] *= scale[:, None].expand(k, 12)[sel]
        self.motor_strength[mask] = strength
        lo, hi = d.payload_kg
        x, y = d.payload_offset
        self.payload_kg[mask] = lv * (lo + (hi - lo) * self._rand(k))
        self.payload_offset[mask] = (2 * self._rand(k, 3) - 1) * torch.tensor(
            [x, y, 0.0], device=self.device
        )
        self.payload_on = True

    def _draw_disturbances(self, mask):
        k = int(mask.sum())
        if k == 0 or not self.use_disturbances:
            return
        d, r, lv = self.cfg.disturbances, self.cfg.robust, self.level()
        self._draw_body(mask)
        self.push_timer[mask] = self._timer(d.push_interval_s, k)
        self.shove_force[mask] = 0.0
        self.shove_left[mask] = 0
        self.shove_timer[mask] = self._timer(r.shove_interval_s, k)
        self.change_timer[mask] = self._timer(r.change_s, k)
        top = int(round(lv * r.delay_substeps))
        self.delay[mask] = torch.randint(0, top + 1, (k,), device=self.device)
        a, b = r.load_gain
        self.load_gain[mask] = 1 + lv * (a + (b - a) * self._rand(k, 4) - 1)
        bias = lv * r.tilt_bias * (2 * self._rand(k, 3) - 1)
        bias[:, 2] = 0.0
        self.gravity_bias[mask] = bias

    def _push(self, mask):
        """Velocity kick, uniform per horizontal axis."""
        k = int(mask.sum())
        if k == 0:
            return
        d = self.cfg.disturbances
        self.root_states[mask, 7:9] += (
            self.level() * d.push_speed * (2 * self._rand(k, 2) - 1)
        )
        self._backend.set_all_root_states()
        self.push_timer[mask] = self._timer(d.push_interval_s, k)

    def _update_disturbances(self):
        """Steady shoves on the body, and new motor strength and payload every
        robust.change_s."""
        r = self.cfg.robust
        self.shove_left -= 1
        self.shove_force[self.shove_left <= 0] = 0.0
        self.shove_timer -= 1
        start = self.shove_timer <= 0
        k = int(start.sum())
        if k:
            angle = 2 * math.pi * self._rand(k)
            size = self.level() * r.shove_n * self._rand(k)
            self.shove_force[start, 0] = size * torch.cos(angle)
            self.shove_force[start, 1] = size * torch.sin(angle)
            self.shove_left[start] = self._timer(r.shove_s, k)
            self.shove_timer[start] = (
                self._timer(r.shove_interval_s, k) + self.shove_left[start]
            )
        self.change_timer -= 1
        change = self.change_timer <= 0
        k = int(change.sum())
        if k:
            self._draw_body(change)
            self.change_timer[change] = self._timer(r.change_s, k)

    def _apply_payload(self):
        force = torch.zeros(self.num_envs, 3, device=self.device)
        force[:, 2] = -9.81 * self.payload_kg
        lever = quat_apply(self.base_quat, self.payload_offset)
        torque = torch.cross(lever, force, dim=1)
        wrench = torch.cat([force + self.shove_force, torque], 1)
        self._backend.set_root_wrench(wrench)

    # ----- step -----
    def _pre_decimation_step(self):
        clip = self.cfg.control.action_clip * self.scales["dof_pos_target"]
        self.dof_pos_target.clamp_(-clip, clip)
        self.last_actions2.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.actions.copy_(self.dof_pos_target / self.scales["dof_pos_target"])
        for x in (
            self.batt_power_sum,
            self.body_contact_max,
            self.foot_load,
            self.foot_load_obs,
            self.foot_slip,
            self.foot_height_sum,
            self.match_sum,
        ):
            x.zero_()
        self.target_new.copy_(self.dof_pos_target)
        self._substep = 0

    def _pre_compute_torques(self):
        if self.payload_on:
            self._apply_payload()
        late = (self._substep < self.delay)[:, None]  # control delay
        self.dof_pos_target.copy_(torch.where(late, self.target_old, self.target_new))
        self._substep += 1

    def _compute_torques(self):
        return super()._compute_torques() * self.motor_strength

    def _post_physics_step(self):
        rs, r = self.cfg.reward_settings, self.cfg.robust
        decim = self.cfg.control.decimation
        sim_dt = self.dt / decim
        newton = torch.linalg.vector_norm(
            self.contact_forces[:, self.feet_indices], dim=-1
        )
        contact = newton > rs.contact * self.weight
        load = (newton / self.weight).clamp(max=1.0)

        # timing terms, from the phase before this step's update
        phase = self.osc_phase
        stance = (phase >= math.pi).float()
        d = self.osc_duty.expand_as(phase).clamp(0.05, 0.95)
        c = contact.float()
        match = stance * c / d + (1 - stance) * (1 - c) / (1 - d) - 1
        self.match_sum += match.mean(1) / decim
        down = contact & (self.td_air >= rs.td_air_s)
        err = torch.remainder(phase / (2 * math.pi) - 0.5 + 0.5, 1.0) - 0.5
        score = torch.exp(-(err / rs.td_sigma).square())
        self.td_score = torch.where(down, score, self.td_score)
        self.td_since = torch.where(
            down, torch.zeros_like(self.td_since), self.td_since
        )
        self.td_air = torch.where(
            contact, torch.zeros_like(self.td_air), self.td_air + sim_dt
        )
        self.td_since += self._osc_rate() * sim_dt
        self.td_score = torch.where(
            self.td_since > rs.td_miss, torch.zeros_like(self.td_score), self.td_score
        )

        # sensed foot load
        sensed = load
        if r.load_noise > 0 or r.load_gain != [1.0, 1.0]:
            noise = self.level() * r.load_noise * torch.randn_like(load)
            sensed = (load * self.load_gain + noise).clamp(0.0, 1.0)
        self.load_sensed = sensed
        self.foot_load_obs += sensed / decim
        speed = self._rigid_body_lin_vel[:, self.feet_indices, :2].square().sum(-1)
        self.foot_slip += (contact * speed).sum(1) / decim
        height = self._rigid_body_pos[:, self.feet_indices, 2] - rs.foot_radius
        target = rs.foot_lift * torch.sin(phase).clamp(min=0.0)
        fit = torch.exp(-(height - target).square() / rs.foot_height_sigma**2)
        self.foot_height_sum += fit.mean(1) / decim

        super()._post_physics_step()
        self.foot_load += load / decim
        vel = self.dof_vel.index_select(1, self.actuated_dof_indices)
        # battery power (Yang et al. 2021): joint power plus motor heat, no regeneration
        self.batt_power_sum += (
            self.torques * vel + BATT_HEAT * self.torques.square()
        ).clamp(min=0).sum(1) / decim
        body = torch.linalg.vector_norm(
            self.contact_forces[:, self.body_contact_indices], dim=-1
        ).amax(1)
        self.body_contact_max = torch.maximum(self.body_contact_max, body)

        # advance the oscillators
        rate = self._osc_rate()
        if self.cfg.osc.phase_noise > 0:
            rate = rate + self.cfg.osc.phase_noise * torch.randn_like(rate)
        self.osc_rate = rate
        self.osc_phase = torch.remainder(
            self.osc_phase + 2 * math.pi * rate * sim_dt, 2 * math.pi
        )

    def _post_decimation_step(self):
        self.dof_pos_target.copy_(self.target_new)
        self.target_old.copy_(self.target_new)
        if self.redraw_osc:
            step = self.cfg.commands.accel * self.dt
            cmd = self.commands[:, :1]
            self.commands[:, :1] = glide(
                cmd, self.cmd_target, torch.full_like(cmd, step)
            )
            self.omega_frac = glide(self.omega_frac, self.frac_goal, self.frac_step)
            self.duty_frac = glide(self.duty_frac, self.duty_goal, self.duty_step)
            self._update_omega()
        if self.redraw_offsets:
            self.drift = self._steer()

        super()._post_decimation_step()  # counters, gravity, command resampling
        self._refresh_osc_obs()
        if self.redraw_osc:
            self.osc_timer -= 1
            self._draw_omega(self.osc_timer <= 0)
        if self.redraw_offsets:
            self.offset_timer -= 1
            self._draw_offsets(self.offset_timer <= 0)
        if self.use_disturbances:
            self.push_timer -= 1
            self._push(self.push_timer <= 0)
        a = self.dt / self.cfg.reward_settings.yaw_avg_s
        self.yaw_avg += a * (self.base_ang_vel[:, 2:3] - self.yaw_avg)
        if self.use_disturbances:
            self._update_disturbances()
        self._update_history()
        self._update_sensing()

        self.stride_ptr = (self.stride_ptr + 1) % STRIDE_MAX
        self.stride_buf[:, self.stride_ptr] = self._stride_sample()
        steps = self.stride_steps()
        age = torch.remainder(self.stride_ptr - self.stride_slot, STRIDE_MAX)
        inside = (age[None, :] < steps[:, None]).float()
        self.stride_mean = (self.stride_buf * inside[..., None]).sum(1) / steps[:, None]

    def _stride_sample(self):
        return torch.cat(
            [
                self.base_lin_vel[:, :2],
                self.base_ang_vel[:, 2:3],
                self.projected_gravity[:, :2],
                self.base_height[:, :1],
            ],
            1,
        )

    def stride_steps(self):
        """Control steps in one stride of the leg clock."""
        steps = 1.0 / (self.osc_omega[:, 0].clamp(min=0.5) * self.dt)
        return steps.round().clamp(1, STRIDE_MAX)

    def _update_history(self):
        cur = torch.cat([self.dof_pos_obs, self.dof_vel, self.base_ang_vel], 1)
        self.dof_pos_hist = torch.cat([self.prev1[:, :12], self.prev2[:, :12]], 1)
        self.dof_vel_hist = torch.cat([self.prev1[:, 12:24], self.prev2[:, 12:24]], 1)
        self.ang_vel_hist = torch.cat([self.prev1[:, 24:], self.prev2[:, 24:]], 1)
        self.prev2.copy_(self.prev1)
        self.prev1.copy_(cur)

    def _update_sensing(self):
        self.gravity_obs = self.projected_gravity + self.gravity_bias
        friction = self._backend.contact_friction.view(self.num_envs, -1)[:, :1]
        self.privileged = torch.cat(
            [
                friction,
                self.payload_kg[:, None] / 5.0,
                self.payload_offset[:, :2] / 0.1,
                self.motor_strength,
                self.p_gains / self.p_nominal,
                self.d_gains / self.d_nominal,
                self.delay[:, None].float() / 5.0,
                self.shove_force[:, :2] / 50.0,
                self.load_gain,
            ],
            1,
        )

    def _check_terminations_and_timeouts(self):
        t = self.cfg.termination
        self.terminated |= (self.body_contact_max > t.body_contact_n) | (
            -self.projected_gravity[:, 2] < t.tilt_limit
        )
        self.timed_out = self.episode_length_buf >= self.max_episode_length

    # ----- reset -----
    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)  # state, commands and their goals
        k = int(reset_mask.sum())
        if k == 0:
            return
        m = reset_mask
        self.osc_phase[m] = 2 * math.pi * self._rand(k, 4)
        if self.redraw_offsets:
            self._draw_offsets(m)
        self._draw_disturbances(m)
        self.dof_pos_target.masked_fill_(m[:, None], 0.0)
        for x in (self.actions, self.last_actions, self.last_actions2, self.foot_load):
            x.masked_fill_(m[:, None], 0.0)
        masked_update(self.dof_pos_history, self.dof_pos_target.tile(1, 3), m)
        self.yaw_avg[m] = 0.0
        if self.redraw_osc:  # start at the goals
            self.commands[m, :1] = self.cmd_target[m]
            self.omega_frac[m] = self.frac_goal[m]
            self.duty_frac[m] = self.duty_goal[m]
            self._update_omega()
        self.drift[m] = 0.0
        self.target_old[m] = 0.0
        self.target_new[m] = 0.0
        self.load_sensed[m] = 0.0
        self.foot_load_obs[m] = 0.0
        cur = torch.cat([self.dof_pos_obs, self.dof_vel, self.base_ang_vel], 1)
        self.prev1[m] = cur[m]
        self.prev2[m] = cur[m]
        self.dof_pos_hist[m] = cur[m, :12].repeat(1, 2)
        self.dof_vel_hist[m] = cur[m, 12:24].repeat(1, 2)
        self.ang_vel_hist[m] = cur[m, 24:].repeat(1, 2)
        self._update_sensing()
        for x in (self.td_score, self.td_since, self.td_air):
            x.masked_fill_(m[:, None], 0.0)
        fill = self._stride_sample()[m]
        fill[:, 2:5] = 0.0  # turn rate and tilt start at 0
        self.stride_buf[m] = fill[:, None, :]
        self.stride_mean[m] = fill
        if self.redraw_offsets:  # start at the lag goal
            ref, others = self.leg_order[0], self.leg_order[1:]
            phase = self.osc_phase[m]
            phase[:, others] = phase[:, ref : ref + 1] - 2 * math.pi * self.lag_goal[m]
            self.osc_phase[m] = torch.remainder(phase, 2 * math.pi)
        self._refresh_osc_obs()

    # ----- rewards -----
    def _timing_scale(self):
        """Timing terms ramp from reward_settings.gait_ramp[2] to 1."""
        return ramp(self._iteration(), *self.cfg.reward_settings.gait_ramp)

    def _body_scale(self):
        """Body-motion terms ramp from 0 to 1 over reward_settings.body_ramp."""
        lo, hi = self.cfg.reward_settings.body_ramp
        return min(1.0, max(0.0, (self.training_iteration - lo) / (hi - lo)))

    def _reward_gait_match(self):
        """Contact against the clock's stance, per leg and physics step:
        s c / d + (1 - s)(1 - c) / (1 - d) - 1 (s clock stance, c contact, d stance
        share). 1 on time, falling linearly with the timing error, 0 for standing
        still or hopping."""
        return self._timing_scale() * self.match_sum

    def _reward_touchdown(self):
        """exp(-(e / td_sigma)^2) at each touchdown, e the phase error from the
        stance start [cycles]; 0 for a leg without a touchdown for td_miss cycles."""
        return self._timing_scale() * self.td_score.mean(1)

    def _reward_foot_height(self):
        """Each foot at foot_lift * sin(phase) in swing, on the ground in stance."""
        return self.foot_height_sum

    def _reward_lin_vel(self):
        error = (self.commands[:, :2] - self.stride_mean[:, :2]).square().sum(1)
        return torch.exp(-error / 0.25)

    def _reward_yaw_rate(self):
        error = (self.commands[:, 2] - self.stride_mean[:, 2]).square()
        return torch.exp(-error / self.cfg.reward_settings.yaw_sigma)

    def _reward_upright(self):
        return torch.exp(-self.stride_mean[:, 3:5].square().sum(1) / 0.25)

    def _reward_height(self):
        low = (self.cfg.reward_settings.min_height - self.stride_mean[:, 5]).clamp(
            min=0
        )
        return torch.exp(-low.square() / 0.01)

    def _reward_slip(self):
        return -self.foot_slip

    def _reward_action_rate(self):
        return -(self.actions - self.last_actions).square().sum(1)

    def _reward_action_rate2(self):
        second = self.actions - 2 * self.last_actions + self.last_actions2
        return -second.square().sum(1)

    def _reward_hip(self):
        pos = self.dof_pos.index_select(1, self.actuated_dof_indices)
        default = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
        return -(pos - default)[:, self.hip_indices].square().sum(1)

    def _reward_body_rate(self):
        return -self._body_scale() * self.base_ang_vel[:, :2].square().mean(1)

    def _reward_body_vz(self):
        return -self._body_scale() * self.root_states[:, 9].square()

    def _reward_body_roll(self):
        return -self._body_scale() * self.projected_gravity[:, 1].square()

    def _reward_body_pitch_mean(self):
        return -self._body_scale() * self.stride_mean[:, 3].square()

    def _reward_body_band(self):
        lo, hi = self.cfg.reward_settings.body_band
        height = self.base_height[:, 0]
        outside = (lo - height).clamp(min=0) + (height - hi).clamp(min=0)
        return -self._body_scale() * outside / 0.05

    def _knee_height(self):
        """Height of each knee [m], one shank above the foot along the calf. Body
        positions are centres of mass: the foot's is its origin, the calf's is not."""
        up = torch.zeros(self.num_envs, 4, 3, device=self.device)
        up[..., 2] = self.cfg.reward_settings.calf_length
        shank = quat_apply(self._rigid_body_quat[:, self.calf_ids], up)
        return self._rigid_body_pos[:, self.feet_indices, 2] + shank[..., 2]

    def _reward_knee_low(self):
        k = self.cfg.reward_settings.knee_min
        low = (k - self._knee_height()).clamp(min=0)
        return -self._body_scale() * (low / (k / 2)).sum(1)


class Go2OscLowRunner(Go2SymRunner):
    """Symmetric-actor runner that applies the training schedule before each
    rollout: the iteration for the body-term ramp, and the sharpen step."""

    def _set_up_alg(self):
        super()._set_up_alg()
        update = self.alg.update

        def update_then_advance(data):
            result = update(data)
            self._start_iteration(self.it + 1)
            return result

        self.alg.update = update_then_advance

    def learn(self, *args, **kwargs):
        self._start_iteration(self.it + 1)
        return super().learn(*args, **kwargs)

    def _start_iteration(self, it):
        self.env.training_iteration = it
        if it > self.cfg["sharpen_after"] and not getattr(self, "_sharpened", False):
            self._sharpen(it)

    def _sharpen(self, it):
        # Between updates, so no PPO update mixes rollouts of two noise levels.
        self._sharpened = True
        std = self.alg.actor.std
        with torch.no_grad():
            std.fill_(self.cfg["sharpen_std"])
        std.requires_grad_(False)
        self.alg.entropy_coef = 0.0
        self.critic_cfg["reward"]["weights"].update(self.cfg["sharpen_weights"])
        self.env.cfg.disturbances.push_speed = self.cfg["sharpen_push_speed"]
        print(
            f"Go2OscLowRunner: sharpen from iteration {it}: action std "
            f"{self.cfg['sharpen_std']}, weights {self.cfg['sharpen_weights']}, "
            f"push speed {self.cfg['sharpen_push_speed']} m/s",
            flush=True,
        )


RUNNER_CLASSES.setdefault(Go2OscLowRunner.__name__, Go2OscLowRunner)
