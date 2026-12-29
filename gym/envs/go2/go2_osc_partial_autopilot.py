"""Go2 goal-triangle high level with a partial autopilot (extends go2_osc_autopilot.py).

Instead of the autopilot's on/off switch, the first action sets a gate
    c = (1 + tanh(a)) / 2  in (0, 1), a = the raw policy output (not clipped),
and each second the settings move the share c of the way to the new ones:
    settings <- settings + c (new - settings)
c near 0 keeps the last settings (autopilot; c < 0.01 for a < -2.3), c near 1 sets the
new ones, in between moves part of the way.

Changes from go2_osc_autopilot, all following from the gate:
1. The reward term intervention is -c (the same -1 at c = 1).
2. The settings enter the learning update weighted by c (action_mask[:, 1:] = c).
3. Forced robots (practice) keep the on/off random timetable (c = 0 or 1), pay no cost,
   and their gate is left out of the update, as before.
4. Statistics: in_control_* = mean gate c of free robots; hold = share of free robots'
   seconds with c < HOLD_C.
Reward, inputs, settings ranges (sigma 15-20), practice schedule, heading hold and the
low level as go2_osc_autopilot.
"""

import torch

from gym.envs.go2.go2_osc_autopilot import AFTER_S, START_S, Go2OscAutopilot
from gym.envs.go2.go2_osc_triangle import Go2OscTriangle, settings_from_action

HOLD_C = 0.05  # gate below this counts as holding (statistics only)


def gate(raw):
    """Share of the way to the new settings, (n,) in (0, 1)."""
    return 0.5 * (1.0 + torch.tanh(raw))


class Go2OscPartialAutopilot(Go2OscAutopilot):
    control_keys = Go2OscAutopilot.control_keys + ("hold",)

    def __init__(self, cfg, device, headless, backend):
        n = cfg.env.num_envs
        self.gate_raw = torch.zeros(n, device=device)  # raw first action
        self.gate = torch.zeros(n, device=device)  # c this second
        super().__init__(cfg, device, headless, backend)

    def set_states(self, state_list, values):
        idx = 0
        for state in state_list:  # keep the raw gate before the [-1, 1] clip
            if state == "high_action":
                self.gate_raw = values[:, idx].clone()
            idx += getattr(self, state).shape[1]
        super().set_states(state_list, values)  # clips, then _decide

    def _decide(self):
        """The gate this second: free robots by their policy, forced robots on/off by
        their timetable; the settings enter the update weighted by the gate."""
        forced_take = self._rand(self.num_envs) < self.act_prob
        self.gate = torch.where(self.forced, forced_take.float(), gate(self.gate_raw))
        self.take = self.gate > 0.5
        self.action_mask[:, 0] = (~self.forced).float()
        self.action_mask[:, 1:] = self.gate[:, None]
        self._take_fresh = True

    def _goal(self, start):
        if not self._take_fresh:  # actions written directly, not through set_states
            self.gate_raw = self.high_action[:, 0].clone()
            self._decide()
        self._take_fresh = False
        c = self.gate
        self.in_control = c
        early = self.episode_length_buf < START_S
        after = AFTER_S * self.low_steps
        speed = ~early & (self.since_speed <= after)
        push = ~early & ~speed & (self.since_push <= after)
        other = ~early & ~speed & ~push
        self.situation = torch.stack([early, speed, push, other], 1)
        new = settings_from_action(self.high_action[:, 1:], self.top, self.bottom)
        return start + c[:, None] * (new - start)

    def _reset_extra(self, mask):
        super()._reset_extra(mask)
        self.gate[mask] = 0.0
        self.gate_raw[mask] = 0.0

    def _add_stats(self, alive):
        Go2OscTriangle._add_stats(self, alive)
        free = alive & ~self.forced
        rows = [free] + [free & s for s in self.situation.unbind(1)]
        sums = [
            torch.stack([(self.in_control * c).sum(), c.sum().float()]) for c in rows
        ]
        hold = ((self.in_control < HOLD_C) & free).sum().float()
        sums.append(torch.stack([hold, free.sum().float()]))
        sums = torch.stack(sums).float()
        if self._control_sums is None:
            self._control_sums = sums
        else:
            self._control_sums += sums
