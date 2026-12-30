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

from gym.envs.go2.go2_osc_autopilot import Go2OscAutopilot
from gym.envs.go2.go2_osc_triangle import Go2OscTriangle

HOLD_C = 0.05  # gate below this counts as holding (statistics only)


def gate(raw):
    """Share of the way to the new settings, (n,) in (0, 1)."""
    return 0.5 * (1.0 + torch.tanh(raw))


class Go2OscPartialAutopilot(Go2OscAutopilot):
    control_keys = Go2OscAutopilot.control_keys + ("hold",)

    def _init_buffers(self):
        super()._init_buffers()
        self.gate_raw = torch.zeros(self.num_envs, device=self.device)

    def _start_decision(self):
        self.gate_raw = self.high_action[:, 0].clone()  # before it is clipped
        super()._start_decision()

    def _decide(self):
        """The gate c: free robots by their policy, forced robots on/off by their
        timetable; the settings enter the update weighted by the gate."""
        forced_gate = self._forced_take().float()
        self.in_control = torch.where(self.forced, forced_gate, gate(self.gate_raw))
        self._mask_actions()

    def _chosen_settings(self):
        c = self.in_control[:, None]
        return self.settings + c * (self._new_settings() - self.settings)

    def add_stats(self):
        Go2OscTriangle.add_stats(self)
        free = ~self.terminated & ~self.forced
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
