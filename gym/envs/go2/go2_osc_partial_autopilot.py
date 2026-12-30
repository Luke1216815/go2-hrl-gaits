"""Go2 goal-triangle high level with a partial autopilot (extends go2_osc_autopilot.py).

Instead of switching control on or off, high_level_gain sets a share of control
    c = (1 + tanh(high_level_gain)) / 2  in (0, 1)
and each second the settings move the share c of the way to the new ones:
    settings <- settings + c (new - settings)
c near 0 keeps the last settings (autopilot; c < 0.01 for high_level_gain < -2.3), c
near 1 sets the new ones, in between moves part of the way.

Changes from go2_osc_autopilot, all following from the share:
1. The reward term intervention is -c (the same -1 at c = 1).
2. The settings enter the learning update weighted by c (action_mask).
3. Forced robots (practice) keep the on/off random timetable (c = 0 or 1), pay no cost,
   and their high_level_gain is left out of the update, as before.
4. Statistics: in_control_* = mean share c of free robots; hold = share of free robots'
   seconds with c < HOLD_C.
Reward, inputs, ranges of the settings, practice schedule, heading hold and the low
level as go2_osc_autopilot.
"""

import torch

from gym.envs.go2.go2_osc_autopilot import Go2OscAutopilot
from gym.envs.go2.go2_osc_triangle import Go2OscTriangle

HOLD_C = 0.05  # a share below this counts as holding (statistics only)


def control_share(high_level_gain):
    """Share of the way to the new settings, (n,) in (0, 1)."""
    return 0.5 * (1.0 + torch.tanh(high_level_gain))


class Go2OscPartialAutopilot(Go2OscAutopilot):
    control_keys = Go2OscAutopilot.control_keys + ("hold",)

    def _decide(self):
        """The share c: free robots by their policy, forced robots on/off by their
        timetable; the settings enter the update weighted by it."""
        forced_share = self._forced_take().float()
        free_share = control_share(self.high_level_gain[:, 0])
        self.in_control = torch.where(self.forced, forced_share, free_share)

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
