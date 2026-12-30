from types import SimpleNamespace

import torch


class IterationMeans:
    def __init__(self, names):
        self.means = SimpleNamespace(**dict.fromkeys(names, 0.0))
        self._restart()

    def _restart(self):
        self._sums = self._counts = 0

    def add(self, metrics):
        if not metrics:
            return
        values, counted = zip(*metrics.values())
        values, counted = torch.stack(values, 1).float(), torch.stack(counted, 1)
        self._sums = self._sums + torch.where(counted, values, 0.0).sum(0)
        self._counts = self._counts + counted.sum(0)

    def finish_iteration(self):
        names = vars(self.means)
        if not names:
            return
        means = self._sums.double() / self._counts.clamp(min=1)
        names.update(zip(names, means.tolist()))
        self._restart()
