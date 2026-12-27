"""The revision comparison finds the smallest difference and names the earliest."""

import numpy as np

from scripts.compare_hrl_revisions import differences


def recording():
    return {
        "after/weights": np.ones(3, dtype=np.float32),
        "tick/root": np.ones((300, 2, 3), dtype=np.float32),
        "start/obs": np.ones((3, 2, 4), dtype=np.float32),
        "end/reward": np.array([[1.0, np.nan]] * 3, dtype=np.float32),
    }


def test_equal_recordings_have_no_differences():
    assert differences(recording(), recording()) == []


def test_the_last_bit_counts_and_the_earliest_difference_comes_first():
    changed = recording()
    for name, index in (
        ("after/weights", 0),
        ("start/obs", (2, 0, 0)),
        ("end/reward", (1, 0)),
        ("tick/root", (150, 1, 2)),
    ):
        changed[name][index] = np.nextafter(np.float32(1), np.float32(2))
    found = differences(recording(), changed)
    first = [line.split(":")[0] for line in found]
    assert first == [
        "tick/root[150, 1, 2]",
        "end/reward[1, 0]",
        "start/obs[2, 0, 0]",
        "after/weights[0]",
    ]
    assert "0.0% outside" in found[0]


def test_missing_reshaped_and_nonfinite_signals_are_reported():
    changed = recording()
    del changed["after/weights"]
    changed["start/obs"] = changed["start/obs"].astype(np.float64)
    changed["tick/root"][0, 0, 0] = np.nan
    found = differences(recording(), changed)
    assert found[0] == "after/weights: only in the reference"
    assert "float32(3, 2, 4) became float64(3, 2, 4)" in found[1]
    assert found[2].startswith("tick/root[0, 0, 0]: 1.0 became nan")
    assert len(found) == 3
