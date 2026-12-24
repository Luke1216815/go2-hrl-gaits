"""The gait of a robot, read from its feet.

A gait is what the feet do, not what the oscillators do. Each touchdown of LF, RH
and LH is placed within the RF stride that contains it, giving its lag behind RF in
cycles; the lags are averaged over the last two strides and named:

1. the nearest gait of GAITS, if within 0.15 cycle (distance over the three lags);
2. else by leg pairs: bound (both front feet land together and both hind feet land
   together, each pair within 1/8 cycle), pronk (as bound, and the front and hind
   pairs land together too), half bound (one pair lands together, the other
   alternates, its feet 3/8 to 1/2 cycle apart);
3. else "between gaits".
"""

import numpy as np

# Lags of LF, RH, LH behind RF [cycles]; both leads where a gait has two.
GAITS = {
    "trot": [(0.5, 0.5, 0.0)],
    "pace": [(0.5, 0.0, 0.5)],
    "bound": [(0.0, 0.5, 0.5)],
    "pronk": [(0.0, 0.0, 0.0)],
    "lateral walk": [(0.5, 0.75, 0.25)],
    "diagonal walk": [(0.5, 0.25, 0.75)],
    "transverse gallop": [(0.1, 0.5, 0.6), (0.9, 0.5, 0.4)],
    "rotary gallop": [(0.9, 0.4, 0.5), (0.1, 0.6, 0.5)],
    "canter": [(0.3, 0.3, 0.6), (0.7, 0.3, 0.0)],
}
NEAREST = 0.15  # [cycles] a named gait
TOGETHER, APART = 1 / 8, 3 / 8  # [cycles] a pair lands together / alternates

# Order and colours of the figures.
COLOURS = {
    "lateral walk": "#1baf7a",
    "trot": "#2a78d6",
    "pace": "#6b6a65",
    "diagonal walk": "#e87ba4",
    "bound": "#6250d6",
    "half bound": "#a99ff0",
    "transverse gallop": "#eb6834",
    "rotary gallop": "#e34948",
    "canter": "#008300",
    "pronk": "#eda100",
    "between gaits": "#e8e7e2",
    "fell": "#17202b",
}


def cycle_distance(x):
    """Distance to 0 on the circle [cycles, 0 to 0.5]."""
    return np.abs(np.mod(np.asarray(x, float) + 0.5, 1.0) - 0.5)


def name_gaits(lags):
    """Gait name of each row of lags (n, 3) [cycles]; rows with NaN: between gaits."""
    lags = np.asarray(lags, float).reshape(-1, 3)
    out = np.full(len(lags), "between gaits", dtype=object)
    ok = ~np.isnan(lags).any(1)
    if not ok.any():
        return out.astype(str)
    x = np.mod(lags[ok], 1.0)

    names = [name for name, leads in GAITS.items() for _ in leads]
    ideal = np.array([lead for leads in GAITS.values() for lead in leads])
    dist = np.linalg.norm(cycle_distance(x[:, None, :] - ideal[None]), axis=2)
    nm = np.array(names, dtype=object)[dist.argmin(1)]
    nm[dist.min(1) > NEAREST] = "between gaits"

    front = cycle_distance(x[:, 0])  # LF behind RF
    hind = cycle_distance(x[:, 2] - x[:, 1])  # LH behind RH
    hind_mid = np.angle(np.exp(2j * np.pi * x[:, 1]) + np.exp(2j * np.pi * x[:, 2]))
    gap = cycle_distance(hind_mid / (2 * np.pi))  # hind pair behind the front pair
    rest = nm == "between gaits"
    both = rest & (front < TOGETHER) & (hind < TOGETHER)
    nm[both & (gap >= TOGETHER)] = "bound"
    nm[both & (gap < TOGETHER)] = "pronk"
    half = ((front < TOGETHER) & (hind > APART)) | ((hind < TOGETHER) & (front > APART))
    nm[rest & half] = "half bound"
    out[ok] = nm
    return out.astype(str)


def touchdown_samples(contact, dt):
    """Every touchdown of LF, RH, LH as a lag behind RF: its place within the RF
    stride that contains it (after the last RF touchdown: the last stride length).

    contact: (T, 4) bool in RF, LF, RH, LH order, one row every dt [s].
    Returns (RF touchdown times, [(times, lags)] for LF, RH, LH)."""
    down = contact[1:] & ~contact[:-1]
    rf = np.flatnonzero(down[:, 0])
    if len(rf) < 2:
        return (rf + 1) * dt, [(np.zeros(0), np.zeros(0))] * 3
    ends = np.r_[rf[1:], rf[-1] + (rf[-1] - rf[-2])]
    feet = []
    for j in range(1, 4):
        td = np.flatnonzero(down[:, j])
        k = np.searchsorted(rf, td, side="right") - 1
        ok = (k >= 0) & (td < ends[np.maximum(k, 0)])
        td, k = td[ok], k[ok]
        feet.append(((td + 1) * dt, (td - rf[k]) / (ends[k] - rf[k])))
    return (rf + 1) * dt, feet


def lags_at(samples, times, strides=2.0):
    """Foot lags (LF, RH, LH behind RF) at each time: circular mean of the
    touchdowns in the last `strides` RF strides (median stride length); NaN for a
    foot without a touchdown there, or with fewer than 3 RF touchdowns."""
    rf_t, feet = samples
    times = np.asarray(times, dtype=float)
    out = np.full((len(times), 3), np.nan)
    if len(rf_t) < 3:
        return out
    window = strides * np.median(np.diff(rf_t))
    for j, (t, lag) in enumerate(feet):
        if not len(t):
            continue
        cs = np.r_[0.0, np.cumsum(np.cos(2 * np.pi * lag))]
        sn = np.r_[0.0, np.cumsum(np.sin(2 * np.pi * lag))]
        lo = np.searchsorted(t, times - window, side="right")
        hi = np.searchsorted(t, times, side="right")
        ok = hi > lo
        ang = np.arctan2(sn[hi] - sn[lo], cs[hi] - cs[lo])
        out[ok, j] = (ang[ok] / (2 * np.pi)) % 1
    return out


def end_gaits(contact, dt, seconds, fell):
    """Each robot's gait over the last 2 s of a run.

    contact (robots, T, 4) bool in RF, LF, RH, LH order every dt [s], over `seconds`;
    fell (robots,) bool. The foot lags every 0.5 s of the last 2 s are averaged on
    the circle, then named. Returns (names (robots,), lags (robots, 3))."""
    t = np.arange(0.5, seconds + 1e-9, 0.5)
    t = t[t >= t[-1] - 2.0 + 1e-9]
    feet = np.stack([lags_at(touchdown_samples(c, dt), t) for c in contact])
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(np.exp(2j * np.pi * feet), axis=1)
    lags = np.mod(np.angle(mean) / (2 * np.pi), 1.0)
    names = name_gaits(lags).astype(object)
    names[np.asarray(fell, bool)] = "fell"
    return names.astype(str), lags
