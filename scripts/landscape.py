"""Landscape of leg timings: where robots settle on the torus of timings.

A robot's leg timing is the lags of LF, RH and LH behind RF; each lag wraps at one
cycle, so the timings form a torus. Robots start at every point of the 12^3 lattice
of timings (every named gait is one of them) at each of 7 speeds and run for 60 s
on flat ground (the test world of world.py). Their oscillator lags are averaged
over each RF cycle, as they wobble within a stride.

The figure shows one speed: a torus whose ring angle is the LF lag and whose tube
angle is the LH lag, coloured by how crowded the robots are at the end (robots per
cell over an even spread, the most crowded RH lag at each point, log scale 1x to
10,000x), seen from above and from below. Where robots crowd are the gaits the
system settles in.

    uv run --env-file .env.vsim scripts/landscape.py run --high none
    uv run --env-file .env.vsim scripts/landscape.py run --high triangle --goal energy
    uv run --env-file .env.vsim scripts/landscape.py run --high autopilot --goal energy
    uv run --env-file .env.vsim scripts/landscape.py run --high partial --goal energy
    uv run scripts/landscape.py figure --speed 2.0 \\
        --runs none triangle_energy autopilot_energy partial_energy

Output in logs/eval/landscape/: <run>.npz (run: "none" or <high>_<goal>) and the
figure landscape_<speed>.png.
"""

import argparse
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs/eval/landscape"
GOALS = {
    "speed": (1.0, 0.0, 0.0),
    "energy": (0.0, 1.0, 0.0),
    "steady": (0.0, 0.0, 1.0),
    "equal": (1 / 3, 1 / 3, 1 / 3),
}
TITLES = {"none": "Low level alone", "triangle": "Hierarchical RL",
          "autopilot": "Hierarchical RL with autopilot",
          "partial": "Hierarchical RL with partial autopilot"}  # fmt: skip
CELLS = 32  # density grid per lag
SMOOTH = 0.6  # [cells] Gaussian smoothing of the density
CROWD_MAX = 1e4  # top of the colour scale [x an even spread]
AZIM = -60  # [deg] view direction


def CMAP(s):
    """Colour of crowding level s in [0, 1]: light grey to dark purple."""
    import matplotlib

    return matplotlib.colormaps["magma_r"](0.04 + 0.86 * np.asarray(s))


def run(args):
    import torch

    import gym.envs  # noqa: F401
    import world

    grid = world.lag_grid(args.grid)
    per, S = len(grid), len(args.speeds)
    n = per * S
    env, runner = world.make(
        args.high, n, args.seconds, args.device, args.backend, args.model, args.low
    )
    dev, order = env.device, env.leg_order
    speeds = np.repeat(args.speeds, per)
    rf_phase = 2 * math.pi * np.random.default_rng(3).random(n)
    world.start(env, speeds, np.tile(grid, (S, 1)), rf_phase, GOALS[args.goal])
    hold = None if args.high != "none" else world.hold_neutral(env, args.sigma)

    # Lags averaged over each RF cycle, unwrapped from the start.
    K = args.cycles
    xm = torch.full((n, K, 3), float("nan"), device=dev)
    tm = torch.full((n, K), float("nan"), device=dev)
    phase = env.robot.osc_phase
    s = {
        "t": 0.0,
        "rf": phase[:, order[0]].clone(),
        "raw": (phase[:, order[:1]] - phase[:, order[1:]]) / (2 * math.pi),
        "lag": torch.as_tensor(np.tile(grid, (S, 1)), device=dev, dtype=torch.float),
        "turns": torch.zeros(n, device=dev),  # RF phase advance [rad]
        "cycle": torch.zeros(n, dtype=torch.long, device=dev),
        "sum_x": torch.zeros(n, 3, device=dev),
        "sum_t": torch.zeros(n, device=dev),
        "count": torch.zeros(n, device=dev),
    }
    rows = torch.arange(n, device=dev)

    def cycle_means(robot):
        s["t"] += env.low_dt
        ph = robot.osc_phase
        rf = ph[:, order[0]]
        s["turns"] += torch.remainder(rf - s["rf"] + math.pi, 2 * math.pi) - math.pi
        s["rf"] = rf.clone()
        raw = (ph[:, order[:1]] - ph[:, order[1:]]) / (2 * math.pi)
        s["lag"] += torch.remainder(raw - s["raw"] + 0.5, 1.0) - 0.5
        s["raw"] = raw
        cyc = torch.floor(s["turns"] / (2 * math.pi)).long().clamp(min=0)
        done = (cyc > s["cycle"]) & (s["count"] > 0) & (s["cycle"] < K)
        if done.any():
            i, k = rows[done], s["cycle"][done]
            xm[i, k] = s["sum_x"][done] / s["count"][done, None]
            tm[i, k] = s["sum_t"][done] / s["count"][done]
            for key in ("sum_x", "sum_t", "count"):
                s[key][done] = 0
        s["cycle"] = torch.maximum(s["cycle"], cyc)
        s["sum_x"] += s["lag"]
        s["sum_t"] += s["t"]
        s["count"] += 1

    world.on_low_step(env, cycle_means)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    settings = []
    with torch.no_grad():
        for _ in range(round(args.seconds)):
            runner.set_actions(runner.actor_cfg["actions"], world.actions(runner, hold))
            env.step()
            fell |= env.terminated
            settings.append(env.settings.cpu().numpy())
    x, t, f = xm.cpu().numpy(), tm.cpu().numpy(), fell.cpu().numpy()
    x[f] = np.nan
    label = "none" if args.high == "none" else f"{args.high}_{args.goal}"
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{label}.npz",
        grid=grid,
        speeds=np.array(args.speeds),
        xm=x.reshape(S, per, K, 3),
        tm=t.reshape(S, per, K),
        fell=f.reshape(S, per),
        settings=np.stack(settings, 1).reshape(S, per, -1, 4),
        weights=np.array(GOALS[args.goal]),
    )
    print(f"{label}: fell {f.mean():.1%}", flush=True)


def end_lags(xm):
    """Each robot's lags (robots, 3) [cycles] in its last full RF cycle."""
    ok = np.isfinite(xm).all(-1)
    last = np.where(ok.any(1), ok.shape[1] - 1 - np.argmax(ok[:, ::-1], 1), -1)
    out = xm[np.arange(len(xm)), np.maximum(last, 0)]
    out[last < 0] = np.nan
    return np.mod(out, 1.0)


def crowding(lags):
    """Robots per cell over an even spread on a CELLS^3 grid of the torus: linear
    deposit of each robot on its 8 nearest cells, then Gaussian smoothing."""
    lags = lags[np.isfinite(lags).all(1)]
    M, n = CELLS, len(lags)
    g = np.zeros((M, M, M))
    pos = lags * M - 0.5
    base = np.floor(pos).astype(int)
    w = pos - base
    for corner in range(8):
        bits = np.array([(corner >> k) & 1 for k in range(3)])
        weight = np.prod(np.where(bits, w, 1 - w), 1)
        i, j, k = np.mod(base + bits, M).T
        np.add.at(g, (i, j, k), weight)
    d = np.arange(-4, 5)
    kernel = np.exp(-(d**2) / (2 * SMOOTH**2))
    kernel /= kernel.sum()
    for axis in range(3):
        g = sum(c * np.roll(g, -e, axis) for e, c in zip(d, kernel))
    return g * M**3 / max(n, 1)


def draw_torus(ax, lags, elev):
    """Torus: ring angle = LF lag, tube angle = LH lag, colour = crowding at the
    densest RH lag (light: few robots, dark: many)."""

    R, r = 1.55, 0.68
    level = np.log(np.maximum(crowding(lags), 1.0)) / np.log(CROWD_MAX)
    field = np.clip(level, 0, 1).max(axis=1)  # LF x LH
    nu, nv = 160, 80
    a, b = np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv, indexing="ij")
    x, y = a * CELLS - 0.5, b * CELLS - 0.5  # periodic bilinear sampling
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0

    def f(i, j):
        return field[np.mod(i, CELLS), np.mod(j, CELLS)]

    s = (1 - fx) * ((1 - fy) * f(x0, y0) + fy * f(x0, y0 + 1)) + fx * (
        (1 - fy) * f(x0 + 1, y0) + fy * f(x0 + 1, y0 + 1)
    )
    s = 0.25 * (s[:-1, :-1] + s[1:, :-1] + s[:-1, 1:] + s[1:, 1:])
    rgb = CMAP(s)[..., :3]
    u, v = 2 * np.pi * a, 2 * np.pi * b
    X = (R + r * np.cos(v)) * np.cos(u)
    Y = (R + r * np.cos(v)) * np.sin(u)
    Z = r * np.sin(v)
    normal = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], -1)
    normal = 0.25 * (
        normal[:-1, :-1] + normal[1:, :-1] + normal[:-1, 1:] + normal[1:, 1:]
    )
    e, z = np.radians(elev), np.radians(AZIM)
    eye = np.array([np.cos(e) * np.cos(z), np.cos(e) * np.sin(z), np.sin(e)])
    shade = 0.6 + 0.4 * np.clip(normal @ eye, 0, 1)  # lit from the viewer
    ax.plot_surface(X, Y, Z, facecolors=rgb * shade[..., None], rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)  # fmt: skip
    lim = 0.75 * (R + r)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=AZIM)
    ax.set_axis_off()


def figure(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k, h, ink, muted = len(args.runs), 5.6, "#17202b", "#586473"
    fig = plt.figure(figsize=(3.4 * k + 0.6, h), facecolor="white")
    left = 0.6 / fig.get_figwidth()
    width = (1 - left) / k
    for i, label in enumerate(args.runs):
        z = np.load(OUT / f"{label}.npz")
        s = int(np.argmin(np.abs(z["speeds"] - args.speed)))
        lags = end_lags(z["xm"][s])
        lags[z["fell"][s]] = np.nan
        for row, elev in enumerate((40, -40)):  # seen from above, from below
            box = (left + i * width, 0.5 - 0.39 * row, width, 0.44)
            draw_torus(fig.add_axes(box, projection="3d"), lags, elev)
        title = TITLES[label.split("_")[0]]
        size = 11.5 if k <= 3 else 10.5  # four titles: smaller, so they fit
        fig.text(left + (i + 0.5) * width, 0.95, title, ha="center", fontsize=size,
                 fontweight="bold", color=ink)  # fmt: skip
    for row, name in enumerate(("from above", "from below")):
        fig.text(0.02, 0.72 - 0.39 * row, name, rotation=90, va="center",
                 fontsize=10, color=muted)  # fmt: skip
    key = fig.add_axes((0.5 - 0.14 * 3 / k, 0.075, 0.28 * 3 / k, 0.025))
    key.imshow(CMAP(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 4, 0, 1))
    key.set_yticks([])
    key.set_xticks(range(5), ["1x", "10x", "100x", "1,000x", "10,000x"], fontsize=8.5)
    key.tick_params(length=0, colors=muted)
    for side in key.spines.values():
        side.set_visible(False)
    key.set_title("robots crowding at the end, over an even spread", fontsize=9,
                  color=muted, pad=4)  # fmt: skip
    path = args.fig or OUT / f"landscape_{args.speed:.1f}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["run", "figure"])
    ap.add_argument("--high", choices=["triangle", "autopilot", "partial", "none"])
    ap.add_argument("--goal", choices=list(GOALS), default="energy")
    ap.add_argument("--model", help="high-level checkpoint (default: models/)")
    ap.add_argument("--low", help="low-level checkpoint (default: models/)")
    ap.add_argument("--sigma", type=float, default=10.0, help="--high none: gain")
    ap.add_argument("--speeds", type=float, nargs="+",
                    default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])  # fmt: skip
    ap.add_argument("--grid", type=int, default=12, help="grid^3 starts per speed")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--cycles", type=int, default=320, help="RF cycles kept")
    ap.add_argument("--speed", type=float, default=2.0, help="figure: the speed")
    ap.add_argument("--runs", nargs="+", help="figure: run labels, one panel each")
    ap.add_argument("--fig", type=Path, help="figure path")
    ap.add_argument("--backend", default="vsim", choices=["vsim", "mujoco"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.mode == "run" and not args.high:
        ap.error("run needs --high")
    if args.mode == "figure" and not args.runs:
        ap.error("figure needs --runs")
    run(args) if args.mode == "run" else figure(args)


if __name__ == "__main__":
    main()
