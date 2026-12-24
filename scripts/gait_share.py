"""Gait share by speed: the gait robots end in at each commanded speed.

16 speeds from 0.5 to 3.5 m/s, 512 robots at each, every robot starting at its
speed with uniformly random leg timings and holding that speed for 40 s on flat
ground. Each robot's gait is read from its feet over the last 2 s (gaits.py).

--high triangle / autopilot / partial: the high level acts every second; one run per
goal (speed only, energy only, steady body only, all three equal).
--high none: the low level alone, its settings held at the step frequency's band
middle, load feedback gain --sigma (10) and no tilt feedback.

    uv run --env-file .env.vsim scripts/gait_share.py run --high triangle
    uv run scripts/gait_share.py table --high triangle
    uv run scripts/gait_share.py figure --high triangle

Output in logs/eval/gait_share/<high>/: <goal>.npz per run, names.npz (gait of
every robot), report.txt (shares per speed) and gait_share.png.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from gaits import COLOURS, end_gaits

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = [round(0.5 + 0.2 * i, 1) for i in range(16)]
GOALS = {  # weights of speed, energy, steady
    "speed": (1.0, 0.0, 0.0),
    "energy": (0.0, 1.0, 0.0),
    "steady": (0.0, 0.0, 1.0),
    "equal": (1 / 3, 1 / 3, 1 / 3),
}
TITLES = {
    "speed": "Speed only",
    "energy": "Energy only",
    "steady": "Steady body only",
    "equal": "All three equal",
    "low": "Low level alone",
}


def goals_of(high):
    return {"low": GOALS["equal"]} if high == "none" else GOALS


def run(args):
    import torch

    import gym.envs  # noqa: F401
    import world

    per = args.robots
    n = per * len(args.speeds)
    env, runner = world.make(
        args.high, n, args.seconds, args.device, args.backend, args.model, args.low
    )
    speeds = np.repeat(args.speeds, per)
    lags = np.random.default_rng(args.seed).random((n, 3))
    rf_phase = 2 * math.pi * np.random.default_rng(3).random(n)
    contacts = []

    def record(robot):
        newton = torch.linalg.vector_norm(
            robot.contact_forces[:, robot.feet_indices], dim=-1
        )
        down = newton > robot.cfg.reward_settings.contact * robot.weight
        contacts.append(down[:, env.leg_order].cpu().numpy())

    world.on_low_step(env, record)
    args.out.mkdir(parents=True, exist_ok=True)
    for goal, weights in goals_of(args.high).items():
        if args.goals and goal not in args.goals:
            continue
        world.start(env, speeds, lags, rf_phase, weights)
        hold = None if args.high != "none" else world.hold_neutral(env, args.sigma)
        contacts.clear()
        fell = torch.zeros(n, dtype=torch.bool, device=env.device)
        settings, in_control = [], []
        with torch.no_grad():
            for _ in range(round(args.seconds)):
                runner.set_actions(
                    runner.actor_cfg["actions"], world.actions(runner, hold)
                )
                env.step()
                fell |= env.terminated
                settings.append(env.settings.cpu().numpy())
                if hasattr(env, "in_control"):
                    in_control.append(env.in_control.cpu().numpy())
        extra = {"in_control": np.stack(in_control, 1)} if in_control else {}
        contact = np.stack(contacts, 1)  # robots, steps, RF LF RH LH
        np.savez_compressed(
            args.out / f"{goal}.npz",
            weights=np.array(weights),
            speeds=speeds,
            fell=fell.cpu().numpy(),
            contact=np.packbits(contact, axis=1),
            steps=contact.shape[1],
            dt=env.low_dt,
            seconds=args.seconds,
            settings=np.stack(settings, 1),
            **extra,
        )
        print(f"{goal}: fell {fell.float().mean():.1%}", flush=True)


def table(args):
    lines, names = [], {}
    for goal in goals_of(args.high):
        path = args.out / f"{goal}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        contact = np.unpackbits(z["contact"], axis=1, count=int(z["steps"]))
        names[goal], _ = end_gaits(
            contact.astype(bool), float(z["dt"]), float(z["seconds"]), z["fell"]
        )
        weights = "" if goal == "low" else f" (weights {np.round(z['weights'], 2)})"
        lines.append(f"== {TITLES[goal]}{weights}")
        for v in np.unique(z["speeds"]):
            at = names[goal][z["speeds"] == v]
            share = {g: np.mean(at == g) for g in COLOURS}
            listed = ", ".join(f"{g} {p:.0%}" for g, p in share.items() if p >= 0.005)
            lines.append(f"  {v:.1f} m/s: {listed}")
    np.savez(args.out / "names.npz", **names)
    (args.out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    names = np.load(args.out / "names.npz")
    goals = [g for g in goals_of(args.high) if g in names]
    shares = {}
    for goal in goals:
        speeds = np.load(args.out / f"{goal}.npz")["speeds"]
        vs = np.unique(speeds)
        shares[goal] = (
            vs,
            {
                g: np.array([np.mean(names[goal][speeds == v] == g) for v in vs])
                for g in COLOURS
            },
        )
    shown = [g for g in COLOURS if any(s[g].max() >= 0.005 for _, s in shares.values())]
    ink, muted, line = "#17202b", "#586473", "#d6dce3"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.edgecolor": line,
        }
    )
    cols = 2 if len(goals) > 1 else 1
    rows = math.ceil(len(goals) / cols)
    size = (8.0, 6.2) if cols > 1 else (6.0, 2.8)
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, sharey=True)
    for ax, goal in zip(axes.flat, goals):
        vs, s = shares[goal]
        bottom = np.zeros(len(vs))
        for g in shown:
            ax.bar(vs, s[g] * 100, 0.16, bottom=bottom, color=COLOURS[g],
                   edgecolor="white", linewidth=0.6)  # fmt: skip
            bottom += s[g] * 100
        ax.set_title(TITLES[goal], loc="left", fontsize=10.5, fontweight="semibold")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100], ["0", "50 %", "100 %"])
        ax.set_xticks([0.5, 1.5, 2.5, 3.5])
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("commanded speed (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("robots")
    for ax in axes.flat[len(goals) :]:
        ax.set_visible(False)
    handles = [
        Patch(facecolor=COLOURS[g], edgecolor=line if g == "between gaits" else
              COLOURS[g], label=g)
        for g in shown
    ]  # fmt: skip
    style = dict(frameon=False, fontsize=9.5, handlelength=1.0, handleheight=1.0)
    if cols > 1:  # legend on top, two rows
        fig.legend(handles=handles, loc="upper center", columnspacing=1.2,
                   ncol=math.ceil(len(shown) / 2), **style)  # fmt: skip
        fig.tight_layout(rect=(0, 0, 1, 0.89), h_pad=1.2, w_pad=1.0)
    else:  # legend on the right, one column
        fig.legend(handles=handles, loc="center right", **style)
        fig.tight_layout(rect=(0, 0, 0.72, 1))
    path = args.fig or args.out / "gait_share.png"
    fig.savefig(path, dpi=150, facecolor="white")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["run", "table", "figure"])
    ap.add_argument(
        "--high", choices=["triangle", "autopilot", "partial", "none"], required=True
    )
    ap.add_argument("--model", help="high-level checkpoint (default: models/)")
    ap.add_argument("--low", help="low-level checkpoint (default: models/)")
    ap.add_argument("--sigma", type=float, default=10.0, help="--high none: gain")
    ap.add_argument("--goals", nargs="*", help="only these goals (default: all)")
    ap.add_argument("--speeds", type=float, nargs="+", default=SPEEDS)
    ap.add_argument("--robots", type=int, default=512, help="robots per speed")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=11, help="start timings")
    ap.add_argument("--out", type=Path, help="default: logs/eval/gait_share/<high>")
    ap.add_argument("--fig", type=Path, help="figure path (default: in --out)")
    ap.add_argument("--backend", default="vsim", choices=["vsim", "mujoco"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    args.out = args.out or ROOT / "logs/eval/gait_share" / args.high
    {"run": run, "table": table, "figure": figure}[args.mode](args)


if __name__ == "__main__":
    main()
