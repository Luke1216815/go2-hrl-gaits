# Go2 hierarchical RL with leg oscillators

Each leg of the Unitree Go2 has its own phase oscillator. A low-level policy makes the
feet follow the oscillators; a high-level policy tunes the oscillators once a second.
No gait is imposed. Built on [QGym](https://github.com/LampLighterLab/QGym).

| Task | Policy |
|---|---|
| `go2_osc_low` | low level (joint targets, 100 Hz) |
| `go2_osc_triangle` | high level: step frequency, feedback gain, roll and pitch gains (1 Hz) |
| `go2_osc_autopilot` | high level that can also keep its last settings |
| `go2_osc_partial_autopilot` | high level that moves its settings part of the way each second (share c = (1 + tanh a) / 2) |

## Setup and use

This is a fork of QGym (Q2) and keeps its tasks, tests and engines. Follow
[the setup and training guide](README_MUJOCO.md); in short:

```bash
uv sync --frozen
uv run --frozen python -m pytest -q
```

Choose the engine with `--backend mujoco` (CPU), `warp` or `vsim` (NVIDIA GPU; VSim is
licensed, see [thirdparty/README.md](thirdparty/README.md)).

```bash
uv run scripts/train.py --task go2_osc_autopilot --backend warp --headless
uv run scripts/play.py --task go2_osc_autopilot --experiment_name ../models \
                       --load_run go2_osc_autopilot --checkpoint 400
```

The shipped models in `models/` were trained before QGym moved root and body states to
each link's centre of mass. They still run, with small differences; see
[state reference points](README_MUJOCO.md#state-reference-points).

## Results

Gait share by speed (512 robots per speed, random start timings, 40 s):

**Hierarchical RL** (`go2_osc_triangle`)

![Hierarchical RL](results/gait_share_triangle.png)

**Hierarchical RL with autopilot** (`go2_osc_autopilot`)

![Hierarchical RL with autopilot](results/gait_share_autopilot.png)

**Hierarchical RL with partial autopilot** (`go2_osc_partial_autopilot`)

![Hierarchical RL with partial autopilot](results/gait_share_partial.png)

**Landscape of leg timings** (2.0 m/s)

![Landscape of leg timings at 2.0 m/s](results/landscape_2.0.png)
