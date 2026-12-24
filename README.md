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
