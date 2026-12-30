"""Config of the Go2 high level with a partial autopilot (go2_osc_partial_autopilot.py):
go2_osc_autopilot's config unchanged (cost 0.08 at full control, practice schedule,
heading hold, load feedback gain 15-20, training length)."""

from gym.envs.go2.go2_osc_autopilot_config import (
    Go2OscAutopilotCfg,
    Go2OscAutopilotRunnerCfg,
)


class Go2OscPartialAutopilotCfg(Go2OscAutopilotCfg):
    pass


class Go2OscPartialAutopilotRunnerCfg(Go2OscAutopilotRunnerCfg):
    runner_class_name = "Go2OscPartialAutopilotRunner"

    class runner(Go2OscAutopilotRunnerCfg.runner):
        experiment_name = "go2_osc_partial_autopilot"
