import importlib

from gym.utils.task_registry import task_registry

# Each task: (environment class, environment config, runner config), given as
# module paths relative to gym.envs so that importing gym.envs registers them.
TASKS = {
    "go2_osc_low": (
        (".go2.go2_osc_low", "Go2OscLow"),
        (".go2.go2_osc_low_config", "Go2OscLowCfg"),
        (".go2.go2_osc_low_config", "Go2OscLowRunnerCfg"),
    ),
    "go2_osc_triangle": (
        (".go2.go2_osc_triangle", "Go2OscTriangle"),
        (".go2.go2_osc_triangle_config", "Go2OscTriangleCfg"),
        (".go2.go2_osc_triangle_config", "Go2OscTriangleRunnerCfg"),
    ),
    "go2_osc_autopilot": (
        (".go2.go2_osc_autopilot", "Go2OscAutopilot"),
        (".go2.go2_osc_autopilot_config", "Go2OscAutopilotCfg"),
        (".go2.go2_osc_autopilot_config", "Go2OscAutopilotRunnerCfg"),
    ),
    "go2_osc_partial_autopilot": (
        (".go2.go2_osc_partial_autopilot", "Go2OscPartialAutopilot"),
        (".go2.go2_osc_partial_autopilot_config", "Go2OscPartialAutopilotCfg"),
        (".go2.go2_osc_partial_autopilot_config", "Go2OscPartialAutopilotRunnerCfg"),
    ),
}


def _load(module, symbol):
    loaded = getattr(importlib.import_module(module, __name__), symbol)
    globals()[symbol] = loaded
    return loaded


for task_name, (env_class, env_cfg, runner_cfg) in TASKS.items():
    task_registry.register(
        task_name, _load(*env_class), _load(*env_cfg)(), _load(*runner_cfg)()
    )
