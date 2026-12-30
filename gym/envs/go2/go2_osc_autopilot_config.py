"""Config of the Go2 goal-triangle high level with an autopilot (go2_osc_autopilot.py):
go2_osc_triangle's config plus the price of a second in control, the practice schedule
for training from scratch, the heading hold and a floor on the load feedback gain
(15-20 instead of 0-20)."""

from gym.envs.go2.go2_osc_triangle_config import (
    HIGH_ACTIONS,
    HIGH_OBS,
    Go2OscTriangleCfg,
    Go2OscTriangleRunnerCfg,
)


class Go2OscAutopilotCfg(Go2OscTriangleCfg):
    class high(Go2OscTriangleCfg.high):
        practice_iterations = 100  # every robot forced (no cost) up to here
        fade_iterations = 100  # then forcing fades out while the cost rises
        practice_floor = 0.2  # share of robots still forced after the fade, to the end
        forced_act_prob = [0.2, 1.0]  # forced robots act each second with this chance
        heading_gain = 1.0  # [1/s] turn-rate command per rad of heading error
        load_feedback_gain_min = 15.0  # always on: the gaits are limit cycles

        class start(Go2OscTriangleCfg.high.start):
            load_feedback_gain = 15.0


class Go2OscAutopilotRunnerCfg(Go2OscTriangleRunnerCfg):
    runner_class_name = "Go2OscAutopilotRunner"

    class actor(Go2OscTriangleRunnerCfg.actor):
        obs = [*HIGH_OBS, "stride_obs"]
        actions = ["high_level_gain", *HIGH_ACTIONS]

    class critic(Go2OscTriangleRunnerCfg.critic):
        obs = [*HIGH_OBS, "stride_obs"]

        class reward(Go2OscTriangleRunnerCfg.critic.reward):
            class weights(Go2OscTriangleRunnerCfg.critic.reward.weights):
                intervention = 0.08  # per second in control (~10 % of the reward)

    class runner(Go2OscTriangleRunnerCfg.runner):
        experiment_name = "go2_osc_autopilot"
        max_iterations = 400  # ~34 s each at 4096 robots: about 3.8 h with start-up
