"""Config of the Go2 goal-triangle high level (go2_osc_triangle.py).

The robot sections are the low level's (Go2OscLowCfg) with a nominal robot: no clock
noise, no load-sensing noise, no body or friction randomisation. The world is flat;
the only disturbances are the low level's training pushes (disturbances.push_*), on
high.push_prob of the robots. Commanded speeds span the low level's range
(commands.ranges.lin_vel_x).
"""

from gym.envs.base.legged_robot_config import LeggedRobotRunnerCfg
from gym.envs.go2.go2_osc_low_config import Go2OscLowCfg, Go2OscLowRunnerCfg

# States of the environment (described in go2_osc_triangle.py), in the order that the
# shipped models expect. Actor and critic can use different ones: without feet_cos and
# feet_sin in its list, for example, the actor does not know the timing of the contacts.
HIGH_OBS = [
    "speed_command",
    "v_mean",
    "weights",
    "clock_cos",
    "clock_sin",
    "feet_cos",
    "feet_sin",
    "tilt_mean",
    "tilt_swing",
    "settings_obs",
]

# Likewise for the states that the policy writes. A setting whose target is left out of
# actor.actions stays at its value in high.start.
HIGH_ACTIONS = [
    "step_frequency_target",
    "load_feedback_gain_target",
    "roll_feedback_gain_target",
    "pitch_feedback_gain_target",
]


class Go2OscTriangleCfg(Go2OscLowCfg):
    class env(Go2OscLowCfg.env):
        num_envs = 4096
        episode_length_s = 40.0

    class high:
        glide_s = 1.0  # time in which the settings reach a decision's new values
        speed_hold_s = [8.0, 20.0]  # time each commanded speed is held
        load_feedback_gain_min = 0.0  # lowest value the high level can set
        load_feedback_gain_max = 20.0
        roll_feedback_gain_max = 30.0  # [body weights per rad]
        pitch_feedback_gain_max = 30.0
        corner_prob = 0.1  # share of episodes whose weights sit at one corner
        push_prob = 0.5  # share of robots pushed in an episode
        body_length = 0.30  # [m] turns body rates into speeds
        feet_window_s = 2.0  # contacts used for the feet timing
        heading_gain = 0.0  # [1/s] turn-rate command per rad of heading error (0: none)
        heading_max = 0.5  # [rad/s] the low level's training turn rates

        class start:  # settings at the start of an episode
            step_frequency = 0.5  # middle of the low level's step-frequency band
            load_feedback_gain = 0.0
            roll_feedback_gain = 0.0
            pitch_feedback_gain = 0.0

    class osc(Go2OscLowCfg.osc):
        phase_noise = 0.0

    class robust(Go2OscLowCfg.robust):
        load_noise = 0.0
        load_gain = [1.0, 1.0]

    class disturbances(Go2OscLowCfg.disturbances):
        push_speed = 2.0  # [m/s] per axis, the low level's last training pushes

    class domain_randomization(Go2OscLowCfg.domain_randomization):
        class startup(Go2OscLowCfg.domain_randomization.startup):
            contact_friction_range = None
            link_mass_scale_range = None

        class episode(Go2OscLowCfg.domain_randomization.episode):
            scale_ranges = {}


class Go2OscTriangleRunnerCfg(LeggedRobotRunnerCfg):
    seed = 2
    runner_class_name = "Go2OscTriangleRunner"

    class low_level_actor(Go2OscLowRunnerCfg.actor):
        checkpoint = "{GYM_ROOT_DIR}/models/go2_osc_low/model_3500.pt"

    class actor(LeggedRobotRunnerCfg.actor):
        frequency = 1  # decisions per second
        obs = [*HIGH_OBS]
        actions = [*HIGH_ACTIONS]

        class noise:
            pass

    class critic(LeggedRobotRunnerCfg.critic):
        obs = [*HIGH_OBS]

        class reward:
            class weights:
                triangle = 1.0  # the three scores, by each robot's own goal weights
                speed = 0.0  # the scores one by one, the same for every robot
                energy = 0.0
                steady = 0.0

            class termination_weight:
                termination = 0.0  # a fall ends the episode; no extra penalty

    class algorithm(LeggedRobotRunnerCfg.algorithm):
        gamma = 0.95  # 1 - 1/20: horizon of one speed hold (decisions at 1 Hz)
        entropy_coef = 0.0

    class runner(LeggedRobotRunnerCfg.runner):
        experiment_name = "go2_osc_triangle"
        max_iterations = 360  # ~34 s each at 4096 robots: about 3.5 h with start-up
        save_interval = 25
