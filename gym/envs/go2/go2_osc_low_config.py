"""Config of the Go2 oscillator low level (go2_osc_low.py)."""

from gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotRunnerCfg

GO2_DOF_NAMES = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]
GO2_FOOT_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

DEFAULT_POSE = {
    "FL_hip_joint": 0.1,
    "FR_hip_joint": -0.1,
    "RL_hip_joint": 0.1,
    "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8,
    "FR_thigh_joint": 0.8,
    "RL_thigh_joint": 1.0,
    "RR_thigh_joint": 1.0,
    "calf_joint": -1.5,
}

ACTOR_OBS = [
    "base_lin_vel",
    "base_ang_vel",
    "gravity_obs",
    "commands",
    "dof_pos_obs",
    "dof_vel",
    "dof_pos_target",
    "osc_cos",
    "osc_sin",
    "leg_frequency",
    "osc_duty",
    "foot_load_obs",
    "dof_pos_hist",
    "dof_vel_hist",
    "ang_vel_hist",
]
CRITIC_OBS = [
    *ACTOR_OBS,
    "base_height",
    "foot_load",
    "osc_rate",
    "yaw_avg",
    "drift",
    "fb_gain",
    "privileged",
]


class Go2OscLowCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        episode_length_s = 20.0

    class asset(LeggedRobotCfg.asset):
        file = "{GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf"
        vsim_visual_mesh_dir = "{GYM_ROOT_DIR}/thirdparty/vlearn/assets/go2/assets"
        foot_name = "foot"
        end_effector_names = ["foot"]
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base", "Head_upper", "Head_lower"]
        joint_damping = 0.1
        rotor_inertia = [0.01] * 12

        class robot_layout:
            version = "go2_v1"
            dof_names = GO2_DOF_NAMES
            actuated_dof_names = GO2_DOF_NAMES
            body_groups = {"feet": GO2_FOOT_NAMES}

    class vsim_attributes:
        self_collisions = True

    class init_state(LeggedRobotCfg.init_state):
        default_joint_angles = DEFAULT_POSE
        reset_mode = "reset_to_range"
        pos = [0.0, 0.0, 0.42]
        dof_pos_range = {
            name: [value - 0.05, value + 0.05] for name, value in DEFAULT_POSE.items()
        }
        dof_vel_range = {"hip": [0.0, 0.0], "thigh": [0.0, 0.0], "calf": [0.0, 0.0]}
        root_pos_range = [
            [0.0, 0.0],  # x
            [0.0, 0.0],  # y
            [0.42, 0.42],  # z
            [0.0, 0.0],  # roll
            [0.0, 0.0],  # pitch
            [0.0, 0.0],  # yaw
        ]
        root_vel_range = [
            [0.0, 2.0],  # x
            [0.0, 0.0],  # y
            [0.0, 0.0],  # z
            [0.0, 0.0],  # roll
            [0.0, 0.0],  # pitch
            [0.0, 0.0],  # yaw
        ]

    class control(LeggedRobotCfg.control):
        stiffness = {"hip": 20.0, "thigh": 20.0, "calf": 20.0}  # [N m / rad]
        damping = {"hip": 0.5, "thigh": 0.5, "calf": 0.5}  # [N m s / rad]
        ctrl_frequency = 100
        desired_sim_frequency = 500
        action_clip = 10.0  # [scaled action units]

    class commands(LeggedRobotCfg.commands):
        resampling_time = 5.0  # [s]
        accel = 1.0  # [m/s^2] the commanded speed glides to each new value
        straight_prob = 0.25  # share of commands with no turning
        # the top speed rises from 1.0 m/s to the full range by iteration 1500
        speed_curriculum = [1.0, 1500]

        class ranges:
            lin_vel_x = [0.3, 3.5]  # [m/s]
            lin_vel_y = 0.0
            yaw_vel = 0.5  # [rad/s]

    class osc:
        leg_order = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]  # lags behind FR
        omega_limits = [1.0, 4.5]  # step frequency [Hz]
        cycle_length = [0.2, 1.2]  # stride length [m]: sets the frequency band
        duty_range = [0.3, 0.8]  # stance share
        duty_sweep = 0.6  # [m] most ground travel of a foot per stance
        omega_redraw_s = [1.0, 4.0]  # new frequency and stance-share goals
        offset_redraw_s = [2.0, 6.0]  # new lag goal
        glide_s = [1.0, 3.0]  # time to reach a new goal
        drift_hz = 0.15  # largest per-leg drift
        phase_noise = 0.05  # [Hz] white noise on each leg's rate

    class disturbances:
        push_interval_s = [4.0, 8.0]
        push_speed = 1.5  # [m/s] per horizontal axis (2.0 after sharpen)
        payload_kg = [-1.0, 6.0]
        payload_offset = [0.15, 0.08]  # [m] x, y
        motor_strength = [0.8, 1.2]  # per joint
        weak_leg = [0.3, 0.3]  # chance of a weak leg, its lowest strength

    class robust:
        curriculum_iters = 900  # disturbances ramp in over this many iterations
        steps_per_iter = 24  # control steps per iteration
        shove_n = 50.0  # [N] steady shove on the body
        shove_s = [0.5, 2.0]  # shove duration
        shove_interval_s = [3.0, 8.0]
        change_s = [5.0, 10.0]  # new motor strength and payload
        delay_substeps = 5  # control delay, up to this many physics steps
        load_gain = [0.7, 1.3]  # foot-load sensing gain per leg
        load_noise = 0.05  # foot-load sensing noise [body weights]
        tilt_bias = 0.03  # gravity-sensor bias

    class termination:
        tilt_limit = 0.5  # fall when the body's up axis drops below this
        body_contact_n = 1.0  # [N] fall on any body contact above this

    class push_robots(LeggedRobotCfg.push_robots):
        toggle = False

    class domain_randomization(LeggedRobotCfg.domain_randomization):
        class startup(LeggedRobotCfg.domain_randomization.startup):
            contact_friction_range = [0.2, 1.25]
            link_mass_scale_range = [0.9, 1.1]

        class episode(LeggedRobotCfg.domain_randomization.episode):
            scale_ranges = {"p_gains": [0.8, 1.2], "d_gains": [0.8, 1.2]}

    class reward_settings(LeggedRobotCfg.reward_settings):
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        max_contact_force = 600.0
        base_height_target = 0.4
        contact = 0.05  # a foot is on the ground above this load [body weights]
        min_height = 0.3  # [m]
        yaw_sigma = 0.01
        yaw_avg_s = 0.5
        foot_lift = 0.08  # [m] swing height at mid-swing
        foot_radius = 0.022  # [m]
        foot_height_sigma = 0.02  # [m]
        td_sigma = 0.03  # touchdown phase error [cycles]
        td_air_s = 0.02  # time in the air before a contact counts as a touchdown
        td_miss = 1.25  # [cycles] without a touchdown: the leg scores 0
        gait_ramp = [1000, 2000, 0.5]  # timing terms: from 0.5 to 1 over these its
        body_ramp = [2000, 3000]  # body terms: from 0 to 1 over these iterations
        body_band = [0.26, 0.34]  # [m] body height band
        knee_min = 0.08  # [m] lowest knee height
        calf_length = 0.213  # [m] knee to foot

    class scaling(LeggedRobotCfg.scaling):
        base_lin_vel = 1.0
        base_ang_vel = 1.0
        base_height = 1.0
        commands = 1.0
        dof_pos_obs = 1.0
        dof_vel = 1.0
        dof_pos_target = 0.25
        osc_duty = 1.0
        yaw_avg = 1.0


class Go2OscLowRunnerCfg(LeggedRobotRunnerCfg):
    runner_class_name = "Go2OscLowRunner"

    class actor(LeggedRobotRunnerCfg.actor):
        hidden_dims = [256, 256, 128]
        obs = ACTOR_OBS
        actions = ["dof_pos_target"]
        add_noise = True

        class noise:
            base_lin_vel = 0.15
            base_ang_vel = 0.075
            gravity_obs = 0.03
            dof_pos_obs = 0.015
            dof_vel = 0.15
            foot_load_obs = 0.05
            dof_pos_hist = 0.015
            dof_vel_hist = 0.15
            ang_vel_hist = 0.075

    class critic(LeggedRobotRunnerCfg.critic):
        hidden_dims = [256, 256, 128]
        obs = CRITIC_OBS

        class reward:
            class weights:
                # task
                lin_vel = 4.0
                yaw_rate = 2.0
                upright = 1.0
                height = 1.5
                # following the oscillators
                gait_match = 5.0
                touchdown = 2.5
                foot_height = 2.0
                # smoothness
                action_rate = 0.01
                action_rate2 = 0.001
                hip = 1.0
                slip = 0.5
                collision = 1.0
                # body motion (ramped in over reward_settings.body_ramp)
                body_rate = 0.05
                body_vz = 3.0
                body_roll = 200.0
                body_pitch_mean = 50.0
                body_band = 1.0
                knee_low = 1.0

            class termination_weight:
                termination = 15.0

    class algorithm(LeggedRobotRunnerCfg.algorithm):
        gamma = 0.995
        rollout_size = 4096 * 24
        batch_size = 4096 * 6
        max_gradient_steps = 20

    class runner(LeggedRobotRunnerCfg.runner):
        experiment_name = "go2_osc_low"
        max_iterations = 3500
        save_interval = 100
        sharpen_after = 3000  # then: fixed action noise, no entropy bonus,
        sharpen_std = 0.3  # timing weights x3, stronger pushes
        sharpen_weights = {"gait_match": 15.0, "touchdown": 7.5}
        sharpen_push_speed = 2.0
