"""Left-right symmetric actor for the Go2 low level.

The policy is the average of a network and its mirror image,
pi(o) = (f(o) + M f(M o)) / 2, so mirrored states give mirrored actions exactly.
"""

import torch

from gym.envs.go2.go2_osc_low_config import GO2_DOF_NAMES, GO2_FOOT_NAMES
from learning.algorithms import get_algorithm_class
from learning.modules import Actor, Critic
from learning.runners import RUNNER_CLASSES, OnPolicyRunner


def swap_side(name):
    side = {"L": "R", "R": "L"}
    return name[0] + side[name[1]] + name[2:]


def _block(names, flip=()):
    perm = [names.index(swap_side(x)) for x in names]
    sign = [-1.0 if any(k in x for k in flip) else 1.0 for x in names]
    return perm, sign


JOINTS = _block(GO2_DOF_NAMES, flip=("hip",))
LEGS = _block(GO2_FOOT_NAMES)
VECTORS = {
    "base_lin_vel": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "base_ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
    "projected_gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "commands": ([0, 1, 2], [1.0, -1.0, -1.0]),
    "dof_pos_obs": JOINTS,
    "dof_vel": JOINTS,
    "dof_pos_target": JOINTS,
    "osc_cos": LEGS,
    "osc_sin": LEGS,
    "leg_frequency": LEGS,
    "osc_duty": ([0], [1.0]),
}


def _repeat(block, times):
    """The same block stacked `times` times (e.g. a short history)."""
    perm, sign = block
    width = len(perm)
    return [p + i * width for i in range(times) for p in perm], sign * times


VECTORS.update(
    {
        "gravity_obs": VECTORS["projected_gravity"],
        "foot_load_obs": LEGS,
        "dof_pos_hist": _repeat(JOINTS, 2),
        "dof_vel_hist": _repeat(JOINTS, 2),
        "ang_vel_hist": _repeat(VECTORS["base_ang_vel"], 2),
    }
)


def mirror_map(names):
    perm, sign = [], []
    for name in names:
        p, s = VECTORS[name]
        perm += [len(perm) + i for i in p]
        sign += s
    return torch.tensor(perm), torch.tensor(sign)


class SymActor(Actor):
    def __init__(self, num_obs, num_actions, obs, actions, **kwargs):
        super().__init__(num_obs, num_actions, obs=obs, actions=actions, **kwargs)
        perm, sign = mirror_map(obs)
        if len(perm) != num_obs:
            raise ValueError(f"Mirror map covers {len(perm)} of {num_obs} inputs")
        self.register_buffer("obs_perm", perm)
        self.register_buffer("obs_sign", sign)
        perm, sign = mirror_map(actions)
        self.register_buffer("act_perm", perm)
        self.register_buffer("act_sign", sign)

    def mirror_obs(self, x):
        return x[..., self.obs_perm] * self.obs_sign

    def mirror_act(self, x):
        return x[..., self.act_perm] * self.act_sign

    def act_inference(self, observations):
        both = torch.cat([observations, self.mirror_obs(observations)])
        if self._normalize_obs:
            with torch.no_grad():
                both = self.obs_rms(both)
        out, mirrored = self.NN(both).chunk(2)
        return (out + self.mirror_act(mirrored)) / 2

    def update_distribution(self, observations):
        mean = self.act_inference(observations)
        std = (self.std + self.std[self.act_perm]) / 2
        self.distribution = torch.distributions.Normal(mean, mean * 0.0 + std)


class Go2SymRunner(OnPolicyRunner):
    def _set_up_alg(self):
        names = list(self.env.actuated_dof_names)
        feet = list(self.env.robot_layout.body_groups["feet"])
        if names != GO2_DOF_NAMES or feet != GO2_FOOT_NAMES:
            raise ValueError("Mirror map assumes the Go2 joint and foot order")
        actor = SymActor(
            self.get_obs_size(self.actor_cfg["obs"]),
            self.get_action_size(self.actor_cfg["actions"]),
            **self.actor_cfg,
        )
        critic = Critic(self.get_obs_size(self.critic_cfg["obs"]), **self.critic_cfg)
        alg_class = get_algorithm_class(self.cfg["algorithm_class_name"])
        self.alg = alg_class(actor, critic, device=self.device, **self.alg_cfg)


RUNNER_CLASSES.setdefault(Go2SymRunner.__name__, Go2SymRunner)
