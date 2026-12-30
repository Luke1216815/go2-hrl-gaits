import torch

from gym import GYM_ROOT_DIR
from learning.modules import Actor

from .on_policy_runner import OnPolicyRunner


class HierarchicalRunner(OnPolicyRunner):
    low_level_actor_class = Actor

    def parse_train_cfg(self, train_cfg):
        super().parse_train_cfg(train_cfg)
        self.low_level_cfg = train_cfg["low_level_actor"]

    def _set_up_alg(self):
        super()._set_up_alg()
        self.low_level_actor = self._load_low_level_actor()

    def _load_low_level_actor(self):
        cfg = self.low_level_cfg
        actor = self.low_level_actor_class(
            self.get_obs_size(cfg["obs"]), self.get_action_size(cfg["actions"]), **cfg
        )
        path = cfg["checkpoint"].format(GYM_ROOT_DIR=GYM_ROOT_DIR)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        actor.load_state_dict(saved["actor_state_dict"])
        return actor.to(self.device).requires_grad_(False).eval()

    def set_actions(self, actions_list, actions, disable_actions=False):
        super().set_actions(actions_list, actions, disable_actions)
        self.terminated = torch.zeros_like(self.env.terminated)
        self.timed_out = torch.zeros_like(self.env.timed_out)

    @torch.no_grad()
    def step_env(self):
        env = self.env
        targets = self.low_level_actor.act_inference(
            self.get_obs(self.low_level_cfg["obs"])
        )
        targets[self.terminated] = 0.0
        env.set_states(self.low_level_cfg["actions"], targets)
        env.step()
        # env.step() clears both flags, but an episode that ended stays ended.
        self.terminated |= env.terminated & ~self.timed_out
        self.timed_out |= env.timed_out & ~self.terminated
        env.terminated.copy_(self.terminated)
        env.timed_out.copy_(self.timed_out)

    def update_rewards_dict(self, rewards_dict, step):
        if step + 1 == self.n_policy_steps:
            self.fill_rewards(rewards_dict[step], self.env.dt * self.n_policy_steps)
