from types import SimpleNamespace

import torch

from learning.utils import IterationMeans, Logger


def test_logger_aggregates_finished_episodes_and_iteration_values():
    logger = Logger()
    logger.initialize(
        num_envs=3,
        episode_dt=0.1,
        total_iterations=100,
        device="cpu",
    )
    logger.register_rewards(["first", "second"])

    rewards = {
        "first": torch.tensor([5.0, 5.0, 5.0]) * 0.1,
        "second": torch.tensor([3.0, 0.0, 2.0]) * 0.1,
    }
    for step in range(10):
        logger.log_rewards(rewards)
        logger.finish_step(torch.tensor([False, step == 9, step == 9]))

    averages = logger.reward_logs.get_average_rewards()
    torch.testing.assert_close(averages["first"], torch.tensor(5.0))
    torch.testing.assert_close(averages["second"], torch.tensor(1.0))
    torch.testing.assert_close(logger.reward_logs.get_average_time(), torch.tensor(1.0))

    target = SimpleNamespace(value=3.0)
    logger.register_category("algorithm", target, ["value"])
    logger.log_all_categories()
    assert logger.iteration_logs.get_all_logs("algorithm") == {"value": 3.0}


def test_iteration_means_count_the_chosen_robots_and_start_afresh():
    metrics = IterationMeans(["speed", "effort"])
    everyone, nobody = torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)
    first = torch.tensor([True, False])
    ignored = torch.tensor([4.0, float("nan")])
    metrics.add(
        {"speed": (torch.tensor([1.0, 3.0]), everyone), "effort": (ignored, first)}
    )
    metrics.add(
        {"speed": (torch.tensor([5.0, 7.0]), everyone), "effort": (ignored, nobody)}
    )
    metrics.finish_iteration()
    assert vars(metrics.means) == {"speed": 4.0, "effort": 4.0}

    metrics.add(
        {"speed": (torch.tensor([2.0, 2.0]), everyone), "effort": (ignored, nobody)}
    )
    metrics.finish_iteration()
    assert vars(metrics.means) == {"speed": 2.0, "effort": 0.0}
