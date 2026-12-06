"""Tabular SARSA."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from .environment import InventoryEnv
from .q_learning import (
    _make_episode_env,
    greedy_rollout,
    resolve_epsilon,
    select_epsilon_greedy,
)


def sarsa_update(
    Q: np.ndarray,
    state: int,
    action_idx: int,
    reward: float,
    next_state: int,
    next_action_idx: int,
    done: bool,
    alpha: float,
    gamma: float,
) -> float:
    """Apply one on-policy tabular SARSA update and return the updated Q value."""
    next_val = 0.0 if done else float(Q[next_state, next_action_idx])
    target = float(reward) + float(gamma) * next_val
    Q[state, action_idx] = (1.0 - float(alpha)) * float(Q[state, action_idx]) + float(alpha) * target
    return float(Q[state, action_idx])


def train_sarsa(
    env_factory: Callable[..., InventoryEnv],
    actions: Sequence[int],
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_schedule: tuple[float, float, float] | Callable[[int, int], float] = (1.0, 0.05, 0.6),
    episodes: int | Iterable[Any] = 22,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Train on-policy tabular SARSA over episodes and return (Q_table, learning_curve)."""
    episode_items = list(range(episodes)) if isinstance(episodes, int) else list(episodes)
    n_episodes = len(episode_items)
    if n_episodes == 0:
        raise ValueError("At least one training episode is required.")

    sample_env = _make_episode_env(env_factory, episode_items[0])
    Q = np.zeros((sample_env.n_states, len(actions)), dtype=float)
    rng = np.random.default_rng(seed)
    learning_curve: list[float] = []

    for ep_idx, ep_item in enumerate(episode_items):
        env = _make_episode_env(env_factory, ep_item)
        state = env.reset()
        epsilon = resolve_epsilon(ep_idx, n_episodes, epsilon_schedule)
        action_idx = select_epsilon_greedy(Q, state, epsilon, rng)
        ep_reward = 0.0
        done = False

        while not done:
            next_state, reward, done, _ = env.step(actions[action_idx])
            next_action_idx = (
                0 if done else select_epsilon_greedy(Q, next_state, epsilon, rng)
            )
            sarsa_update(
                Q,
                state,
                action_idx,
                reward,
                next_state,
                next_action_idx,
                done,
                alpha,
                gamma,
            )
            state = next_state
            action_idx = next_action_idx
            ep_reward += float(reward)

        learning_curve.append(ep_reward)

    return Q, learning_curve


__all__ = ["greedy_rollout", "sarsa_update", "train_sarsa"]
