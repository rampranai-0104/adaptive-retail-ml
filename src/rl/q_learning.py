"""Tabular Q-Learning."""

import inspect
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from .environment import InventoryEnv


def resolve_epsilon(
    ep_idx: int,
    n_episodes: int,
    epsilon_schedule: tuple[float, float, float] | Callable[[int, int], float],
) -> float:
    """Compute exploration rate epsilon for episode ep_idx."""
    if callable(epsilon_schedule):
        return float(epsilon_schedule(ep_idx, n_episodes))
    eps_start, eps_end, decay_fraction = epsilon_schedule
    decay_episodes = max(1, round(float(decay_fraction) * n_episodes))
    if ep_idx >= decay_episodes:
        return float(eps_end)
    if decay_episodes == 1:
        return float(eps_end)
    frac = float(ep_idx) / float(decay_episodes - 1)
    return float(eps_start + (eps_end - eps_start) * frac)


def select_epsilon_greedy(
    Q: np.ndarray,
    state: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Choose an action index using epsilon-greedy exploration."""
    if rng.random() < epsilon:
        return int(rng.integers(0, Q.shape[1]))
    return int(np.argmax(Q[state]))


def _make_episode_env(env_factory: Callable[..., InventoryEnv], ep_item: Any) -> InventoryEnv:
    params = inspect.signature(env_factory).parameters
    if len(params) == 0:
        return env_factory()
    return env_factory(ep_item)


def q_learning_update(
    Q: np.ndarray,
    state: int,
    action_idx: int,
    reward: float,
    next_state: int,
    done: bool,
    alpha: float,
    gamma: float,
) -> float:
    """Apply one tabular Q-learning TD update and return the updated Q value."""
    best_next = 0.0 if done else float(np.max(Q[next_state]))
    target = float(reward) + float(gamma) * best_next
    Q[state, action_idx] = (1.0 - float(alpha)) * float(Q[state, action_idx]) + float(alpha) * target
    return float(Q[state, action_idx])


def train_q_learning(
    env_factory: Callable[..., InventoryEnv],
    actions: Sequence[int],
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_schedule: tuple[float, float, float] | Callable[[int, int], float] = (1.0, 0.05, 0.6),
    episodes: int | Iterable[Any] = 22,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Train tabular Q-learning over episodes and return (Q_table, learning_curve)."""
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
        ep_reward = 0.0
        done = False

        while not done:
            action_idx = select_epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, done, _ = env.step(actions[action_idx])
            q_learning_update(Q, state, action_idx, reward, next_state, done, alpha, gamma)
            state = next_state
            ep_reward += float(reward)

        learning_curve.append(ep_reward)

    return Q, learning_curve


def greedy_rollout(
    env: InventoryEnv,
    Q: np.ndarray,
    actions: Sequence[int],
) -> list[dict[str, Any]]:
    """Evaluate a frozen Q-table greedily over one episode and return per-day records."""
    state = env.reset()
    records: list[dict[str, Any]] = []
    done = False
    day = 0

    while not done:
        action_idx = int(np.argmax(Q[state]))
        action = int(actions[action_idx])
        next_state, reward, done, info = env.step(action)
        records.append(
            {
                "day": day,
                "state": int(state),
                "action_idx": action_idx,
                "action": action,
                "reward": float(reward),
                **info,
            }
        )
        state = next_state
        day += 1

    return records
