"""Random and reorder-point (s,S) policies."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .environment import InventoryEnv
from .evaluate import run_policy_over_blocks


def random_policy(actions: Sequence[int], seed: int) -> Callable[[InventoryEnv], int]:
    """Return a seeded uniform random action-selection policy."""
    action_list = [int(a) for a in actions]
    rng = np.random.default_rng(seed)

    def _policy(_env: InventoryEnv) -> int:
        idx = int(rng.integers(0, len(action_list)))
        return action_list[idx]

    return _policy


def sS_policy(s: int, S: int) -> Callable[[InventoryEnv], int]:
    """Return a reorder-point (s, S) policy based on inventory position."""
    reorder_point = int(s)
    order_up_to = int(S)

    def _policy(env: InventoryEnv) -> int:
        inventory_position = int(env.stock) + sum(int(q) for q in env.pipeline)
        if inventory_position <= reorder_point:
            return max(0, order_up_to - inventory_position)
        return 0

    return _policy


def build_sS_grid(actions: Sequence[int], bin_width: int) -> list[tuple[int, int]]:
    """Build (s, S) pairs with s across the action set's bin range and S = s + positive action."""
    step = max(1, int(bin_width))
    max_action = max(int(a) for a in actions)
    s_values = list(range(0, max_action + 1, step))
    positive_actions = [int(a) for a in actions if int(a) > 0]
    return [(s, s + a) for s in s_values for a in positive_actions]


def grid_search_sS(
    period_data: Mapping[str, Sequence[pd.Series]],
    env_factory: Callable[[pd.Series], InventoryEnv],
    grid: Sequence[tuple[int, int]],
    period: str = "train",
    training_data_only: bool = True,
) -> dict[str, Any]:
    """Select (s, S) maximizing total reward strictly on the RL training period."""
    if not training_data_only or period != "train":
        raise ValueError(
            "grid_search_sS must run on the RL training period only (period='train')."
        )
    if not grid:
        raise ValueError("grid must not be empty.")

    train_blocks = period_data[period]
    rows: list[dict[str, Any]] = []
    best_s, best_S = grid[0]
    best_reward = float("-inf")

    for s, S in grid:
        res = run_policy_over_blocks(sS_policy(s, S), env_factory, train_blocks)
        reward = float(res["total_reward"])
        rows.append(
            {
                "s": int(s),
                "S": int(S),
                "total_reward": reward,
                "mean_reward_per_day": float(res["mean_reward_per_day"]),
                "stockout_rate": float(res["stockout_rate"]),
                "service_level": float(res["service_level"]),
                "average_stock": float(res["average_stock"]),
            }
        )
        if reward > best_reward:
            best_reward = reward
            best_s, best_S = int(s), int(S)

    return {
        "s": best_s,
        "S": best_S,
        "total_reward": best_reward,
        "table": pd.DataFrame(rows),
    }
