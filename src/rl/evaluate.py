"""Policy evaluation, tuning, and sensitivity routines for simulated inventory RL."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .environment import InventoryEnv


def make_blocks(
    demand: pd.Series,
    block_days: int,
    stride_days: int | None = None,
) -> list[pd.Series]:
    """Slice demand into sliding training blocks or non-overlapping evaluation blocks."""
    if block_days <= 0:
        raise ValueError("block_days must be positive.")
    if stride_days is None:
        return [demand.iloc[i : i + block_days] for i in range(0, len(demand), block_days)]
    if stride_days <= 0:
        raise ValueError("stride_days must be positive.")
    if len(demand) < block_days:
        return [demand.copy()]
    return [
        demand.iloc[i : i + block_days]
        for i in range(0, len(demand) - block_days + 1, stride_days)
    ]


def make_q_policy(Q: np.ndarray, actions: Sequence[int]) -> Callable[[InventoryEnv], int]:
    """Wrap a frozen Q-table as a greedy policy(env) callable."""

    def _policy(env: InventoryEnv) -> int:
        state = env.current_state()
        return int(actions[int(np.argmax(Q[state]))])

    return _policy


def run_policy_over_blocks(
    policy: Callable[[InventoryEnv], int],
    env_factory: Callable[[pd.Series], InventoryEnv],
    blocks: Sequence[pd.Series],
) -> dict[str, Any]:
    """Roll out policy over each block and return aggregate inventory performance metrics."""
    if not blocks:
        raise ValueError("blocks must not be empty.")

    total_reward = 0.0
    total_days = 0
    stockout_days = 0
    total_sold = 0
    total_demand = 0
    total_stock = 0
    records: list[dict[str, Any]] = []

    for block_idx, block in enumerate(blocks):
        env = env_factory(block)
        env.reset()
        done = False
        day = 0
        while not done:
            action = policy(env)
            _, reward, done, info = env.step(action)
            total_reward += float(reward)
            total_days += 1
            if info["unmet"] > 0:
                stockout_days += 1
            total_sold += int(info["sold"])
            total_demand += int(info["demand"])
            total_stock += int(info["stock"])
            records.append(
                {"block": block_idx, "day": day, "reward": float(reward), **info}
            )
            day += 1

    mean_reward_per_day = float(total_reward / float(total_days))
    stockout_rate = float(stockout_days / float(total_days))
    service_level = float(total_sold / float(total_demand)) if total_demand > 0 else 1.0
    average_stock = float(total_stock / float(total_days))

    return {
        "total_reward": float(total_reward),
        "mean_reward_per_day": mean_reward_per_day,
        "stockout_rate": stockout_rate,
        "service_level": service_level,
        "average_stock": average_stock,
        "days": int(total_days),
        "records": records,
    }


def _aggregate_seed_metrics(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "total_reward",
        "mean_reward_per_day",
        "stockout_rate",
        "service_level",
        "average_stock",
    )
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def tune_tabular_rl(
    trainer: Callable[..., tuple[np.ndarray, list[float]]],
    train_blocks: Sequence[pd.Series],
    val_blocks: Sequence[pd.Series],
    env_factory: Callable[[pd.Series], InventoryEnv],
    actions: Sequence[int],
    alpha_grid: Sequence[float],
    gamma_grid: Sequence[float],
    epsilon_schedule: tuple[float, float, float],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Grid-search alpha and gamma by mean validation reward across seeds."""
    rows: list[dict[str, Any]] = []
    best_reward = float("-inf")
    best_alpha = float(alpha_grid[0])
    best_gamma = float(gamma_grid[0])
    best_q_tables: list[np.ndarray] = []
    best_curves: list[list[float]] = []
    best_val_results: list[dict[str, Any]] = []

    for alpha in alpha_grid:
        for gamma in gamma_grid:
            q_tables: list[np.ndarray] = []
            curves: list[list[float]] = []
            val_results: list[dict[str, Any]] = []
            for seed in seeds:
                Q, curve = trainer(
                    env_factory=env_factory,
                    actions=actions,
                    alpha=float(alpha),
                    gamma=float(gamma),
                    epsilon_schedule=epsilon_schedule,
                    episodes=train_blocks,
                    seed=int(seed),
                )
                val_res = run_policy_over_blocks(
                    make_q_policy(Q, actions), env_factory, val_blocks
                )
                q_tables.append(Q)
                curves.append(curve)
                val_results.append(val_res)

            val_rewards = [float(r["total_reward"]) for r in val_results]
            mean_val = float(np.mean(val_rewards))
            rows.append(
                {
                    "alpha": float(alpha),
                    "gamma": float(gamma),
                    "mean_val_reward": mean_val,
                    "std_val_reward": float(np.std(val_rewards)),
                    "min_val_reward": float(np.min(val_rewards)),
                    "max_val_reward": float(np.max(val_rewards)),
                }
            )
            if mean_val > best_reward:
                best_reward = mean_val
                best_alpha = float(alpha)
                best_gamma = float(gamma)
                best_q_tables = q_tables
                best_curves = curves
                best_val_results = val_results

    best_seed_idx = int(
        np.argmax([float(r["total_reward"]) for r in best_val_results])
    )
    return {
        "best_alpha": best_alpha,
        "best_gamma": best_gamma,
        "best_mean_val_reward": best_reward,
        "table": pd.DataFrame(rows),
        "q_tables": best_q_tables,
        "representative_q_table": best_q_tables[best_seed_idx],
        "representative_seed": int(list(seeds)[best_seed_idx]),
        "learning_curves": best_curves,
    }


def evaluate_policy_comparison(
    blocks: Sequence[pd.Series],
    env_factory: Callable[[pd.Series], InventoryEnv],
    random_policies: Sequence[Callable[[InventoryEnv], int]],
    sS_callable: Callable[[InventoryEnv], int],
    q_tables: Sequence[np.ndarray],
    sarsa_tables: Sequence[np.ndarray],
    actions: Sequence[int],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate random, (s,S), Q-learning, and SARSA on blocks into a summary DataFrame."""
    rand_res = [
        run_policy_over_blocks(pol, env_factory, blocks) for pol in random_policies
    ]
    sS_res = run_policy_over_blocks(sS_callable, env_factory, blocks)
    q_res = [
        run_policy_over_blocks(make_q_policy(Q, actions), env_factory, blocks)
        for Q in q_tables
    ]
    sarsa_res = [
        run_policy_over_blocks(make_q_policy(Q, actions), env_factory, blocks)
        for Q in sarsa_tables
    ]

    policy_rows = [
        (
            "random",
            _aggregate_seed_metrics(rand_res),
            {"alpha": np.nan, "gamma": np.nan, "s": np.nan, "S": np.nan},
        ),
        (
            "sS",
            _aggregate_seed_metrics([sS_res]),
            {
                "alpha": np.nan,
                "gamma": np.nan,
                "s": metadata["s"],
                "S": metadata["S"],
            },
        ),
        (
            "q_learning",
            _aggregate_seed_metrics(q_res),
            {
                "alpha": metadata["q_alpha"],
                "gamma": metadata["q_gamma"],
                "s": np.nan,
                "S": np.nan,
            },
        ),
        (
            "sarsa",
            _aggregate_seed_metrics(sarsa_res),
            {
                "alpha": metadata["sarsa_alpha"],
                "gamma": metadata["sarsa_gamma"],
                "s": np.nan,
                "S": np.nan,
            },
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, metrics, params in policy_rows:
        rows.append(
            {
                "policy": name,
                "product": metadata["product"],
                **params,
                **metrics,
                "simulated": True,
            }
        )
    return pd.DataFrame(rows)


def run_sensitivity_analysis(
    train_blocks: Sequence[pd.Series],
    val_blocks: Sequence[pd.Series],
    env_builder: Callable[[pd.Series, float, float, int], InventoryEnv],
    actions: Sequence[int],
    sS_grid: Sequence[tuple[int, int]],
    q_trainer: Callable[..., tuple[np.ndarray, list[float]]],
    sarsa_trainer: Callable[..., tuple[np.ndarray, list[float]]],
    q_alpha: float,
    q_gamma: float,
    sarsa_alpha: float,
    sarsa_gamma: float,
    epsilon_schedule: tuple[float, float, float],
    seeds: Sequence[int],
    base_holding_rate: float,
    base_stockout_multiplier: float,
    base_lead_time: int,
    grid_search_fn: Callable[..., dict[str, Any]],
    sS_policy_fn: Callable[[int, int], Callable[[InventoryEnv], int]],
) -> pd.DataFrame:
    """Evaluate validation sensitivity across holding, stockout, and lead-time variations."""
    scenarios = [
        ("base", base_holding_rate, base_stockout_multiplier, base_lead_time),
        ("holding_rate_x0.5", 0.5 * base_holding_rate, base_stockout_multiplier, base_lead_time),
        ("holding_rate_x2", 2.0 * base_holding_rate, base_stockout_multiplier, base_lead_time),
        ("stockout_multiplier_x0.5", base_holding_rate, 0.5 * base_stockout_multiplier, base_lead_time),
        ("stockout_multiplier_x2", base_holding_rate, 2.0 * base_stockout_multiplier, base_lead_time),
        ("lead_time_1", base_holding_rate, base_stockout_multiplier, 1),
        ("lead_time_3", base_holding_rate, base_stockout_multiplier, 3),
    ]

    rows: list[dict[str, Any]] = []
    for label, hr, sm, lead in scenarios:
        def _env_fn(
            block: pd.Series,
            _hr: float = hr,
            _sm: float = sm,
            _lead: int = lead,
        ) -> InventoryEnv:
            return env_builder(block, _hr, _sm, _lead)

        sS_fit = grid_search_fn({"train": train_blocks}, _env_fn, sS_grid, period="train")
        sS_val = run_policy_over_blocks(
            sS_policy_fn(sS_fit["s"], sS_fit["S"]), _env_fn, val_blocks
        )

        q_vals = []
        sarsa_vals = []
        for seed in seeds:
            Q_q, _ = q_trainer(
                env_factory=_env_fn,
                actions=actions,
                alpha=q_alpha,
                gamma=q_gamma,
                epsilon_schedule=epsilon_schedule,
                episodes=train_blocks,
                seed=int(seed),
            )
            q_vals.append(
                run_policy_over_blocks(make_q_policy(Q_q, actions), _env_fn, val_blocks)[
                    "total_reward"
                ]
            )
            Q_s, _ = sarsa_trainer(
                env_factory=_env_fn,
                actions=actions,
                alpha=sarsa_alpha,
                gamma=sarsa_gamma,
                epsilon_schedule=epsilon_schedule,
                episodes=train_blocks,
                seed=int(seed),
            )
            sarsa_vals.append(
                run_policy_over_blocks(make_q_policy(Q_s, actions), _env_fn, val_blocks)[
                    "total_reward"
                ]
            )

        sS_rew = float(sS_val["total_reward"])
        q_rew = float(np.mean(q_vals))
        sarsa_rew = float(np.mean(sarsa_vals))
        q_margin = q_rew - sS_rew
        sarsa_margin = sarsa_rew - sS_rew
        rows.append(
            {
                "setting": label,
                "holding_rate": float(hr),
                "stockout_multiplier": float(sm),
                "lead_time_days": int(lead),
                "s_chosen": int(sS_fit["s"]),
                "S_chosen": int(sS_fit["S"]),
                "sS_val_reward": sS_rew,
                "q_learning_val_reward": q_rew,
                "sarsa_val_reward": sarsa_rew,
                "q_margin_vs_sS": q_margin,
                "sarsa_margin_vs_sS": sarsa_margin,
                "q_beats_sS": bool(q_margin > 0.0),
                "sarsa_beats_sS": bool(sarsa_margin > 0.0),
                "learned_beats_sS": bool(max(q_margin, sarsa_margin) > 0.0),
                "best_learned_margin": float(max(q_margin, sarsa_margin)),
                "simulated": True,
            }
        )

    return pd.DataFrame(rows)
