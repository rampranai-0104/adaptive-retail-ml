"""Unit tests for Phase 6 simulated inventory RL modules (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from src.rl.baselines import grid_search_sS
from src.rl.demand import daily_demand_series, trailing_mean_level
from src.rl.environment import InventoryEnv
from src.rl.product import choose_product
from src.rl.q_learning import q_learning_update, train_q_learning
from src.rl.sarsa import sarsa_update, train_sarsa


class _TrainOnlyPeriodDict(dict):
    """Mapping subclass that raises KeyError on any key other than 'train'."""

    def __getitem__(self, key: object) -> object:
        if key != "train":
            raise KeyError(f"Forbidden period key accessed: {key!r}")
        return super().__getitem__(key)

    def get(self, key: object, default: object = None) -> object:
        if key != "train":
            raise KeyError(f"Forbidden period key accessed: {key!r}")
        return super().get(key, default)


def test_stock_never_negative() -> None:
    rng = np.random.default_rng(7)
    demand = rng.integers(0, 60, size=500)
    env = InventoryEnv(
        demand=demand,
        price=2.0,
        unit_cost=1.2,
        holding_rate=0.02,
        stockout_multiplier=1.0,
        lead_time_days=2,
    )
    env.reset()
    for _ in range(500):
        action = int(rng.choice([0, 10, 25, 50]))
        _, _, done, info = env.step(action)
        assert info["stock"] >= 0
        assert info["unmet"] >= 0
        assert env.stock >= 0
        if done:
            break


def test_reward_matches_hand_example() -> None:
    # 3-day synthetic case: demand=[5, 3, 8], lead_time=1, price=10.0, unit_cost=4.0,
    # holding_rate=0.05, stockout_multiplier=1.5.
    # Day 0: start stock=0, pipe=[0]. Arrive=0, avail=0, demand=5 -> sold=0, unmet=5, end_stock=0.
    #   order=10 -> pipe=[10]. rev=0, ord=40, hold=0, stkout=1.5*10*5=75 -> reward=-115.
    # Day 1: arrive=10, avail=10, demand=3 -> sold=3, unmet=0, end_stock=7.
    #   order=0 -> pipe=[0]. rev=30, ord=0, hold=0.05*4*7=1.4, stkout=0 -> reward=28.6.
    # Day 2: arrive=0, avail=7, demand=8 -> sold=7, unmet=1, end_stock=0.
    #   order=2 -> pipe=[2]. rev=70, ord=8, hold=0, stkout=1.5*10*1=15 -> reward=47.0.
    env = InventoryEnv(
        demand=[5, 3, 8],
        price=10.0,
        unit_cost=4.0,
        holding_rate=0.05,
        stockout_multiplier=1.5,
        lead_time_days=1,
    )
    env.reset()

    _, r0, done0, info0 = env.step(10)
    assert not done0
    assert info0["revenue"] == pytest.approx(0.0, abs=1e-9)
    assert info0["order_cost"] == pytest.approx(40.0, abs=1e-9)
    assert info0["holding_cost"] == pytest.approx(0.0, abs=1e-9)
    assert info0["stockout_cost"] == pytest.approx(75.0, abs=1e-9)
    assert info0["sold"] == 0
    assert info0["unmet"] == 5
    assert info0["stock"] == 0
    assert r0 == pytest.approx(-115.0, abs=1e-9)

    _, r1, done1, info1 = env.step(0)
    assert not done1
    assert info1["revenue"] == pytest.approx(30.0, abs=1e-9)
    assert info1["order_cost"] == pytest.approx(0.0, abs=1e-9)
    assert info1["holding_cost"] == pytest.approx(1.4, abs=1e-9)
    assert info1["stockout_cost"] == pytest.approx(0.0, abs=1e-9)
    assert info1["sold"] == 3
    assert info1["unmet"] == 0
    assert info1["stock"] == 7
    assert r1 == pytest.approx(28.6, abs=1e-9)

    _, r2, done2, info2 = env.step(2)
    assert done2
    assert info2["revenue"] == pytest.approx(70.0, abs=1e-9)
    assert info2["order_cost"] == pytest.approx(8.0, abs=1e-9)
    assert info2["holding_cost"] == pytest.approx(0.0, abs=1e-9)
    assert info2["stockout_cost"] == pytest.approx(15.0, abs=1e-9)
    assert info2["sold"] == 7
    assert info2["unmet"] == 1
    assert info2["stock"] == 0
    assert r2 == pytest.approx(47.0, abs=1e-9)


def test_lead_time_respected() -> None:
    lead_time = 2
    env = InventoryEnv(
        demand=[0, 0, 0, 0],
        price=5.0,
        unit_cost=2.0,
        lead_time_days=lead_time,
    )
    env.reset()

    _, _, _, info0 = env.step(15)  # order placed on t=0
    assert info0["arriving"] == 0
    assert info0["stock"] == 0

    _, _, _, info1 = env.step(0)  # t=1: order has NOT arrived yet
    assert info1["arriving"] == 0
    assert info1["stock"] == 0

    _, _, _, info2 = env.step(0)  # t=2 == 0 + L: order arrives now
    assert info2["arriving"] == 15
    assert info2["stock"] == 15


def test_q_learning_updates_known_entry() -> None:
    Q = np.array([[1.0, 2.0], [3.0, 7.0]], dtype=float)
    updated = q_learning_update(
        Q=Q,
        state=0,
        action_idx=1,
        reward=5.0,
        next_state=1,
        done=False,
        alpha=0.25,
        gamma=0.9,
    )
    # target = 5.0 + 0.9 * max(3.0, 7.0) = 11.3
    # Q_new = 0.75 * 2.0 + 0.25 * 11.3 = 1.5 + 2.825 = 4.325
    assert updated == pytest.approx(4.325, abs=1e-12)
    assert Q[0, 1] == pytest.approx(4.325, abs=1e-12)


def test_sarsa_uses_next_action() -> None:
    Q_q = np.array([[1.0, 2.0], [3.0, 9.0]], dtype=float)
    Q_s = Q_q.copy()

    q_val = q_learning_update(
        Q=Q_q,
        state=0,
        action_idx=0,
        reward=4.0,
        next_state=1,
        done=False,
        alpha=0.5,
        gamma=0.8,
    )
    # Q-learning target uses max(3.0, 9.0) = 9.0 -> target = 4 + 0.8*9 = 11.2 -> 0.5*1 + 0.5*11.2 = 6.1
    # SARSA chooses next_action_idx=0 (value 3.0) -> target = 4 + 0.8*3 = 6.4 -> 0.5*1 + 0.5*6.4 = 3.7
    s_val = sarsa_update(
        Q=Q_s,
        state=0,
        action_idx=0,
        reward=4.0,
        next_state=1,
        next_action_idx=0,
        done=False,
        alpha=0.5,
        gamma=0.8,
    )
    assert q_val == pytest.approx(6.1, abs=1e-12)
    assert s_val == pytest.approx(3.7, abs=1e-12)
    assert s_val != pytest.approx(q_val)


def test_product_rule_deterministic_and_threshold() -> None:
    # 10-day period: 2011-01-01 to 2011-01-10. min_share=0.6 requires >= 6 distinct sales days.
    rows = []
    # LOW_SHARE: 5 days x 100 units = 500 total units (below 0.6 -> excluded!)
    for d in range(1, 6):
        rows.append(
            {
                "StockCode": "A_LOW",
                "Description": "Below Share Product",
                "Quantity": 100,
                "UnitPrice": 2.0,
                "InvoiceDate": pd.Timestamp(f"2011-01-{d:02d} 10:00:00"),
                "is_cancellation": False,
                "is_non_product": False,
            }
        )
    # TIE_B and TIE_A: both 7 days x 10 units = 70 units (above 0.6); tie goes to smaller code TIE_A
    for code in ("TIE_B", "TIE_A"):
        for d in range(1, 8):
            rows.append(
                {
                    "StockCode": code,
                    "Description": f"Desc {code}",
                    "Quantity": 10,
                    "UnitPrice": 3.0,
                    "InvoiceDate": pd.Timestamp(f"2011-01-{d:02d} 11:00:00"),
                    "is_cancellation": False,
                    "is_non_product": False,
                }
            )
    tx = pd.DataFrame(rows)
    chosen_code, chosen_desc, share, units = choose_product(
        tx, "2011-01-01", "2011-01-10", min_share=0.6
    )
    assert chosen_code == "TIE_A"
    assert chosen_desc == "Desc TIE_A"
    assert share == pytest.approx(0.7)
    assert units == 70


def test_sS_grid_uses_training_period_only() -> None:
    train_blocks = [pd.Series([5, 10, 8, 6, 4])]
    val_blocks = [pd.Series([12, 14, 9])]
    period_data = _TrainOnlyPeriodDict({"train": train_blocks, "validation": val_blocks})

    def _env_factory(block: pd.Series) -> InventoryEnv:
        return InventoryEnv(demand=block, price=5.0, unit_cost=2.0, lead_time_days=1)

    res = grid_search_sS(
        period_data=period_data,
        env_factory=_env_factory,
        grid=[(0, 10), (5, 15)],
        period="train",
        training_data_only=True,
    )
    assert (res["s"], res["S"]) in {(0, 10), (5, 15)}
    with pytest.raises(ValueError, match="training period"):
        grid_search_sS(
            period_data=period_data,
            env_factory=_env_factory,
            grid=[(0, 10)],
            period="validation",
            training_data_only=True,
        )


def test_seeded_training_reproducible() -> None:
    demand = pd.Series([10, 5, 0, 12, 8, 6, 15, 3, 7, 9])
    actions = [0, 5, 10, 15]

    def _env_factory(_ep: int) -> InventoryEnv:
        return InventoryEnv(demand=demand, price=4.0, unit_cost=2.0, lead_time_days=1)

    Q1, c1 = train_q_learning(_env_factory, actions, alpha=0.1, gamma=0.95, episodes=6, seed=3)
    Q2, c2 = train_q_learning(_env_factory, actions, alpha=0.1, gamma=0.95, episodes=6, seed=3)
    np.testing.assert_array_equal(Q1, Q2)
    assert c1 == c2

    S1, sc1 = train_sarsa(_env_factory, actions, alpha=0.1, gamma=0.95, episodes=6, seed=3)
    S2, sc2 = train_sarsa(_env_factory, actions, alpha=0.1, gamma=0.95, episodes=6, seed=3)
    np.testing.assert_array_equal(S1, S2)
    assert sc1 == sc2


def test_demand_series_no_lookahead() -> None:
    tx = pd.DataFrame(
        {
            "StockCode": ["P1", "P1", "P1"],
            "Quantity": [10, 20, 30],
            "UnitPrice": [1.0, 1.0, 1.0],
            "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-01-02", "2011-01-04"]),
            "is_cancellation": [False, False, False],
            "is_non_product": [False, False, False],
        }
    )
    demand = daily_demand_series(tx, "P1", "2011-01-01", "2011-01-05")
    assert demand.tolist() == [10, 20, 0, 30, 0]

    levels = trailing_mean_level(demand, window=7)
    assert levels.iloc[0] == pytest.approx(0.0)
    assert levels.iloc[1] == pytest.approx(10.0)
    assert levels.iloc[2] == pytest.approx(15.0)
    assert levels.iloc[3] == pytest.approx(10.0)
    assert levels.iloc[4] == pytest.approx(15.0)

    # Mutating day 3 must not alter trailing_mean_level at day 3
    demand_mutated = demand.copy()
    demand_mutated.iloc[3] = 999
    levels_mutated = trailing_mean_level(demand_mutated, window=7)
    assert levels_mutated.iloc[3] == pytest.approx(levels.iloc[3])
