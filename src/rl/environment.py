"""Single-product inventory simulator."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .demand import compute_tercile_edges, discretize_demand_level, trailing_mean_level


class InventoryEnv:
    """Simulated single-product discrete-day inventory environment."""

    def __init__(
        self,
        demand: Sequence[int] | pd.Series | np.ndarray,
        price: float,
        unit_cost: float,
        holding_rate: float = 0.02,
        stockout_multiplier: float = 1.0,
        lead_time_days: int = 2,
        mean_daily_demand: float | None = None,
        tercile_edges: tuple[float, float] | None = None,
        max_inventory_bins: int = 40,
        trailing_window: int = 7,
    ) -> None:
        if lead_time_days < 0:
            raise ValueError("lead_time_days must be non-negative.")
        self.demand_values = np.asarray(demand, dtype=int)
        if len(self.demand_values) == 0:
            raise ValueError("demand must not be empty.")

        self.price = float(price)
        self.unit_cost = float(unit_cost)
        self.holding_rate = float(holding_rate)
        self.stockout_multiplier = float(stockout_multiplier)
        self.lead_time_days = int(lead_time_days)
        self.max_inventory_bins = int(max_inventory_bins)
        self.n_demand_levels = 3
        self.n_states = self.max_inventory_bins * self.n_demand_levels

        m = (
            float(mean_daily_demand)
            if mean_daily_demand is not None
            else float(np.mean(self.demand_values))
        )
        self.bin_width = max(1, round(m / 2.0))
        self.trailing_means = trailing_mean_level(
            pd.Series(self.demand_values, dtype=float),
            window=trailing_window,
        ).to_numpy(dtype=float)
        self.tercile_edges = (
            tercile_edges
            if tercile_edges is not None
            else compute_tercile_edges(self.trailing_means)
        )

        self.stock: int = 0
        self.pipeline: list[int] = [0] * self.lead_time_days
        self.t: int = 0

    def encode_state(self, stock: int, day_idx: int) -> int:
        """Encode (stock, trailing demand tercile) into a discrete state index."""
        inv_bin = min(max(0, int(stock) // self.bin_width), self.max_inventory_bins - 1)
        clamped_day = min(max(0, int(day_idx)), len(self.demand_values) - 1)
        level = discretize_demand_level(
            float(self.trailing_means[clamped_day]),
            self.tercile_edges,
        )
        return int(inv_bin * self.n_demand_levels + level)

    def current_state(self) -> int:
        """Return the encoded state for the current day."""
        return self.encode_state(self.stock, self.t)

    def reset(self) -> int:
        """Reset stock, in-transit pipeline, and day index to start of episode."""
        self.stock = 0
        self.pipeline = [0] * self.lead_time_days
        self.t = 0
        return self.current_state()

    def step(self, action: float) -> tuple[int, float, bool, dict[str, Any]]:
        """Advance one day: receive due order, serve demand, place order, compute reward."""
        if self.t >= len(self.demand_values):
            raise RuntimeError("Episode has already terminated; call reset().")

        order_qty = max(0, int(action))
        arriving = self.pipeline.pop(0) if self.lead_time_days > 0 else order_qty
        available = max(0, self.stock + arriving)

        demand_today = int(self.demand_values[self.t])
        sold = min(available, demand_today)
        unmet = max(0, demand_today - available)
        self.stock = max(0, available - sold)

        if self.lead_time_days > 0:
            self.pipeline.append(order_qty)

        revenue = float(self.price * sold)
        order_cost = float(self.unit_cost * order_qty)
        holding_cost = float(self.holding_rate * self.unit_cost * self.stock)
        stockout_cost = float(self.stockout_multiplier * self.price * unmet)
        reward = revenue - order_cost - holding_cost - stockout_cost

        self.t += 1
        done = self.t >= len(self.demand_values)
        next_state = self.current_state()

        info: dict[str, Any] = {
            "revenue": revenue,
            "order_cost": order_cost,
            "holding_cost": holding_cost,
            "stockout_cost": stockout_cost,
            "sold": int(sold),
            "unmet": int(unmet),
            "stock": int(self.stock),
            "demand": demand_today,
            "arriving": int(arriving),
            "order_qty": int(order_qty),
        }
        return next_state, reward, done, info
