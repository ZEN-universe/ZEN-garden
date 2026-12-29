"""Results that one step of a rolling horizon passes on to the next.

Capacity that is built in one step is existing capacity in the next one, and
emissions add up. :class:`HorizonState` holds the parameters that change because
of this. All other input data
(:class:`~zen_garden.input.input_data.PreparedInputData`) stays the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from zen_garden.input.input_data import ENERGY_SYSTEM_ELEMENT

if TYPE_CHECKING:
    from zen_garden.input.input_data import ElementId, LoadedInputData

HORIZON_PARAMETERS = frozenset(
    {
        "capacity_existing",
        "capacity_existing_energy",
        "capex_capacity_existing",
        "capex_capacity_existing_energy",
        "capacity_investment_existing",
        "capacity_investment_existing_energy",
        "lifetime_existing",
        "carbon_emissions_cumulative_existing",
    }
)
"""Names of the parameters that change between the steps of a rolling horizon."""


class HorizonState:
    """The input data that changes between the steps of a rolling horizon.

    It starts with the loaded input data (:meth:`initial`) and is updated with the
    solution after each step. The model of the next step reads it.

    Attributes:
        values: The values of the :data:`HORIZON_PARAMETERS` by element and
            parameter name.
        existing_capacity_ids: The identifiers of the existing capacities of each
            technology.
    """

    def __init__(
        self,
        values: dict[ElementId, dict[str, Any]],
        existing_capacity_ids: dict[str, Any],
        interval_between_years: int,
    ) -> None:
        """Create a state.

        Args:
            values: See the attributes of the class.
            existing_capacity_ids: See the attributes of the class.
            interval_between_years: Number of years between two modeled years.
        """
        self.values = values
        self.existing_capacity_ids = existing_capacity_ids
        self.interval_between_years = interval_between_years

    @classmethod
    def initial(
        cls, loaded: LoadedInputData, interval_between_years: int
    ) -> HorizonState:
        """Return the state before the first step. The loaded data is not changed."""
        values = {
            element: {
                name: value
                for name, value in loaded.values[element].items()
                if name in HORIZON_PARAMETERS
            }
            for element in loaded.elements
        }
        return cls(values, dict(loaded.existing_capacity_ids), interval_between_years)

    def add_capacity_addition(
        self,
        technology: ElementId,
        lifetime: float,
        step_horizon: list[int],
        capacity_addition: pd.DataFrame,
        capex: pd.DataFrame,
        capacity_addition_energy: pd.DataFrame | None = None,
        capex_energy: pd.DataFrame | None = None,
    ) -> None:
        """Add the newly built capacity to the existing capacity.

        The remaining lifetime of the existing capacity is reduced, also if
        nothing is built.

        Args:
            technology: The technology.
            lifetime: Lifetime of a newly built capacity.
            step_horizon: The years whose decisions are kept.
            capacity_addition: Built capacity by location (rows) and year.
            capex: Capex of the built capacity by location (rows) and year.
            capacity_addition_energy: Built energy capacity of a storage
                technology.
            capex_energy: Capex of the built energy capacity.
        """
        values = self.values[technology]
        # reduce lifetime of existing capacities and add new remaining lifetime
        delta_lifetime = step_horizon[-1] - step_horizon[0]
        values["lifetime_existing"] = (
            values["lifetime_existing"]
            - self.interval_between_years * (delta_lifetime + 1)
        ).clip(lower=0)
        additions = [("", capacity_addition[step_horizon], capex[step_horizon])]
        if capacity_addition_energy is not None and capex_energy is not None:
            additions.append(
                (
                    "_energy",
                    capacity_addition_energy[step_horizon],
                    capex_energy[step_horizon],
                )
            )
        if all((addition.stack() == 0).all() for _, addition, _ in additions):
            return

        # add new identifiers for the existing capacities
        existing_ids = self.existing_capacity_ids[technology.name]
        index_step_horizon = list(range(len(step_horizon)))
        new_ids = [int(max(existing_ids)) + 1 + idx for idx in index_step_horizon]
        self.existing_capacity_ids[technology.name] = np.append(existing_ids, new_ids)
        # add new remaining lifetime
        lifetime_existing = values["lifetime_existing"].unstack()
        lifetime_existing[new_ids] = [
            lifetime - self.interval_between_years * (delta_lifetime - idx + 1)
            for idx in index_step_horizon
        ]
        values["lifetime_existing"] = cast(pd.Series, lifetime_existing.stack())
        # add new existing capacity and its capex
        for suffix, new_capacity, new_capex in additions:
            for name, new_values in (
                ("capacity_existing" + suffix, new_capacity),
                ("capex_capacity_existing" + suffix, new_capex),
            ):
                existing = values[name].unstack()
                existing[new_ids] = new_values
                values[name] = existing.stack()

    def add_capacity_investment(
        self,
        technology: ElementId,
        step_horizon: list[int],
        capacity_investment: pd.DataFrame,
        capacity_investment_energy: pd.DataFrame | None = None,
    ) -> None:
        """Add the newly invested capacity to the invested capacity.

        Args:
            technology: The technology.
            step_horizon: The years whose decisions are kept.
            capacity_investment: Invested capacity by location (rows) and year.
            capacity_investment_energy: Invested energy capacity of a storage
                technology.
        """
        values = self.values[technology]
        investments = [("", capacity_investment)]
        if capacity_investment_energy is not None:
            investments.append(("_energy", capacity_investment_energy))
        for suffix, investment in investments:
            new_investment = investment[step_horizon].fillna(0)
            if (new_investment.stack() == 0).all():
                continue
            name = "capacity_investment_existing" + suffix
            existing = values[name].unstack()
            existing[step_horizon] = new_investment
            values[name] = existing.stack()

    def set_cumulative_emissions(self, cumulative: float, annual: float) -> None:
        """Set the carbon emissions before the next step.

        Args:
            cumulative: Cumulative emissions at the end of the last year of the
                step.
            annual: Emissions of this year, which are also emitted in the years up
                to the next modeled year.
        """
        self.values[ENERGY_SYSTEM_ELEMENT]["carbon_emissions_cumulative_existing"] = (
            cumulative + annual * (self.interval_between_years - 1)
        )
