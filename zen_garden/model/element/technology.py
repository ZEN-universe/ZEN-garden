"""Class defining technologies."""

import logging
from typing import ClassVar, cast

import numpy as np
import pandas as pd

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.constraint.technology import TECHNOLOGY_CONSTRAINTS
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology import TECHNOLOGY_EXPRESSIONS
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.parameter.technology import TECHNOLOGY_PARAMETERS
from zen_garden.model.component.set.set import SetDeclaration
from zen_garden.model.component.set.technology import TECHNOLOGY_SETS
from zen_garden.model.component.variable.technology import TECHNOLOGY_VARIABLES
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.element.element import Element

logger = logging.getLogger(__name__)


class Technology(Element):
    """Defines parameters, variables and constraints holding for all technologies."""

    # set label
    label = "set_technologies"
    location_type: str | None = None
    reference_carrier: list[str]
    lifetime: pd.Series
    lifetime_existing: pd.Series
    own_parameters: ClassVar[list[type[GenericParameter]]] = TECHNOLOGY_PARAMETERS
    variables: ClassVar[list[type[GenericVariable]]] = TECHNOLOGY_VARIABLES
    own_sets: ClassVar[list[SetDeclaration]] = TECHNOLOGY_SETS
    expressions: ClassVar[list[type[GenericExpression]]] = TECHNOLOGY_EXPRESSIONS
    constraints: ClassVar[list[type[GenericConstraint]]] = TECHNOLOGY_CONSTRAINTS

    def initialize_reference_carrier(self):
        """Retrieves and stores information on reference."""
        self.reference_carrier = cast(
            list[str],
            self.element_data_loader.extract_carriers(carrier_type="reference_carrier"),
        )
        self.model_schema.set_technology_of_carrier(self.name, self.reference_carrier)

    def prepare_input_data(self) -> None:
        """Load the vintage set needed by existing-capacity parameters."""
        self.set_technologies_existing = (
            self.element_data_loader.extract_set_technologies_existing()
        )

    def finalize_input_data(self) -> None:
        """Annualize costs and calculate outstanding existing-capacity CAPEX."""
        fraction_year = self.calculate_fraction_of_year()
        annualized_attributes = (
            "opex_specific_fixed",
            "opex_specific_fixed_energy",
            "capex_specific_conversion",
            "capex_specific_storage",
            "capex_specific_storage_energy",
            "capex_specific_transport",
            "capex_per_distance_transport",
        )
        for attribute in annualized_attributes:
            if hasattr(self, attribute):
                setattr(self, attribute, getattr(self, attribute) * fraction_year)

        self.capex_capacity_existing = self.calculate_capex_of_capacities_existing()
        if hasattr(self, "capacity_existing_energy"):
            self.capex_capacity_existing_energy = (
                self.calculate_capex_of_capacities_existing(storage_energy=True)
            )

    def calculate_capex_of_capacities_existing(self, storage_energy=False):
        """This method calculates the annualized capex of the existing capacities.

        :param storage_energy: boolean if energy storage
        :return: capex of existing capacities
        """
        capacities_existing = (
            self.capacity_existing_energy if storage_energy else self.capacity_existing
        )
        return self.calculate_capex_of_capacities(
            capacities_existing, storage_energy=storage_energy
        )

    def calculate_capex_of_capacities(self, capacities, storage_energy=False):
        """Calculates the capex of all existing capacities at once.

        Child classes override this with a vectorized calculation. This fallback
        evaluates calculate_capex_of_single_capacity row by row.

        :param capacities: existing capacities indexed by location and
            technology vintage
        :param storage_energy: boolean if energy capacity or power capacity
        :return: capex of existing capacities
        """
        kwargs = {"storage_energy": True} if storage_energy else {}
        return capacities.to_frame().apply(
            lambda _capacity_existing: self.calculate_capex_of_single_capacity(
                _capacity_existing.squeeze(), _capacity_existing.name, **kwargs
            ),
            axis=1,
        )

    def calculate_capex_of_single_capacity(self, capacity, index, **kwargs):
        """Calculates annualized capex of existing capacity, implemented in child class.

        :param args: arguments
        """
        raise NotImplementedError

    @staticmethod
    def _first_value_per_location(series, locations):
        """Vectorized equivalent of ``series[location].iloc[0]`` per location.

        :param series: series whose first index level is the location
        :param locations: locations for which the first value is returned
        :return: numpy array with the first value of each location
        """
        first_level = series.index.get_level_values(0)
        is_first = ~first_level.duplicated()
        first_values = pd.Series(
            series.to_numpy()[is_first], index=first_level[is_first]
        )
        missing = pd.Index(locations).difference(first_values.index)
        if len(missing) > 0:
            raise KeyError(f"Locations {list(missing)} not in index of {series.name}")
        return first_values.reindex(locations).to_numpy()

    def calculate_fraction_of_year(self):
        """Calculate fraction of year."""
        # only account for fraction of year
        fraction_year = (
            self.config.system.unaggregated_time_steps_per_year
            / self.config.system.total_hours_per_year
        )
        return fraction_year

    def add_new_capacity_addition_tech(
        self,
        capacity_addition: pd.DataFrame,
        capex: pd.DataFrame,
        step_horizon: list,
        capacity_addition_energy: pd.DataFrame | None = None,
        capex_energy: pd.DataFrame | None = None,
    ):
        """Adds the newly built capacity to the existing capacity.

        :param capacity_addition: pd.Series of newly built capacity of technology
        :param capex: pd.Series of capex of newly built capacity of technology
        :param step_horizon: current horizon step
        """
        system = self.config.system
        # reduce lifetime of existing capacities and add new remaining lifetime
        delta_lifetime = step_horizon[-1] - step_horizon[0]
        self.lifetime_existing = (
            self.lifetime_existing
            - system.interval_between_years * (delta_lifetime + 1)
        ).clip(lower=0)
        # new capacity
        new_capacity_addition = capacity_addition[step_horizon]
        new_capex = capex[step_horizon]
        new_capacity_addition_energy = (
            capacity_addition_energy[step_horizon]
            if capacity_addition_energy is not None
            else None
        )
        new_capex_energy = (
            capex_energy[step_horizon] if capex_energy is not None else None
        )
        # if at least one value unequal to zero
        has_power_addition = not (new_capacity_addition.stack() == 0).all()
        has_energy_addition = (
            new_capacity_addition_energy is not None
            and not (new_capacity_addition_energy.stack() == 0).all()
        )
        if has_power_addition or has_energy_addition:
            # add new index to set_technologies_existing
            index_step_horizon = list(range(len(step_horizon)))
            index_new_technology = [
                int(max(self.set_technologies_existing)) + 1 + idx
                for idx in index_step_horizon
            ]
            self.set_technologies_existing = np.append(
                self.set_technologies_existing, index_new_technology
            )
            # add new remaining lifetime
            lifetime = self.lifetime_existing.unstack()
            lifetime[index_new_technology] = [
                self.lifetime[0]
                - system.interval_between_years * (delta_lifetime - idx + 1)
                for idx in index_step_horizon
            ]
            self.lifetime_existing = cast(pd.Series, lifetime.stack())

            additions: tuple[tuple[str, pd.DataFrame, pd.DataFrame], ...] = (
                ("", new_capacity_addition, new_capex),
            )
            if (
                new_capacity_addition_energy is not None
                and new_capex_energy is not None
            ):
                additions += (
                    ("_energy", new_capacity_addition_energy, new_capex_energy),
                )
            for suffix, new_capacity, new_capacity_capex in additions:
                capacity_existing = getattr(self, "capacity_existing" + suffix)
                capex_capacity_existing = getattr(
                    self, "capex_capacity_existing" + suffix
                )
                # add new existing capacity
                capacity_existing = capacity_existing.unstack()
                capacity_existing[index_new_technology] = new_capacity
                setattr(self, "capacity_existing" + suffix, capacity_existing.stack())
                # calculate capex of existing capacity
                capex_capacity_existing = capex_capacity_existing.unstack()
                capex_capacity_existing[index_new_technology] = new_capacity_capex
                setattr(
                    self,
                    "capex_capacity_existing" + suffix,
                    capex_capacity_existing.stack(),
                )

    def add_new_capacity_investment(
        self,
        capacity_investment: pd.DataFrame,
        step_horizon: list,
        capacity_investment_energy: pd.DataFrame | None = None,
    ):
        """Adds the newly invested capacity to the list of invested capacity.

        :param capacity_investment: pd.Series of newly built capacity of technology
        :param step_horizon: optimization time step
        """
        new_capacity_investment = capacity_investment[step_horizon]
        new_capacity_investment = new_capacity_investment.fillna(0)
        new_capacity_investment_energy = (
            capacity_investment_energy[step_horizon].fillna(0)
            if capacity_investment_energy is not None
            else None
        )
        investments: tuple[tuple[str, pd.DataFrame], ...] = (
            ("", new_capacity_investment),
        )
        if new_capacity_investment_energy is not None:
            investments += (("_energy", new_capacity_investment_energy),)
        for suffix, new_investment in investments:
            if not (new_investment.stack() == 0).all():
                capacity_investment_existing = getattr(
                    self, "capacity_investment_existing" + suffix
                )
                # add new existing invested capacity
                capacity_investment_existing = capacity_investment_existing.unstack()
                capacity_investment_existing[step_horizon] = new_investment
                setattr(
                    self,
                    "capacity_investment_existing" + suffix,
                    capacity_investment_existing.stack(),
                )
