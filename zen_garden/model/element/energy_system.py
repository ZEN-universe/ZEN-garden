"""Energy-system element definition."""

from pathlib import Path
from typing import ClassVar

import pandas as pd

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.constraint.energy_system import (
    ENERGY_SYSTEM_CONSTRAINTS,
)
from zen_garden.model.component.expression.energy_system import (
    ENERGY_SYSTEM_EXPRESSIONS,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system import ENERGY_SYSTEM_PARAMETERS
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.energy_system import ENERGY_SYSTEM_SETS
from zen_garden.model.component.set.set import SetDeclaration
from zen_garden.model.component.variable.energy_system import ENERGY_SYSTEM_VARIABLES
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.element.element import Element


class EnergySystem(Element):
    """Class defining a standard energy system."""

    name = "EnergySystem"
    label = "energy_system"
    singleton = True
    own_parameters: ClassVar[list[type[GenericParameter]]] = ENERGY_SYSTEM_PARAMETERS
    own_sets: ClassVar[list[SetDeclaration]] = ENERGY_SYSTEM_SETS
    carbon_emissions_annual_limit: pd.Series
    variables: ClassVar[list[type[GenericVariable]]] = ENERGY_SYSTEM_VARIABLES
    expressions: ClassVar[list[type[GenericExpression]]] = ENERGY_SYSTEM_EXPRESSIONS
    constraints: ClassVar[list[type[GenericConstraint]]] = ENERGY_SYSTEM_CONSTRAINTS
    weight_representative_hours: pd.Series | None
    duration_representative_hours_storage: pd.Series | None

    def _initialize(self) -> None:
        """Initialize values populated during time-series processing."""
        self.weight_representative_hours = None
        self.duration_representative_hours_storage = None

    def _get_input_path(self) -> Path:
        """Return the singleton energy-system input folder."""
        return Path(self.dataset_path_resolver.folder_of_set(self.label))

    def finalize_input_data(self) -> None:
        """Scale annual emissions limits to the modeled fraction of a year."""
        fraction_year = (
            self.config.system.unaggregated_time_steps_per_year
            / self.config.system.total_hours_per_year
        )
        self.carbon_emissions_annual_limit *= fraction_year
