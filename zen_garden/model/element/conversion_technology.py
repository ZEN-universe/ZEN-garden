"""Class defining conversion technologies."""

import logging
from typing import ClassVar, cast

import numpy as np
import pandas as pd
from typing_extensions import override

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.constraint.conversion_technology import (
    CONVERSION_TECHNOLOGY_CONSTRAINTS,
)
from zen_garden.model.component.expression.conversion_technology import (
    CONVERSION_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.conversion_technology import (
    CONVERSION_TECHNOLOGY_PARAMETERS,
)
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.conversion_technology import (
    CONVERSION_TECHNOLOGY_SETS,
)
from zen_garden.model.component.set.set import SetDeclaration
from zen_garden.model.component.variable.conversion_technology import (
    CONVERSION_TECHNOLOGY_VARIABLES,
)
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.element.technology import Technology

logger = logging.getLogger(__name__)


class ConversionTechnology(Technology):
    """Class defining conversion technologies."""

    # set label
    label = "set_conversion_technologies"
    location_type = "set_nodes"
    own_parameters: ClassVar[list[type[GenericParameter]]] = (
        CONVERSION_TECHNOLOGY_PARAMETERS
    )
    variables: ClassVar[list[type[GenericVariable]]] = CONVERSION_TECHNOLOGY_VARIABLES
    own_sets: ClassVar[list[SetDeclaration]] = CONVERSION_TECHNOLOGY_SETS
    expressions: ClassVar[list[type[GenericExpression]]] = (
        CONVERSION_TECHNOLOGY_EXPRESSIONS
    )
    constraints: ClassVar[list[type[GenericConstraint]]] = (
        CONVERSION_TECHNOLOGY_CONSTRAINTS
    )

    @override
    def _initialize(self):
        """Retrieves and stores information on reference, input and output carriers."""
        # get reference carrier from class <Technology>
        super().initialize_reference_carrier()
        # define input and output carrier
        self.input_carrier = cast(
            list[str],
            self.element_data_loader.extract_carriers(carrier_type="input_carrier"),
        )
        self.output_carrier = cast(
            list[str],
            self.element_data_loader.extract_carriers(carrier_type="output_carrier"),
        )
        self.model_schema.set_technology_of_carrier(
            self.name, self.input_carrier + self.output_carrier
        )
        # check if reference carrier in input and output carriers and
        #   set technology to correspondent carrier
        self.input_data_checks.check_carrier_configuration(
            input_carrier=self.input_carrier,
            output_carrier=self.output_carrier,
            reference_carrier=self.reference_carrier,
            name=self.name,
        )

    def calculate_capex_of_single_capacity(self, capacity, index, **kwargs):
        """This method calculates the annualized capex of a single existing capacity.

        :param capacity: existing capacity of technology
        :param index: index of capacity specifying node and time
        :return: annualized capex of a single existing capacity
        """
        if capacity == 0:
            return 0
        capex = self.capex_specific_conversion[index[0]].iloc[0] * capacity

        return capex

    @override
    def calculate_capex_of_capacities(self, capacities, storage_energy=False):
        """Vectorized version of calculate_capex_of_single_capacity.

        :param capacities: existing capacities indexed by node and vintage
        :param storage_energy: unused for conversion technologies
        :return: annualized capex of existing capacities
        """
        capacity = capacities.to_numpy(dtype=float)
        capex_specific = self._first_value_per_location(
            self.capex_specific_conversion, capacities.index.get_level_values(0)
        )
        capex = np.where(capacity == 0, 0.0, capex_specific * capacity)
        return pd.Series(capex, index=capacities.index)
