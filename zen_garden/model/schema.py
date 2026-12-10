from collections import defaultdict
from typing import Any, TypeVar, cast, List

import numpy as np

from zen_garden.config import Config
from zen_garden.model.component_types.parameter import GenericParameter
from zen_garden.model.component_types.variable import GenericVariable
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.workflow_step import workflow_step

T = TypeVar("T", bound=Element)


class ModelSchema:
    """Describe the complete element and index structure of a model."""

    @workflow_step(order=2, phase="Setup", label="Build model schema (blueprint only)")
    def __init__(self, config: Config):
        """Construct a model blueprint using configuration only."""
        self.config = config
        self.parameters: List[GenericParameter] = list()
        self.variables: List[GenericVariable] = list()
        self.expressions: List[GenericExpression] = list()
        self.constraints: List[GenericConstraint] = list()

    # TODO how to do these?
        # self.parameters_interpolation_off: dict[str, Any] | None = None
        # self.dict_technology_of_carrier: dict[str, list[str]] = {}
        # self.set_carriers: list[str] = []
        # self._set_hours_all_years: list[int] | None = None
        # self._set_years: list[int] | None = None

    # TODO masks (eg transport_technology) /sets (other than carrier / eg technology)?

    def add_parameter(self, parameter: GenericParameter):
        self.parameters.append(parameter)

    def add_variable(self, variable: GenericVariable):
        self.variables.append(variable)

    def add_expression(self, expression: GenericExpression):
        self.expressions.append(expression)

    def add_constraint(self, constraint: GenericConstraint):
        self.constraints.append(constraint)

        
