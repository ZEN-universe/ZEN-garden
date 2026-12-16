"""The optimization model: the linopy model plus the component registries
(sets, parameters, expressions, variables, constraints) from all elements."""

from typing import TYPE_CHECKING

from linopy import Model as LinopyModel

from zen_garden.model.lazy_build import LazyBuilder
from zen_garden.model.registries.constraint import ConstraintRegistry
from zen_garden.model.registries.expression import (
    ExpressionKey,
    ExpressionRegistry,
    ExpressionValue,
)
from zen_garden.model.registries.mask import MaskRegistry
from zen_garden.model.registries.parameter import ParameterRegistry
from zen_garden.model.registries.set_registry import SetRegistry
from zen_garden.model.registries.variable import VariableRegistry

if TYPE_CHECKING:
    from zen_garden.model.schema import ModelSchema
    from zen_garden.service_container import ServiceContainer


class OptimizationModel:
    """Store optimization-model sets, parameters, variables, and constraints."""

    def __init__(
        self,
        service_container: "ServiceContainer",
        model_schema: "ModelSchema",
    ):
        self.model_schema = model_schema
        self.lp_model = LinopyModel(solver_dir=self.config.solver.solver_dir)
        self.sets = service_container.build(SetRegistry)
        # Injected services: unit_converter, model_schema, element_registry;
        # explicit arguments: lp_model and sets.
        self.variables = service_container.build(
            VariableRegistry, lp_model=self.lp_model, sets=self.sets
        )
        self.parameters = ParameterRegistry(sets=self.sets)
        self.masks = MaskRegistry()
        # Expressions are model-construction artifacts rather than input data.
        self.expressions = ExpressionRegistry()
        # Linopy excludes constant objective offsets from its objective object.
        # Store the offset so reported objective values retain the complete value.
        self.objective_constant = 0.0
        self.constraints = ConstraintRegistry(lp_model=self.lp_model)
        # Builds parameters, masks and expressions when first read (lazy_build).
        self.builder = LazyBuilder()

    @property
    def config(self):
        """Return the canonical configuration from the model schema."""
        return self.model_schema.config

    def add_variable(self, *args, **kwargs):
        """Add variables to the model.
        See :meth:`zen_garden.model.registries.variable.VariableRegistry.add_variable`.
        """
        self.variables.add_variable(*args, **kwargs)

    def add_parameter(self, *args, **kwargs):
        """Add parameters to the model.
        See :meth:`~zen_garden.model.registries.parameter.ParameterRegistry`.
        """
        self.parameters.add_parameter(*args, **kwargs)

    def add_expression(
        self, name: ExpressionKey, expression: ExpressionValue, **metadata
    ) -> None:
        """Register a reusable expression created during model construction."""
        self.expressions.add(name, expression, **metadata)

    def add_constraint(self, *args, **kwargs):
        """Add constraints to the model.
        See :meth:`~zen_garden.model.registries.constraint.ConstraintRegistry`.
        """
        self.constraints.add_constraint(*args, **kwargs)
