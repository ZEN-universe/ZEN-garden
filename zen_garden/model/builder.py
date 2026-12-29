"""Build the optimization model from the components of all element types.

One :class:`ModelBuilder` is created per construction run. It is both the
orchestrator and the build context:

* :meth:`ModelBuilder.build` collects the components of the model schema and
  builds them in phases: sets, parameters, masks, variables, expressions,
  constraints and finally the objective.
* Every component's ``build`` receives the builder. Set hooks (``get_data``,
  ``get_combinations``) read the model schema, the network topology and the
  input data from it. Formulation hooks (``define``, ``compute``,
  ``get_mask``, ``get_bounds``, ``should_construct``) receive a
  :class:`~zen_garden.model.model_view.ModelView` on the builder, whose reads
  go through :meth:`ModelBuilder.require`.
* Parameters, masks and expressions are built on first read
  (:mod:`zen_garden.model.lazy_build`): a component that another one reads
  through ``m`` is built at that moment, so the order of the component lists
  does not matter.

The model schema is the single source of truth for the components and the
element types they belong to (see :mod:`zen_garden.model.component_registry`).
"""

from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import psutil
from linopy import LinearExpression

from zen_garden.model.component.building_blocks import HasMasks
from zen_garden.model.component.component import GenericComponent
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component_registry import COMPONENT_KINDS, ComponentKind
from zen_garden.model.lazy_build import LazyBuilder

if TYPE_CHECKING:
    from zen_garden.input.input_data import PreparedInputData
    from zen_garden.input.network_topology import NetworkTopology
    from zen_garden.input.unit_converter import UnitConverter
    from zen_garden.model.component.mask.mask import GenericMask
    from zen_garden.model.element_type import Owner
    from zen_garden.model.horizon_state import HorizonState
    from zen_garden.model.optimization_model import OptimizationModel
    from zen_garden.model.schema import ModelSchema
    from zen_garden.model.time_steps import TimeStepsDicts

logger = logging.getLogger(__name__)


def measure_run_time(func: Callable) -> Callable:
    """Log run time and memory of a build phase when diagnostics are on."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if not self.config.solver.run_diagnostics:
            return func(self, *args, **kwargs)

        start_time = time.perf_counter()
        result = func(self, *args, **kwargs)
        run_time = time.perf_counter() - start_time
        logger.debug(f"Function {func.__name__} took {run_time:.4f} seconds to run.")
        mem_usage = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        logger.debug(f"Memory usage: {mem_usage:0.1f} MB")
        return result

    return wrapper


class ModelBuilder:
    """Build the components of all element types into one optimization model.

    Args:
        model_schema: The model schema (configuration and components).
        input_data: The parameter values, units and carriers of all elements.
        horizon_state: The input data that changes between the steps of a rolling
            horizon, e.g. the existing capacity.
        unit_converter: The base units.
        network_topology: Nodes and edges.
        time_steps: The time-step mappings.
        optimization_model: The (empty) model the components are built into.
    """

    def __init__(
        self,
        model_schema: "ModelSchema",
        input_data: "PreparedInputData",
        horizon_state: "HorizonState",
        unit_converter: "UnitConverter",
        network_topology: "NetworkTopology",
        time_steps: "TimeStepsDicts",
        optimization_model: "OptimizationModel",
    ):
        self.model_schema = model_schema
        self.input_data = input_data
        self.horizon_state = horizon_state
        self.unit_converter = unit_converter
        self.network_topology = network_topology
        self.time_steps = time_steps
        self.optimization_model = optimization_model
        self._lazy = LazyBuilder()
        self._components: dict[ComponentKind, list[type[GenericComponent]]] = {
            kind: [] for kind in COMPONENT_KINDS
        }
        self._masks: list[type[GenericMask]] = []

    @property
    def config(self):
        """Return the canonical configuration from the model schema."""
        return self.model_schema.config

    # Build context -------------------------------------------------------------

    def owner_of(self, component: type[GenericComponent]) -> "Owner":
        """Return the element type that ``component`` belongs to.

        Raises:
            KeyError: If the component is not part of the model schema.
        """
        return self.model_schema.components.owner_of(component)

    def require(
        self,
        kind: str,
        component: str | type[GenericComponent],
        *,
        build_if_undeclared: bool = False,
    ) -> None:
        """Build a parameter, mask or expression now unless it is built already.

        Args:
            kind: ``"parameter"``, ``"mask"`` or ``"expression"``.
            component: The component class or its name.
            build_if_undeclared: Build a component class that no element type
                declares (a mask that only other masks read). Otherwise an
                undeclared component is left to the registry lookup, which
                reports it.
        """
        name = component if isinstance(component, str) else component.name
        build = None
        if build_if_undeclared and isinstance(component, type):
            build = functools.partial(component.build, self)
        self._lazy.require(kind, name, build)

    # Orchestration ---------------------------------------------------------------

    def build(self) -> None:
        """Build all components and the objective into the optimization model."""
        self._collect()
        self._build_sets()
        self._build_parameters()
        self._build_masks()
        self._build_variables()
        self._build_expressions()
        self._build_constraints()
        self._build_objective()

    def _is_active(self, component: type[GenericComponent]) -> bool:
        """Return whether a component is built in this model.

        The components of an optional element type (``always_construct`` is
        ``False``) are only built when at least one such element is configured.
        """
        owner = self.owner_of(component)
        if isinstance(owner, str) or owner.always_construct:
            return True
        return bool(self.input_data.elements_of(owner))

    def _collect(self) -> None:
        """Collect the active components of the model schema, in declared order."""
        components = self.model_schema.components
        for kind in COMPONENT_KINDS:
            self._components[kind] = [
                component
                for component in components.of_kind(kind)
                if self._is_active(component)
            ]
            for component in self._components[kind]:
                if issubclass(component, HasMasks):
                    self._masks.extend(
                        mask for mask in component.masks if mask not in self._masks
                    )

    @measure_run_time
    def _build_sets(self) -> None:
        sets = self._components["sets"]
        domains = [s for s in sets if issubclass(s, GenericDomainSet)]
        relations = [s for s in sets if issubclass(s, GenericRelationSet)]
        for domain in GenericDomainSet.construction_order(domains, ignore_missing=True):
            domain.build(self)
        self.optimization_model.sets.validate_subsets()
        for relation in GenericRelationSet.construction_order(
            relations, ignore_missing=True
        ):
            relation.build(self)

    @measure_run_time
    def _build_parameters(self) -> None:
        self._build_lazily("parameter", self._components["parameters"])

    @measure_run_time
    def _build_masks(self) -> None:
        self._build_lazily("mask", self._masks)

    @measure_run_time
    def _build_variables(self) -> None:
        for variable in self._components["variables"]:
            variable.build(self)

    @measure_run_time
    def _build_expressions(self) -> None:
        self._build_lazily("expression", self._components["expressions"])

    @measure_run_time
    def _build_constraints(self) -> None:
        for constraint in self._components["constraints"]:
            constraint.build(self)

    def _build_lazily(
        self, kind: str, components: Sequence[type[GenericComponent]]
    ) -> None:
        """Declare components to the lazy builder, then build them in order."""
        for component in components:
            self._lazy.declare(
                kind, component.name, functools.partial(component.build, self)
            )
        self._lazy.require_all(kind)

    def _build_objective(self) -> None:
        """Select the optimization objective from a registered expression.

        Objective candidates are built as energy-system expressions (see
        ``zen_garden.model.component.expression.energy_system``); ``config.analysis``
        picks which one to use and with which sense.
        """
        logger.info("Constructing objective")
        model = self.optimization_model

        objective_name = self.config.analysis.objective
        if objective_name not in model.expressions:
            available = sorted(model.expressions)
            raise KeyError(
                f"Objective expression {objective_name!r} is not registered. "
                f"Available expressions: {available}"
            )

        specification = model.expressions.specifications[objective_name]
        if specification.indices:
            raise ValueError(
                f"Objective expression {objective_name!r} declares dimensions "
                f"{specification.indices}. Define a scalar expression with an "
                "explicit sum or selection and use that expression as the objective."
            )
        objective = model.expressions[objective_name]
        public_dimensions = tuple(
            dimension for dimension in objective.dims if dimension != "_term"
        )
        if public_dimensions:
            raise ValueError(
                f"Objective expression {objective_name!r} has dimensions "
                f"{public_dimensions} despite declaring indices=(). Define a scalar "
                "expression with an explicit sum or selection."
            )

        sense = self.config.analysis.sense
        if sense not in ("min", "max"):
            raise ValueError(
                f"Objective sense {sense!r} is invalid; expected 'min' or 'max'."
            )

        if not isinstance(objective, LinearExpression):
            raise TypeError(
                f"Objective expression {objective_name!r} must be a linear "
                f"expression, got {type(objective).__name__}."
            )
        objective_constant = float(objective.const.item())
        model.objective_constant = objective_constant
        model.lp_model.add_objective(objective - objective_constant, sense=sense)
