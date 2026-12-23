"""Build the optimization model from the components of all element types.

One :class:`ModelBuilder` is created per construction run. It is both the
orchestrator and the build context:

* :meth:`ModelBuilder.build` collects the components declared on the element
  classes and builds them in phases: sets, parameters, masks, variables,
  expressions, constraints and finally the objective.
* Every component's ``build`` receives the builder. Set hooks (``get_data``,
  ``get_combinations``) read the model schema, the network topology and the
  element registry from it. Formulation hooks (``define``, ``compute``,
  ``get_mask``, ``get_bounds``, ``should_construct``) receive a
  :class:`~zen_garden.model.model_view.ModelView` on the builder, whose reads
  go through :meth:`ModelBuilder.require`.
* Parameters, masks and expressions are built on first read
  (:mod:`zen_garden.model.lazy_build`): a component that another one reads
  through ``m`` is built at that moment, so the order of the component lists
  does not matter.

The element class is the single source of truth for the components of its
type: they are read from its ``own_sets``, ``own_parameters``, ``variables``,
``expressions`` and ``constraints`` (declared at that class level, not
inherited).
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
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.lazy_build import LazyBuilder

if TYPE_CHECKING:
    from zen_garden.input.network_topology import NetworkTopology
    from zen_garden.model.component.mask.mask import GenericMask
    from zen_garden.model.element.element import Element
    from zen_garden.model.element_registry import ElementRegistry
    from zen_garden.model.optimization_model import OptimizationModel
    from zen_garden.model.schema import ModelSchema
    from zen_garden.model.time_steps import TimeStepsDicts

logger = logging.getLogger(__name__)

# Component kind -> (attribute on the element class, accepted base classes).
_COMPONENT_KINDS: dict[str, tuple[str, tuple[type[GenericComponent], ...]]] = {
    "sets": ("own_sets", (GenericDomainSet, GenericRelationSet)),
    "parameters": ("own_parameters", (GenericParameter,)),
    "variables": ("variables", (GenericVariable,)),
    "expressions": ("expressions", (GenericExpression,)),
    "constraints": ("constraints", (GenericConstraint,)),
}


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
        model_schema: The model schema (configuration and element classes).
        element_registry: The configured elements.
        network_topology: Nodes and edges.
        time_steps: The time-step mappings.
        optimization_model: The (empty) model the components are built into.
    """

    def __init__(
        self,
        model_schema: "ModelSchema",
        element_registry: "ElementRegistry",
        network_topology: "NetworkTopology",
        time_steps: "TimeStepsDicts",
        optimization_model: "OptimizationModel",
    ):
        self.model_schema = model_schema
        self.element_registry = element_registry
        self.network_topology = network_topology
        self.time_steps = time_steps
        self.optimization_model = optimization_model
        self._lazy = LazyBuilder()
        self._components: dict[str, list[type[GenericComponent]]] = {
            kind: [] for kind in _COMPONENT_KINDS
        }
        self._masks: list[type[GenericMask]] = []
        self._owners: dict[type[GenericComponent], type[Element]] = {}

    @property
    def config(self):
        """Return the canonical configuration from the model schema."""
        return self.model_schema.config

    # Build context -------------------------------------------------------------

    def element_class_of(self, component: type) -> "type[Element]":
        """Return the element class that declares ``component``.

        Raises:
            KeyError: If no active element class declares it.
        """
        try:
            return self._owners[component]
        except KeyError as error:
            raise KeyError(
                f"{component.__name__} is not declared by an element type of this model"
            ) from error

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

    def _is_active(self, element_class: "type[Element]") -> bool:
        """Return whether the components of an element type are built.

        Mandatory types (``always_construct``) are always built; optional types
        only when at least one element of them is configured.
        """
        if getattr(element_class, "always_construct", True):
            return True
        return bool(self.element_registry.all_names_of_elements(element_class))

    def _collect(self) -> None:
        """Collect the components of all active element types, in declared order.

        Raises:
            TypeError: If a component is not of the kind it is listed under.
            ValueError: If two components of one kind share a name.
        """
        names: dict[str, dict[str, type]] = {kind: {} for kind in _COMPONENT_KINDS}
        for element_class in self.model_schema.element_classes_ordered:
            if not self._is_active(element_class):
                continue
            for kind, (attribute, bases) in _COMPONENT_KINDS.items():
                for component in element_class.__dict__.get(attribute, ()):
                    if not (
                        isinstance(component, type) and issubclass(component, bases)
                    ):
                        raise TypeError(
                            f"{getattr(component, '__name__', component)} in "
                            f"{element_class.__name__}.{attribute} is not a "
                            f"{' or '.join(base.__name__ for base in bases)}"
                        )
                    if component.name in names[kind]:
                        raise ValueError(
                            f"Multiple {kind.removesuffix('s')} specifications "
                            f"define {component.name!r}"
                        )
                    names[kind][component.name] = component
                    self._components[kind].append(component)
                    self._owners[component] = element_class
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
