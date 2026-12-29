"""Configuration-only blueprint for a ZEN-garden optimization model."""

from collections import defaultdict
from typing import Any, TypeVar, cast

import numpy as np

from zen_garden.config import Config
from zen_garden.model.component.component import GenericComponent
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.component_registry import (
    ELEMENT_SETS,
    ENERGY_SYSTEM,
    ComponentRegistry,
    Owner,
)
from zen_garden.model.element import ELEMENT_TYPE_CLASSES
from zen_garden.model.element.element import Element
from zen_garden.model.element.energy_system import EnergySystem
from zen_garden.utils.workflow_step import workflow_step

T = TypeVar("T", bound=Element)


class ModelSchema:
    """Describe the components, elements and index structure of a model.

    The schema holds the sets, parameters, variables, expressions and
    constraints the model is built from. Plugins extend it with
    :meth:`add_set`, :meth:`add_parameter`, :meth:`add_variable`,
    :meth:`add_expression` and :meth:`add_constraint`; this only affects this
    schema and the models built from it.

    Every component belongs to an element type, its ``owner``. By default this is
    the element type of the first index, e.g. ``SetTechnologies``, or the energy
    system if the first index is not a set of elements. A parameter of a type is
    also a parameter of its subtypes: one that belongs to ``SetTechnologies`` is
    read for every conversion, storage and transport technology.
    """

    @workflow_step(order=2, phase="Setup", label="Build model schema (blueprint only)")
    def __init__(self, config: Config):
        """Construct a model blueprint using configuration only."""
        self.config = config
        self.components = ComponentRegistry.built_in()
        self.element_type_classes: dict[str, type[Element]] = {
            "EnergySystem": EnergySystem,
            **ELEMENT_TYPE_CLASSES,
        }
        self.parameters_interpolation_off: dict[str, Any] | None = None
        self.dict_technology_of_carrier: dict[str, list[str]] = {}
        self.set_carriers: list[str] = []
        self._set_hours_all_years: list[int] | None = None
        self._set_years: list[int] | None = None
        self._elements: defaultdict[str, list[Element]] = defaultdict(list)

    @property
    def element_classes_ordered(self) -> tuple[type[Element], ...]:
        return tuple(self.element_type_classes.values())

    @property
    def configurable_element_type_classes(self) -> dict[str, type[Element]]:
        return {
            name: element_class
            for name, element_class in self.element_type_classes.items()
            if element_class is not EnergySystem
        }

    @property
    def sets(self) -> tuple[type[GenericDomainSet] | type[GenericRelationSet], ...]:
        """Return the declared domain and relation sets."""
        return self.components.of_kind("sets")

    @property
    def parameters(self) -> tuple[type[GenericParameter], ...]:
        """Return the declared parameters."""
        return self.components.of_kind("parameters")

    @property
    def variables(self) -> tuple[type[GenericVariable], ...]:
        """Return the declared variables."""
        return self.components.of_kind("variables")

    @property
    def expressions(self) -> tuple[type[GenericExpression], ...]:
        """Return the declared expressions."""
        return self.components.of_kind("expressions")

    @property
    def constraints(self) -> tuple[type[GenericConstraint], ...]:
        """Return the declared constraints."""
        return self.components.of_kind("constraints")

    def add_set(
        self,
        component: type[GenericDomainSet] | type[GenericRelationSet],
        owner: Owner | None = None,
    ) -> None:
        """Add a domain set or relation set to the model.

        Args:
            component: The set class.
            owner: The element type it belongs to, given by its set class or
                ``"energy_system"``. Default: the element type of the first
                dimension of a relation set, otherwise the energy system.
        """
        self.components.add("sets", component, owner)

    def add_parameter(
        self, component: type[GenericParameter], owner: Owner | None = None
    ) -> None:
        """Add a parameter to the model.

        An input parameter is read from the input folders of all elements of its
        owner, or from the ``energy_system`` folder.

        Args:
            component: The parameter class.
            owner: The element type it belongs to, given by its set class or
                ``"energy_system"``. Default: the element type of the first
                index, otherwise the energy system.

        Raises:
            ValueError: If a parameter of this name exists, or if an input
                parameter is indexed by an element set that is not its first
                index.
        """
        self.components.add("parameters", component, owner)

    def add_variable(
        self, component: type[GenericVariable], owner: Owner | None = None
    ) -> None:
        """Add a variable to the model.

        Args:
            component: The variable class.
            owner: See :meth:`add_parameter`.
        """
        self.components.add("variables", component, owner)

    def add_expression(
        self, component: type[GenericExpression], owner: Owner | None = None
    ) -> None:
        """Add an expression to the model.

        Args:
            component: The expression class.
            owner: See :meth:`add_parameter`.
        """
        self.components.add("expressions", component, owner)

    def add_constraint(
        self, component: type[GenericConstraint], owner: Owner | None = None
    ) -> None:
        """Add a constraint to the model.

        Args:
            component: The constraint class.
            owner: See :meth:`add_parameter`.
        """
        self.components.add("constraints", component, owner)

    def parameters_of(
        self, element_class: type[Element]
    ) -> tuple[type[GenericParameter], ...]:
        """Return the parameters of an element class, including inherited ones."""
        owner: Owner = next(
            (s for s in ELEMENT_SETS if s.name == element_class.label), ENERGY_SYSTEM
        )
        return self.components.parameters_of(owner)

    def element_class_of(self, component: type[GenericComponent]) -> type[Element]:
        """Return the element class a component belongs to."""
        owner = self.components.owner_of(component)
        label = owner if isinstance(owner, str) else owner.name
        return next(
            element_class
            for element_class in self.element_classes_ordered
            if element_class.label == label
        )

    def register_element(self, element: Element) -> None:
        """Register an element under every element type in its inheritance tree."""
        for element_class in type(element).__mro__:
            if issubclass(element_class, Element):
                self._elements[element_class.__name__].append(element)

    def all_elements(self) -> list[Element]:
        """Return all registered model elements."""
        return list(self._elements[Element.__name__])

    def all_elements_of_type(self, element_class: type[T]) -> list[T]:
        """Return registered elements of a particular type."""
        return cast(list[T], self._elements[element_class.__name__])

    def all_elements_by_type_name(self, type_name: str) -> list[Element]:
        """Return registered elements of a type, addressed by its class name.

        Lets callers that must not import an element class (to avoid an import
        cycle) still filter by type.
        """
        return list(self._elements[type_name])

    def get_element(self, element_class: type[T], name: str) -> T | None:
        """Return one named element of a particular type."""
        return next(
            (
                element
                for element in self.all_elements_of_type(element_class)
                if element.name == name
            ),
            None,
        )

    @property
    def energy_system(self) -> EnergySystem:
        """Return the singleton energy-system element."""
        energy_systems = self.all_elements_of_type(EnergySystem)
        if len(energy_systems) != 1:
            raise RuntimeError("ModelSchema requires exactly one EnergySystem")
        return energy_systems[0]

    @property
    def set_technologies(self) -> list[str]:
        return self.config.system.set_technologies

    @property
    def set_conversion_technologies(self) -> list[str]:
        return self.config.system.set_conversion_technologies

    @property
    def set_transport_technologies(self) -> list[str]:
        return self.config.system.set_transport_technologies

    @property
    def set_storage_technologies(self) -> list[str]:
        return self.config.system.set_storage_technologies

    @property
    def set_retrofitting_technologies(self) -> list[str]:
        return self.config.system.set_retrofitting_technologies

    @property
    def set_hours(self) -> list[int]:
        return list(range(self.config.system.unaggregated_time_steps_per_year))

    @property
    def set_hours_all_years(self) -> list[int]:
        if self._set_hours_all_years is not None:
            return self._set_hours_all_years
        return list(
            range(
                self.config.system.unaggregated_time_steps_per_year
                * self.config.system.optimized_years
            )
        )

    @set_hours_all_years.setter
    def set_hours_all_years(self, value: list[int]) -> None:
        self._set_hours_all_years = value

    @property
    def set_years(self) -> list[int]:
        if self._set_years is not None:
            return self._set_years
        return list(range(self.config.system.optimized_years))

    @set_years.setter
    def set_years(self, value: list[int]) -> None:
        self._set_years = value

    @property
    def set_years_entire_horizon(self) -> list[int]:
        return list(range(self.config.system.optimized_years))

    @property
    def set_time_steps_years(self) -> list[int]:
        system = self.config.system
        return list(
            range(
                system.reference_year,
                system.reference_year
                + system.optimized_years * system.interval_between_years,
                system.interval_between_years,
            )
        )

    @property
    def sequence_time_steps_yearly(self) -> np.ndarray:
        """Map every unaggregated time step to its modeled year."""
        duration = len(self.set_hours_all_years) / len(self.set_years_entire_horizon)
        durations = {year: int(duration) for year in self.set_years_entire_horizon}
        if not duration.is_integer():
            durations[self.set_years_entire_horizon[-1]] = len(
                self.set_hours_all_years
            ) - sum(list(durations.values())[:-1])
        return np.concatenate(
            [[year] * durations[year] for year in self.set_years_entire_horizon]
        )

    def set_technology_of_carrier(self, technology: str, carriers: list[str]) -> None:
        """Record carrier relationships declared by technology elements."""
        for carrier in carriers:
            if carrier not in self.dict_technology_of_carrier:
                self.dict_technology_of_carrier[carrier] = [technology]
                self.set_carriers.append(carrier)
            elif technology not in self.dict_technology_of_carrier[carrier]:
                self.dict_technology_of_carrier[carrier].append(technology)
