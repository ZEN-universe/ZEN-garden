"""Registry of the components of a model and the element type each belongs to.

:class:`ComponentRegistry` holds the declared sets, parameters, variables,
expressions and constraints of one
:class:`~zen_garden.model.schema.ModelSchema`. It starts from the built-in lists
in ``zen_garden/model/component/<kind>/<element>/__init__.py``, which it copies,
so that adding a component never changes another model.

Every component has an *owner*: the element type it belongs to, given by the set
of its elements (e.g. ``SetCarriers``) or ``ENERGY_SYSTEM``. The owner decides
from which input folders a parameter is read, and whether the component is built
if no element of this type is configured. The owner of a built-in component
follows from the list it is in, the owner of any other component from its first
index (:func:`default_owner`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Final, Literal, TypeAlias

from zen_garden.model.component.component import GenericComponent
from zen_garden.model.component.constraint.carrier import CARRIER_CONSTRAINTS
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.constraint.conversion_technology import (
    CONVERSION_TECHNOLOGY_CONSTRAINTS,
)
from zen_garden.model.component.constraint.energy_system import (
    ENERGY_SYSTEM_CONSTRAINTS,
)
from zen_garden.model.component.constraint.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_CONSTRAINTS,
)
from zen_garden.model.component.constraint.storage_technology import (
    STORAGE_TECHNOLOGY_CONSTRAINTS,
)
from zen_garden.model.component.constraint.technology import TECHNOLOGY_CONSTRAINTS
from zen_garden.model.component.constraint.transport_technology import (
    TRANSPORT_TECHNOLOGY_CONSTRAINTS,
)
from zen_garden.model.component.expression.carrier import CARRIER_EXPRESSIONS
from zen_garden.model.component.expression.conversion_technology import (
    CONVERSION_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.expression.energy_system import (
    ENERGY_SYSTEM_EXPRESSIONS,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.expression.storage_technology import (
    STORAGE_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.expression.technology import TECHNOLOGY_EXPRESSIONS
from zen_garden.model.component.expression.transport_technology import (
    TRANSPORT_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.parameter.carrier import CARRIER_PARAMETERS
from zen_garden.model.component.parameter.conversion_technology import (
    CONVERSION_TECHNOLOGY_PARAMETERS,
)
from zen_garden.model.component.parameter.energy_system import ENERGY_SYSTEM_PARAMETERS
from zen_garden.model.component.parameter.parameter import (
    GenericParameter,
    InputParameter,
)
from zen_garden.model.component.parameter.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_PARAMETERS,
)
from zen_garden.model.component.parameter.storage_technology import (
    STORAGE_TECHNOLOGY_PARAMETERS,
)
from zen_garden.model.component.parameter.technology import TECHNOLOGY_PARAMETERS
from zen_garden.model.component.parameter.transport_technology import (
    TRANSPORT_TECHNOLOGY_PARAMETERS,
)
from zen_garden.model.component.set.conversion_technology import (
    CONVERSION_TECHNOLOGY_SETS,
)
from zen_garden.model.component.set.energy_system import ENERGY_SYSTEM_SETS
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_SETS,
)
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component.set.technology import TECHNOLOGY_SETS
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.model.component.variable.carrier import CARRIER_VARIABLES
from zen_garden.model.component.variable.conversion_technology import (
    CONVERSION_TECHNOLOGY_VARIABLES,
)
from zen_garden.model.component.variable.energy_system import ENERGY_SYSTEM_VARIABLES
from zen_garden.model.component.variable.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_VARIABLES,
)
from zen_garden.model.component.variable.storage_technology import (
    STORAGE_TECHNOLOGY_VARIABLES,
)
from zen_garden.model.component.variable.technology import TECHNOLOGY_VARIABLES
from zen_garden.model.component.variable.transport_technology import (
    TRANSPORT_TECHNOLOGY_VARIABLES,
)
from zen_garden.model.component.variable.variable import GenericVariable

ENERGY_SYSTEM: Final = "energy_system"
"""Owner of the components that belong to no carrier or technology."""

Owner: TypeAlias = type[GenericDomainSet] | Literal["energy_system"]
ComponentKind: TypeAlias = Literal[
    "sets", "parameters", "variables", "expressions", "constraints"
]

ELEMENT_SETS: tuple[type[GenericDomainSet], ...] = (
    SetTechnologies,
    SetConversionTechnologies,
    SetRetrofittingTechnologies,
    SetStorageTechnologies,
    SetTransportTechnologies,
    SetCarriers,
)
"""The sets whose members are elements, i.e. have their own input folder."""

_BASE_CLASSES: dict[ComponentKind, tuple[type[GenericComponent], ...]] = {
    "sets": (GenericDomainSet, GenericRelationSet),
    "parameters": (GenericParameter,),
    "variables": (GenericVariable,),
    "expressions": (GenericExpression,),
    "constraints": (GenericConstraint,),
}

COMPONENT_KINDS: tuple[ComponentKind, ...] = tuple(_BASE_CLASSES)

_BUILT_IN_COMPONENTS: tuple[
    tuple[Owner, dict[ComponentKind, Sequence[type[GenericComponent]]]], ...
] = (
    (
        ENERGY_SYSTEM,
        {
            "sets": ENERGY_SYSTEM_SETS,
            "parameters": ENERGY_SYSTEM_PARAMETERS,
            "variables": ENERGY_SYSTEM_VARIABLES,
            "expressions": ENERGY_SYSTEM_EXPRESSIONS,
            "constraints": ENERGY_SYSTEM_CONSTRAINTS,
        },
    ),
    (
        SetTechnologies,
        {
            "sets": TECHNOLOGY_SETS,
            "parameters": TECHNOLOGY_PARAMETERS,
            "variables": TECHNOLOGY_VARIABLES,
            "expressions": TECHNOLOGY_EXPRESSIONS,
            "constraints": TECHNOLOGY_CONSTRAINTS,
        },
    ),
    (
        SetConversionTechnologies,
        {
            "sets": CONVERSION_TECHNOLOGY_SETS,
            "parameters": CONVERSION_TECHNOLOGY_PARAMETERS,
            "variables": CONVERSION_TECHNOLOGY_VARIABLES,
            "expressions": CONVERSION_TECHNOLOGY_EXPRESSIONS,
            "constraints": CONVERSION_TECHNOLOGY_CONSTRAINTS,
        },
    ),
    (
        SetRetrofittingTechnologies,
        {
            "sets": RETROFITTING_TECHNOLOGY_SETS,
            "parameters": RETROFITTING_TECHNOLOGY_PARAMETERS,
            "variables": RETROFITTING_TECHNOLOGY_VARIABLES,
            "expressions": RETROFITTING_TECHNOLOGY_EXPRESSIONS,
            "constraints": RETROFITTING_TECHNOLOGY_CONSTRAINTS,
        },
    ),
    (
        SetStorageTechnologies,
        {
            "parameters": STORAGE_TECHNOLOGY_PARAMETERS,
            "variables": STORAGE_TECHNOLOGY_VARIABLES,
            "expressions": STORAGE_TECHNOLOGY_EXPRESSIONS,
            "constraints": STORAGE_TECHNOLOGY_CONSTRAINTS,
        },
    ),
    (
        SetTransportTechnologies,
        {
            "parameters": TRANSPORT_TECHNOLOGY_PARAMETERS,
            "variables": TRANSPORT_TECHNOLOGY_VARIABLES,
            "expressions": TRANSPORT_TECHNOLOGY_EXPRESSIONS,
            "constraints": TRANSPORT_TECHNOLOGY_CONSTRAINTS,
        },
    ),
    (
        SetCarriers,
        {
            "parameters": CARRIER_PARAMETERS,
            "variables": CARRIER_VARIABLES,
            "expressions": CARRIER_EXPRESSIONS,
            "constraints": CARRIER_CONSTRAINTS,
        },
    ),
)
"""The built-in component lists by owner.

The order matters: parameters are loaded in this order, and the order of the
time series influences the time series aggregation.
"""


class ComponentRegistry:
    """The components of one model by kind, in declared order, with their owner."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._components: dict[ComponentKind, dict[str, type[GenericComponent]]] = {
            kind: {} for kind in _BASE_CLASSES
        }
        self._owners: dict[type[GenericComponent], Owner] = {}

    @classmethod
    def built_in(cls) -> ComponentRegistry:
        """Return a new registry with all components of ZEN-garden."""
        registry = cls()
        for owner, components in _BUILT_IN_COMPONENTS:
            for kind, declared in components.items():
                for component in declared:
                    registry.add(kind, component, owner)
        return registry

    def add(
        self,
        kind: ComponentKind,
        component: type[GenericComponent],
        owner: Owner | None = None,
    ) -> None:
        """Add a component after the existing components of its kind.

        Args:
            kind: The kind of the component, e.g. ``"parameters"``.
            component: The component class.
            owner: The element type it belongs to. Default: see
                :func:`default_owner`.

        Raises:
            TypeError: If the component is not of this kind or the owner is not
                an element type.
            ValueError: If the name is taken, or if an input parameter of an
                element type is not indexed by this type first.
        """
        bases = _BASE_CLASSES[kind]
        if not (isinstance(component, type) and issubclass(component, bases)):
            raise TypeError(
                f"{getattr(component, '__name__', component)} cannot be added to "
                f"the {kind}: it is not a "
                f"{' or '.join(base.__name__ for base in bases)}"
            )
        existing = self._components[kind].get(component.name)
        if existing is not None:
            raise ValueError(
                f"Multiple {kind.removesuffix('s')} specifications define "
                f"{component.name!r}: {existing.__name__} and {component.__name__}"
            )
        if owner is None:
            owner = default_owner(component)
            if owner == ENERGY_SYSTEM and issubclass(component, InputParameter):
                _check_no_later_element_index(component)
        elif owner != ENERGY_SYSTEM and owner not in ELEMENT_SETS:
            valid = ", ".join(element_set.__name__ for element_set in ELEMENT_SETS)
            raise TypeError(
                f"The owner of {component.__name__} must be {ENERGY_SYSTEM!r} or "
                f"one of {valid}, got {getattr(owner, '__name__', owner)!r}"
            )
        if owner != ENERGY_SYSTEM and issubclass(component, InputParameter):
            _check_owner_is_first_index(component, owner)
        self._components[kind][component.name] = component
        self._owners[component] = owner

    def of_kind(self, kind: ComponentKind) -> tuple[Any, ...]:
        """Return the components of one kind in declared order."""
        return tuple(self._components[kind].values())

    def owner_of(self, component: type[GenericComponent]) -> Owner:
        """Return the element type a component belongs to.

        Raises:
            KeyError: If the component is not in this registry.
        """
        try:
            return self._owners[component]
        except KeyError as error:
            raise KeyError(
                f"{component.__name__} is not a component of this model"
            ) from error

    def parameters_of(self, owner: Owner) -> tuple[type[GenericParameter], ...]:
        """Return the parameters that elements of a type have.

        These are the parameters of the type itself and of all types it is a
        subset of, e.g. also those of ``SetTechnologies`` for
        ``SetStorageTechnologies``.
        """
        owners = {ENERGY_SYSTEM} if owner == ENERGY_SYSTEM else set(_lineage(owner))
        return tuple(
            parameter
            for parameter in self.of_kind("parameters")
            if self._owners[parameter] in owners
        )


def default_owner(component: type[GenericComponent]) -> Owner:
    """Return the owner of a component that is added without one.

    This is the element type of the first index (for a relation set, of the
    first dimension), where a set such as ``SetOnOffTechnologies`` counts as the
    element set it is a subset of. All other components belong to the energy
    system.
    """
    if issubclass(component, GenericRelationSet):
        first_index: Any = component.dimensions[0]
    else:
        first_index = next(iter(getattr(component, "indices", ())), None)
        declared = getattr(component, "_index_classes", ())
        # ``indices`` has the set names; look up the class behind the first one.
        first_index = next(
            (
                index_set
                for index_set in (*ELEMENT_SETS, *declared)
                if index_set.name == first_index
            ),
            None,
        )
    return next(
        (index_set for index_set in _lineage(first_index) if index_set in ELEMENT_SETS),
        ENERGY_SYSTEM,
    )


def _lineage(index_set: Any) -> Iterable[type[GenericDomainSet]]:
    """Yield a set and all sets it is a subset of."""
    while index_set is not None:
        yield index_set
        index_set = getattr(index_set, "subset_of", None)


def _check_no_later_element_index(parameter: type[InputParameter]) -> None:
    """Raise if the owner of an input parameter is ambiguous."""
    later = [s for s in ELEMENT_SETS if s.name in parameter.indices[1:]]
    if later:
        raise ValueError(
            f"The owner of {parameter.__name__} is ambiguous: it is indexed by "
            f"{later[0].name!r}, but not first. If its values are in the input "
            f"folders of these elements, declare {later[0].__name__} as the first "
            f"index. If they are in the energy_system folder, add the parameter "
            f"with owner={ENERGY_SYSTEM!r}."
        )


def _check_owner_is_first_index(
    parameter: type[InputParameter], owner: type[GenericDomainSet]
) -> None:
    """Raise if an input parameter is not indexed by its elements first."""
    if parameter.indices[:1] != (owner.name,):
        raise ValueError(
            f"{parameter.__name__} belongs to {owner.__name__}, so {owner.name!r} "
            f"must be its first index, got {parameter.indices}"
        )
