"""Metadata shared by declarative optimization-model components."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, ClassVar, Sequence, TypeVar

if TYPE_CHECKING:
    from zen_garden.model.builder import ModelBuilder
    from zen_garden.model.registries.set_registry import SetRegistry

ComponentType = TypeVar("ComponentType", bound="GenericComponent")


class GenericComponent(ABC):
    """Base metadata shared by model-component specifications.

    Every concrete component declares a unique ``name`` and a one-line ``doc``
    (the class docstring is used when ``doc`` is not set). Its ``build`` is
    provided by the ``Generic*`` base class and must not be overridden.
    Field-specific declarations (``indices``, ``masks`` ...) are validated by
    the mixins in :mod:`zen_garden.model.component.building_blocks`.
    """

    name: ClassVar[str]
    doc: ClassVar[str]
    # Components that must be built or loaded first. Only sets and input
    # parameters declare them (``_accepts_dependencies``): every other
    # component reads through the model view, which builds what it reads on
    # first use (zen_garden.model.lazy_build).
    dependencies: ClassVar[tuple[type["GenericComponent"], ...]] = ()
    _accepts_dependencies: ClassVar[bool] = False
    _abstract_component: ClassVar[bool] = True

    @classmethod
    def build(cls, builder: ModelBuilder) -> None:
        """Build the component into the model; each ``Generic*`` class implements it."""
        raise NotImplementedError(f"{cls.__name__} does not implement build()")

    @staticmethod
    def _empty_index_set(sets: "SetRegistry", indices: Sequence[str]) -> str | None:
        """Return the first index set without members, or ``None``.

        * A set registered in this model is empty when it has no members.
        * A set that is declared (a ``GenericDomainSet``) but not built in this
          model, e.g. because its element type has no elements, counts as empty.
        * Structural indices (``GenericIndex``) are derived dimensions without a
          registered member list; they are accepted.
        * Any other name is an error (usually a typo in ``indices``).
        """
        from zen_garden.model.component.index import STRUCTURAL_INDICES
        from zen_garden.model.component.set.set import declared_domain_set_names

        structural = {index.name for index in STRUCTURAL_INDICES}
        for index in indices:
            if index in sets:
                if not sets[index]:
                    return index
            elif index in structural:
                continue
            elif index in declared_domain_set_names():
                return index
            else:
                raise KeyError(
                    f"Unknown index {index!r}: it is neither a declared set nor a "
                    "structural index"
                )
        return None

    @classmethod
    def _index_sets_have_members(
        cls, sets: "SetRegistry", indices: Sequence[str]
    ) -> bool:
        """Return whether every index set of the component has members."""
        return cls._empty_index_set(sets, indices) is None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("_abstract_component", False):
            return
        name = cls.__dict__.get("name")
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"{cls.__name__}.name must be a non-empty string")
        doc = cls.__dict__.get("doc", cls.__doc__)
        if not isinstance(doc, str) or not doc.strip():
            raise TypeError(f"{cls.__name__}.doc must be a non-empty string")
        cls.doc = doc.strip()
        if "build" in cls.__dict__:
            raise TypeError(f"{cls.__name__} must not override build()")
        if "dependencies" in cls.__dict__ and not cls._accepts_dependencies:
            raise TypeError(
                f"{cls.__name__} must not declare 'dependencies': components "
                "read through m are built on first use"
            )
        if not isinstance(cls.dependencies, tuple):
            raise TypeError(f"{cls.__name__}.dependencies must be a tuple")
        if not all(
            isinstance(dependency, type) and issubclass(dependency, GenericComponent)
            for dependency in cls.dependencies
        ):
            raise TypeError(
                f"{cls.__name__}.dependencies must contain component classes"
            )

    @classmethod
    def construction_order(
        cls,
        components: list[type[ComponentType]],
        *,
        ignore_missing: bool = False,
    ) -> list[type[ComponentType]]:
        """Return component specifications in dependency order."""
        components_by_name: dict[str, type[ComponentType]] = {}
        for component in components:
            existing = components_by_name.get(component.name)
            if existing is not None and existing is not component:
                raise ValueError(
                    f"Multiple component specifications define {component.name!r}: "
                    f"{existing.__name__} and {component.__name__}"
                )
            components_by_name[component.name] = component

        available = set(components_by_name)
        if not ignore_missing:
            for component in components_by_name.values():
                missing = {
                    dependency.name for dependency in component.dependencies
                }.difference(available)
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(
                        f"Component {component.name!r} has unknown dependencies: "
                        f"{names}"
                    )

        remaining = list(components_by_name.values())
        completed: set[str] = set()
        ordered: list[type[ComponentType]] = []
        component_kind = cls.__name__.removeprefix("Generic").lower()
        while remaining:
            ready = [
                component
                for component in remaining
                if {
                    dependency.name
                    for dependency in component.dependencies
                    if dependency.name in available
                }.issubset(completed)
            ]
            if not ready:
                cycle = ", ".join(component.name for component in remaining)
                raise ValueError(f"Cyclic {component_kind} dependencies: {cycle}")
            for component in ready:
                remaining.remove(component)
                ordered.append(component)
                completed.add(component.name)
        return ordered
