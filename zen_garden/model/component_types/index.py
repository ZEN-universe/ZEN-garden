"""Metadata for structural indices that are not registered model sets."""

from typing import ClassVar

from zen_garden.model.component_types.building_blocks import HasSetNotation


class GenericIndex(HasSetNotation):
    """Describe a structural model dimension used to construct custom sets.

    Its notation is declared with ``index_symbol`` and ``set_symbol`` (see
    ``HasSetNotation``).
    """

    name: ClassVar[str]
    doc: ClassVar[str]
    index_set: ClassVar[str | None] = None
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for attribute in ("name", "doc"):
            value = getattr(cls, attribute, None)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(
                    f"{cls.__name__}.{attribute} must be a non-empty string"
                )


class SetConstructionTimeSteps(GenericIndex):
    """Investment years used to represent construction time."""

    name = "set_time_steps_construction"
    index_symbol = r"v"
    set_symbol = r"\mathcal{Y}^{\mathrm{construction}}"
    doc = "Investment years used to account for technology construction time."
    index_set = "set_technologies"


class SetOperationTimeSteps(GenericIndex):
    """Operational time steps represented by modeled years and hours."""

    name = "set_time_steps_operation"
    index_symbol = r"t"
    set_symbol = r"\mathcal{T}_{y}"
    doc = "Operational time steps used in the optimization."


class SetStorageTimeSteps(GenericIndex):
    """Time steps used to track storage levels."""

    name = "set_time_steps_storage"
    index_symbol = r"\tilde{t}"
    set_symbol = r"\widetilde{\mathcal{T}}_{y}"
    doc = "Time steps used to track storage levels."


STRUCTURAL_INDICES: tuple[type[GenericIndex], ...] = (
    SetConstructionTimeSteps,
    SetOperationTimeSteps,
    SetStorageTimeSteps,
)
