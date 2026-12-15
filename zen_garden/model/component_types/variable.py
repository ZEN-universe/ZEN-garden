from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, TypeAlias, final

import numpy as np
import xarray as xr

from zen_garden.model.component_types.building_blocks import (
    HasIndexRelations,
    HasIndices,
    HasMaskDefault,
    HasSymbol,
    HasUnit,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.component_types.set import GenericRelationSet

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


VariableType = Literal["continuous", "binary", "integer"]
VariableIndexSet: TypeAlias = tuple[list[Any], list[str]]
BoundValue: TypeAlias = int | float | np.ndarray | xr.DataArray
BoundFunction: TypeAlias = Callable[..., tuple[int | float, int | float]]
VariableBounds: TypeAlias = (
    tuple[BoundValue, BoundValue] | np.ndarray | BoundFunction | None
)


class GenericVariable(
    HasIndices,
    HasIndexRelations,
    HasMaskDefault,
    HasUnit,
    HasSymbol,
    GenericComponent,
):
    """Abstract base class for variables in ZEN-garden."""

    variable_type: ClassVar[VariableType] = "continuous"
    bounds: ClassVar[VariableBounds] = None
    index_relations: ClassVar[str | tuple[type[GenericRelationSet], ...]] = "auto"
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if cls.variable_type not in ("continuous", "binary", "integer"):
            raise TypeError(f"{cls.__name__}.variable_type is invalid")

    @classmethod
    @final
    def build(cls, model_constructor: "ModelConstructor") -> None:
        """Construct and register this variable on the optimization model.

        Unlike expressions and constraints, a variable is registered even when
        one of its index sets is empty (it then has no entries), because
        expressions over non-empty sets sum over it.
        """
        if not cls.should_construct(model_constructor):
            return
        resolved = model_constructor.optimization_model.sets.resolve_indices(
            cls.indices,
            index_relations=cls.index_relations,
        )
        index_sets = (resolved.values, list(resolved.dimensions))
        declared_mask = model_constructor.optimization_model.masks.combine_for_indices(
            cls.masks,
            resolved.structural_mask,
        )
        mask = declared_mask
        if mask is not None:
            model_constructor.optimization_model.masks.log_reduction(cls.name, mask)
        model_constructor.optimization_model.add_variable(
            name=cls.name,
            index_sets=index_sets,
            variable_type=cls.variable_type,
            bounds=cls.get_bounds(model_constructor, index_sets),
            mask=mask,
            structural_mask=resolved.structural_mask,
            mask_default_value=(cls.mask_default_value if mask is not None else None),
            applied_relations=resolved.applied_relations,
            doc=cls.doc,
            unit_category=cls.unit_category,
        )

    @classmethod
    def get_bounds(
        cls,
        model_constructor: "ModelConstructor",
        index_sets: VariableIndexSet,
    ) -> VariableBounds:
        """Return the variable bounds, if any."""
        return cls.bounds

    @classmethod
    def should_construct(cls, model_constructor: "ModelConstructor") -> bool:
        """Return whether this variable is required by the current configuration."""
        return True
