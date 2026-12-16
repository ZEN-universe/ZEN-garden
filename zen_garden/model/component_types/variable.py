from numbers import Real
from typing import TYPE_CHECKING, ClassVar, Literal, TypeAlias, final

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
from zen_garden.model.model_view import ModelView

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


VariableType = Literal["continuous", "binary", "integer"]
# A bound is None (unbounded), a number, or a DataArray over some or all of
# the variable's indices.
Bound: TypeAlias = float | xr.DataArray | None
VariableBounds: TypeAlias = tuple[Bound, Bound]


class GenericVariable(
    HasIndices,
    HasIndexRelations,
    HasMaskDefault,
    HasUnit,
    HasSymbol,
    GenericComponent,
):
    """Abstract base class for variables in ZEN-garden.

    Constant bounds are declared with ``lower`` and ``upper`` (``None`` means
    unbounded). Bounds that depend on model data come from ``get_bounds(m)``.
    """

    variable_type: ClassVar[VariableType] = "continuous"
    lower: ClassVar[float | None] = None
    upper: ClassVar[float | None] = None
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if cls.variable_type not in ("continuous", "binary", "integer"):
            raise TypeError(f"{cls.__name__}.variable_type is invalid")
        if "bounds" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__}.bounds is not supported; declare lower and upper"
            )
        for attribute in ("lower", "upper"):
            value = getattr(cls, attribute)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real)
            ):
                raise TypeError(
                    f"{cls.__name__}.{attribute} must be a number or None; use "
                    "get_bounds(m) for bounds that depend on model data"
                )
        if cls.lower is not None and cls.upper is not None and cls.lower > cls.upper:
            raise TypeError(f"{cls.__name__}.lower is greater than upper")
        if cls.variable_type == "binary" and (
            cls.lower is not None or cls.upper is not None
        ):
            raise TypeError(f"{cls.__name__} is binary and cannot declare bounds")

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
        resolved = model_constructor.optimization_model.sets.resolve_component_indices(
            cls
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
            bounds=cls._checked_bounds(ModelView(model_constructor, cls)),
            mask=mask,
            structural_mask=resolved.structural_mask,
            mask_default_value=(cls.mask_default_value if mask is not None else None),
            applied_relations=resolved.applied_relations,
            doc=cls.doc,
            unit_category=cls.unit_category,
        )

    @classmethod
    def get_bounds(cls, m: ModelView) -> VariableBounds:
        """Return ``(lower, upper)``; override for data-dependent bounds.

        Each bound is ``None`` (unbounded), a number, or a DataArray over some
        or all of the variable's indices (broadcast over the others). A
        DataArray must have a value at every index of the variable.
        """
        return cls.lower, cls.upper

    @classmethod
    def _checked_bounds(cls, m: ModelView) -> VariableBounds:
        bounds = cls.get_bounds(m)
        if not (isinstance(bounds, tuple) and len(bounds) == 2):
            raise TypeError(
                f"{cls.__name__}.get_bounds must return a (lower, upper) tuple"
            )
        for bound in bounds:
            if isinstance(bound, xr.DataArray):
                unknown = set(bound.dims) - set(cls.indices)
                if unknown:
                    raise ValueError(
                        f"{cls.__name__}.get_bounds returned dimensions "
                        f"{sorted(unknown)} that are not indices of the variable"
                    )
            elif bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, Real)
            ):
                raise TypeError(
                    f"{cls.__name__}.get_bounds returned a {type(bound).__name__}; "
                    "a bound is None, a number or a DataArray"
                )
        return bounds

    @classmethod
    def should_construct(cls, model_constructor: "ModelConstructor") -> bool:
        """Return whether this variable is required by the current configuration."""
        return True
