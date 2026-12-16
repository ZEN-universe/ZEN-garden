"""Generic linear-expression class for OptimizationModel."""

from typing import TYPE_CHECKING, ClassVar, final

import xarray as xr
from linopy.expressions import LinearExpression

from zen_garden.model.algebra import normalize_constant
from zen_garden.model.component_types.building_blocks import (
    HasDefine,
    HasFormulation,
    HasIndexRelations,
    HasIndices,
    HasMaskDefault,
    HasSymbol,
    HasUnit,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.linear_expression import (
    transpose_linear_expression,
    validate_component_indices,
)
from zen_garden.model.model_view import call_hook

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


class GenericExpression(
    HasIndices,
    HasIndexRelations,
    HasMaskDefault,
    HasUnit,
    HasSymbol,
    HasDefine,
    HasFormulation,
    GenericComponent,
):
    """Base class for reusable linear expressions.

    An expression is a named piece of a constraint or objective -- a linopy
    ``LinearExpression`` (or ``xarray.DataArray``) built from variables and
    parameters during model construction, after the variables and before the
    constraints, by ``define(m)``, a ``@staticmethod`` that receives the model
    view (see :mod:`zen_garden.model.model_view`). :meth:`build` registers it
    on the optimization model via ``optimization_model.add_expression``; other
    components read it with ``m.expr(...)``. Concrete expressions declare their
    public indices (excluding Linopy's internal ``_term`` dimension), their
    ``symbol`` and named dependencies as immutable class metadata.
    """

    dependencies: ClassVar[tuple[type["GenericExpression"], ...]] = ()
    _abstract_component = True

    @classmethod
    @final
    def build(cls, model_constructor: "ModelConstructor") -> None:
        """Compute the expression and register it on the optimization model."""
        registry = model_constructor.optimization_model.expressions
        registry.declare(cls)
        empty_set = cls._empty_index_set(model_constructor, cls.indices)
        if empty_set is not None:
            registry.mark_skipped(cls, f"its index set {empty_set!r} has no members")
            return
        if not cls.should_construct(model_constructor):
            registry.mark_skipped(cls, "should_construct() returned False")
            return
        expression = normalize_constant(call_hook(cls, model_constructor))
        resolved = None
        performance_mask = None
        if cls.masks:
            resolved = (
                model_constructor.optimization_model.sets.resolve_component_indices(cls)
            )
            performance_mask = (
                model_constructor.optimization_model.masks.combine_for_indices(
                    cls.masks, resolved.structural_mask
                )
            )
        canonical_coordinates = {
            index: [
                member
                for member in model_constructor.optimization_model.sets[index]
                if member in expression.indexes[index]
            ]
            for index in cls.indices
            if index in expression.dims
            and index in model_constructor.optimization_model.sets
        }
        expression = expression.sel(canonical_coordinates)
        if isinstance(expression, LinearExpression):
            expression = transpose_linear_expression(expression, cls.indices)
        elif isinstance(expression, xr.DataArray):
            expression = expression.transpose(*cls.indices)
        validate_component_indices(cls.name, cls.indices, expression)
        model_constructor.optimization_model.add_expression(
            cls,
            expression,
            structural_mask=(
                resolved.structural_mask if resolved is not None else None
            ),
            performance_mask=performance_mask,
            mask_default_value=cls.mask_default_value,
        )

    @classmethod
    def should_construct(cls, model_constructor: "ModelConstructor") -> bool:
        """Return whether this expression is needed by the current configuration."""
        return True
