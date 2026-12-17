"""Generic linear-expression class for OptimizationModel."""

from typing import TYPE_CHECKING, final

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
from zen_garden.model.model_view import ModelView, call_hook

if TYPE_CHECKING:
    from zen_garden.model.builder import ModelBuilder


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
    in the expression registry of the optimization model; other
    components read it with ``m.expr(...)``, which builds it on first use, so
    expressions may be declared in any order. Concrete expressions declare
    their public indices (excluding Linopy's internal ``_term`` dimension) and
    their ``symbol`` as immutable class metadata.
    """

    _abstract_component = True

    @classmethod
    @final
    def build(cls, builder: "ModelBuilder") -> None:
        """Compute the expression and register it on the optimization model."""
        model = builder.optimization_model
        registry = model.expressions
        registry.declare(cls)
        empty_set = cls._empty_index_set(model.sets, cls.indices)
        if empty_set is not None:
            registry.mark_skipped(cls, f"its index set {empty_set!r} has no members")
            return
        if not cls.should_construct(ModelView(builder, cls)):
            registry.mark_skipped(cls, "should_construct() returned False")
            return
        expression = normalize_constant(call_hook(cls, builder))
        resolved = None
        performance_mask = None
        if cls.masks:
            resolved = model.sets.resolve_component_indices(cls)
            performance_mask = model.masks.combine_for_indices(
                cls.masks, resolved.structural_mask
            )
        canonical_coordinates = {
            index: [
                member
                for member in model.sets[index]
                if member in expression.indexes[index]
            ]
            for index in cls.indices
            if index in expression.dims and index in model.sets
        }
        expression = expression.sel(canonical_coordinates)
        if isinstance(expression, LinearExpression):
            expression = transpose_linear_expression(expression, cls.indices)
        elif isinstance(expression, xr.DataArray):
            expression = expression.transpose(*cls.indices)
        validate_component_indices(cls.name, cls.indices, expression)
        registry.add(
            cls,
            expression,
            structural_mask=(
                resolved.structural_mask if resolved is not None else None
            ),
            performance_mask=performance_mask,
            mask_default_value=cls.mask_default_value,
        )

    @classmethod
    def should_construct(cls, m: ModelView) -> bool:
        """Return whether this expression is needed by the current configuration.

        ``m`` is a model view; reads through it are not checked against the
        formulation.
        """
        return True
