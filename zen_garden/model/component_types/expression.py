"""Generic linear-expression class for OptimizationModel."""

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, final

import xarray as xr
from linopy.expressions import LinearExpression
from linopy.variables import Variable

from zen_garden.model.component_types.building_blocks import (
    HasIndexRelations,
    HasIndices,
    HasMaskDefault,
    HasSymbol,
    HasUnit,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.component_types.set import GenericRelationSet
from zen_garden.model.linear_expression import (
    transpose_linear_expression,
    validate_component_indices,
)

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


class GenericExpression(
    HasIndices,
    HasIndexRelations,
    HasMaskDefault,
    HasUnit,
    HasSymbol,
    GenericComponent,
):
    """Base class for reusable linear expressions.

    An expression is a named piece of a constraint or objective -- a linopy
    ``LinearExpression`` (or ``xarray.DataArray``) built from variables and
    parameters during model construction, after the variables and before the
    constraints. :meth:`build` registers it on the optimization model via
    ``optimization_model.add_expression``; it is then reused elsewhere through
    ``optimization_model.expressions[<name>]``. Concrete expressions document
    their public indices (excluding Linopy's internal ``_term`` dimension) and
    named dependencies as immutable class metadata.

    A ``symbol`` is optional for now; it becomes required once every expression
    has one (see the notation conventions in the developer guide).
    """

    dependencies: ClassVar[tuple[type["GenericExpression"], ...]] = ()
    index_relations: ClassVar[str | tuple[type[GenericRelationSet], ...]] = "auto"
    _symbol_required = False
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
        expression = cls.get_expression(model_constructor)
        if (
            isinstance(expression, LinearExpression)
            and "_term" in expression.const.dims
        ):
            expression = LinearExpression(
                xr.Dataset(
                    {
                        "coeffs": expression.coeffs,
                        "vars": expression.vars,
                        "const": expression.const.sum("_term"),
                    }
                ),
                expression.model,
            )
        resolved = None
        performance_mask = None
        if cls.masks:
            resolved = model_constructor.optimization_model.sets.resolve_indices(
                cls.indices, index_relations=cls.index_relations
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
    @abstractmethod
    def get_expression(
        cls, model_constructor: "ModelConstructor"
    ) -> LinearExpression | Variable | xr.DataArray:
        """Return the linear expression built from variables and parameters."""

    @classmethod
    def should_construct(cls, model_constructor: "ModelConstructor") -> bool:
        """Return whether this expression is needed by the current configuration."""
        return True
