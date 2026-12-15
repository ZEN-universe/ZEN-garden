"""Generic constraint class for OptimizationModel."""

from abc import abstractmethod
from typing import TYPE_CHECKING, final

from linopy.constraints import Constraint

from zen_garden.model.component_types.building_blocks import (
    HasDefine,
    HasFormulation,
    HasIndexRelations,
    HasIndices,
    HasMasks,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.linear_expression import (
    transpose_constraint,
    validate_component_indices,
)
from zen_garden.model.model_view import call_hook

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


class GenericConstraint(
    HasIndices,
    HasIndexRelations,
    HasMasks,
    HasDefine,
    HasFormulation,
    GenericComponent,
):
    """Base class for constraints.

    Constraints are stateless: :meth:`build` is a final template method that
    conditionally constructs, masks, and registers exactly one relation. The
    relation comes from ``define(m)`` (a ``@staticmethod`` that receives the
    model view, see :mod:`zen_garden.model.model_view`) or, until all
    constraints are migrated, from ``get_constraint(model_constructor)``.

    A constraint has rows only where its operands exist, so the default
    relations are not applied. ``index_relations`` is optional; relations listed
    there restrict the rows explicitly.
    """

    apply_default_relations = False
    _legacy_hook = "get_constraint"
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if cls.exclude_relations:
            raise TypeError(
                f"{cls.__name__}.exclude_relations has no effect: constraints do "
                "not apply default relations"
            )

    @classmethod
    @final
    def build(cls, model_constructor: "ModelConstructor") -> None:
        """Construct and register this class's single constraint."""
        optimization_model = model_constructor.optimization_model
        empty_set = cls._empty_index_set(model_constructor, cls.indices)
        if empty_set is not None:
            optimization_model.constraints.skipped[cls.name] = (
                f"its index set {empty_set!r} has no members"
            )
            return
        if not cls.should_construct(model_constructor):
            optimization_model.constraints.skipped[cls.name] = (
                "should_construct() returned False"
            )
            return

        constraint = call_hook(cls, model_constructor, "get_constraint")
        constraint = transpose_constraint(constraint, cls.indices)
        validate_component_indices(cls.name, cls.indices, constraint)
        mask = optimization_model.masks.combine_for_constraint(
            list(cls.masks), constraint
        )
        if cls.index_relations:
            structural_mask = optimization_model.sets.resolve_component_indices(
                cls
            ).structural_mask
            relation_mask = optimization_model.masks.project_onto(
                structural_mask, constraint.rhs
            )
            mask = relation_mask if mask is None else mask & relation_mask
        if mask is not None:
            optimization_model.masks.log_reduction(cls.name, mask)
        optimization_model.add_constraint(cls.name, constraint, doc=cls.doc, mask=mask)

    @classmethod
    def should_construct(cls, model_constructor: "ModelConstructor") -> bool:
        """Return whether the constraint applies to the current model."""
        return True

    @classmethod
    @abstractmethod
    def get_constraint(cls, model_constructor: "ModelConstructor") -> Constraint:
        """Return this class's mathematical constraint relation."""
