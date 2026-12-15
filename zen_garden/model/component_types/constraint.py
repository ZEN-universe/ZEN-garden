"""Generic constraint class for OptimizationModel."""

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, final

from linopy.constraints import Constraint

from zen_garden.model.component_types.building_blocks import (
    HasIndexRelations,
    HasIndices,
    HasMasks,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.component_types.set import GenericRelationSet
from zen_garden.model.linear_expression import (
    transpose_constraint,
    validate_component_indices,
)

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor


class GenericConstraint(HasIndices, HasIndexRelations, HasMasks, GenericComponent):
    """Base class for constraints.

    Constraints are stateless: :meth:`build` is a final template method that
    conditionally constructs, masks, and registers exactly one relation.

    A constraint has rows only where its operands exist. ``index_relations`` is
    optional and empty by default; relations listed there restrict the rows
    explicitly.
    """

    index_relations: ClassVar[tuple[type[GenericRelationSet], ...]] = ()
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if not isinstance(cls.index_relations, tuple):
            raise TypeError(
                f"{cls.__name__}.index_relations must be a tuple of "
                "GenericRelationSet classes"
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

        constraint = cls.get_constraint(model_constructor)
        constraint = transpose_constraint(constraint, cls.indices)
        validate_component_indices(cls.name, cls.indices, constraint)
        mask = optimization_model.masks.combine_for_constraint(
            list(cls.masks), constraint
        )
        if cls.index_relations:
            structural_mask = optimization_model.sets.resolve_indices(
                cls.indices, index_relations=cls.index_relations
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
