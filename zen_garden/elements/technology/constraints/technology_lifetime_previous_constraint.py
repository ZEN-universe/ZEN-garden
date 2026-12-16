"""Beginning-of-year available-capacity constraint."""

from zen_garden.elements.technology.expressions.capacity_previous import (
    CapacityPrevious,
)
from zen_garden.elements.technology.masks import CapacityAvailableMask
from zen_garden.model.component_types.constraint import GenericConstraint


class TechnologyLifetimePreviousConstraint(GenericConstraint):
    """Keep the capacity before current-year additions non-negative."""

    name = "constraint_technology_lifetime_previous"
    indices = ("set_technologies", "set_location", "set_years")
    masks = (CapacityAvailableMask,)
    formulation = r"\sym{capacity_previous} \ge 0"

    @staticmethod
    def define(m):
        return m.expr(CapacityPrevious) >= 0
