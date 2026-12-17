"""Beginning-of-year available-capacity constraint."""

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.capacity_previous import (
    CapacityPrevious,
)
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyLifetimePreviousConstraint(GenericConstraint):
    """Keep the capacity before current-year additions non-negative."""

    name = "constraint_technology_lifetime_previous"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAvailableMask,)
    formulation = r"\sym{capacity_previous} \ge 0"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(CapacityPrevious) >= 0
