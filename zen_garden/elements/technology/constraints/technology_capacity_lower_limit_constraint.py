from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import CapacityAvailableMask
from zen_garden.elements.technology.parameters.capacity_lower_limit import (
    CapacityLowerLimit,
)
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.model.component.constraint.constraint import GenericConstraint


class TechnologyCapacityLowerLimitConstraint(GenericConstraint):
    """Keep installed capacity at or above each positive lower limit."""

    name = "constraint_technology_capacity_lower_limit"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAvailableMask,)
    formulation = (
        r"\sym{capacity} \ge \sym{capacity_lower_limit} \quad \text{if } "
        r"\sym{capacity_lower_limit} > 0"
    )

    @staticmethod
    def define(m):
        lower_limit = m.param(CapacityLowerLimit)
        # Build rows only where a positive lower limit is given.
        selected = lower_limit > 0.0
        return m.var(Capacity).where(selected) >= lower_limit.where(selected, 0.0)
