from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.parameter.technology.capacity_lower_limit import (
    CapacityLowerLimit,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        lower_limit = m.param(CapacityLowerLimit)
        # Build rows only where a positive lower limit is given.
        selected = lower_limit > 0.0
        return m.var(Capacity).where(selected) >= lower_limit.where(selected, 0.0)
