from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import CapacityAvailableMask
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.component.expression.expression import GenericExpression


class CapacityPrevious(GenericExpression):
    """Installed capacity before the additions made in the current year."""

    name = "capacity_previous"
    symbol = r"K^{\mathrm{prev}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAvailableMask,)
    mask_default_value = 0.0
    formulation = r"\sym{capacity} - \sym{capacity_addition}"

    @staticmethod
    def define(m):
        return m.var(Capacity) - m.var(CapacityAddition)
