from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.var(Capacity) - m.var(CapacityAddition)
