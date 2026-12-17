"""Capacity-limit headroom indicator."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.parameters.capacity_limit import CapacityLimit
from zen_garden.elements.technology.parameters.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.model.component.expression.expression import GenericExpression


class ExistingCapacityIsBelowLimit(GenericExpression):
    """Indicator that existing capacity is below the capacity limit."""

    name = "existing_capacity_is_below_limit"
    symbol = r"K^{\mathrm{ex,below}}"
    unit_category = {}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\mathbb{1}\left[\sym{existing_capacities} < \sym{capacity_limit}\right]"
    )

    @staticmethod
    def define(m):
        return m.param(ExistingCapacities) < m.param(CapacityLimit)
