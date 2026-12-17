"""Capacity-limit headroom indicator."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.parameter.technology.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.param(ExistingCapacities) < m.param(CapacityLimit)
