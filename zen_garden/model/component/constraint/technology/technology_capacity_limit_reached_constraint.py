"""Capacity-addition restriction at reached capacity limits."""

import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.existing_capacity_is_below_limit import (  # noqa: E501
    ExistingCapacityIsBelowLimit,
)
from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyCapacityLimitReachedConstraint(GenericConstraint):
    """Prevent additions where existing capacity already reaches the limit."""

    name = "constraint_technology_capacity_limit_reached"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition} = 0 \quad \text{if } "
        r"\sym{capacity_limit} < \infty \text{ and not } "
        r"\sym{existing_capacity_is_below_limit}"
        r"\text{, or everywhere if investment is not allowed}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        additions = m.var(CapacityAddition)
        # Read the limit in both cases so that code and formulation agree.
        limit = m.param(CapacityLimit)
        below_limit = m.expr(ExistingCapacityIsBelowLimit)
        if not m.config.system.allow_investment:
            return additions == 0
        selected = (limit != np.inf) & ~below_limit
        return additions.where(selected) == 0
