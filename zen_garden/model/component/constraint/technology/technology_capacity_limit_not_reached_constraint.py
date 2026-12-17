"""Installed-capacity upper-limit constraint."""

import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.existing_capacity_is_below_limit import (  # noqa: E501
    ExistingCapacityIsBelowLimit,
)
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyCapacityLimitNotReachedConstraint(GenericConstraint):
    """Limit capacity where existing assets remain below a finite limit."""

    name = "constraint_technology_capacity_limit_not_reached"
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAvailableMask,)
    formulation = (
        r"\sym{capacity} \le \sym{capacity_limit} \quad \text{if } "
        r"\sym{capacity_limit} < \infty \text{ and } "
        r"\sym{existing_capacity_is_below_limit}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        limit = m.param(CapacityLimit)
        selected = (limit != np.inf) & m.expr(ExistingCapacityIsBelowLimit)
        return m.var(Capacity).where(selected) <= limit.where(selected, 0.0)
