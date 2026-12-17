import numpy as np

from zen_garden.elements.carrier.parameters.demand import Demand
from zen_garden.elements.carrier.parameters.price_shed_demand import PriceShedDemand
from zen_garden.elements.carrier.variables.shed_demand import ShedDemand
from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.constraint.constraint import GenericConstraint


class LimitShedDemandConstraint(GenericConstraint):
    """Limit shedding to demand, or to zero when shedding is disabled."""

    name = "constraint_limit_shed_demand"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{shed_demand} \le \sym{demand} \quad \text{if } "
        r"\sym{price_shed_demand} < \infty, \text{ else } \sym{shed_demand} \le 0"
    )

    @staticmethod
    def define(m):
        allowed = m.param(PriceShedDemand) != np.inf
        return m.var(ShedDemand) <= m.param(Demand).where(allowed, 0.0)
