import numpy as np

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.carrier.price_shed_demand import (
    PriceShedDemand,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.carrier.shed_demand import ShedDemand
from zen_garden.model.model_view import ModelViewProtocol


class CostShedDemand(GenericExpression):
    """Hourly cost of demand shedding where a finite price is configured."""

    name = "cost_shed_demand"
    symbol = r"C^{\mathrm{shed}}"
    unit_category = {"money": 1, "time": -1}
    indices = (SetCarriers, SetNodes, SetYears, SetRepresentativeHours)
    formulation = (
        r"\sym{price_shed_demand} \, \sym{shed_demand} \quad \text{if } "
        r"\sym{price_shed_demand} < \infty, \text{ else } 0"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        price = m.param(PriceShedDemand)
        return (price * m.var(ShedDemand)).where(price != np.inf, 0)
