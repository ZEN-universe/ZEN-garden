"""Investment decisions whose commissioning occurs after the horizon."""

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
    get_modeled_investment_times,
)
from zen_garden.model.component.index import SetConstructionTimeSteps
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.variable.technology.capacity_investment import (
    CapacityInvestment,
)
from zen_garden.model.model_view import ModelViewProtocol


class InvestmentsBeyondHorizon(GenericExpression):
    """Investments that cannot be commissioned within the modeled horizon."""

    name = "investments_beyond_horizon"
    symbol = r"\Delta K^{\mathrm{inv,beyond}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetTechnologies,
        SetLocation,
        SetConstructionTimeSteps,
    )
    formulation = (
        r"\sym[h,p,v]{capacity_investment} \quad \text{if } v + \lceil "
        r"\sym{construction_time} / \sym{interval_between_years} \rceil "
        r"\notin \set{set_years}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        investment = m.var(CapacityInvestment)
        mapping = get_investment_time_mapping(m)
        current = (
            get_modeled_investment_times(m, mapping)
            .broadcast_like(investment.mask)
            .fillna(0)
        )
        outside = (1 - current).min("set_years")
        renamed = investment.rename({"set_years": "set_time_steps_construction"})
        return align_and_mask(renamed, outside)
