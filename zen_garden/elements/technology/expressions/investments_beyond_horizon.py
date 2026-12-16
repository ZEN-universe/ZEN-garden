"""Investment decisions whose commissioning occurs after the horizon."""

from zen_garden.elements.energy_system.sets import SetLocation, SetTechnologies
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.elements.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.elements.technology.variables.capacity_investment import (
    CapacityInvestment,
)
from zen_garden.model.component_types.expression import GenericExpression
from zen_garden.model.component_types.index import SetConstructionTimeSteps
from zen_garden.model.linear_expression import align_and_mask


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
    def define(m):
        investment = m.var(CapacityInvestment)
        mapping = get_investment_time_mapping(m)
        current = mapping[
            mapping.index.get_level_values("set_time_steps_construction").isin(
                m.sets[SetYears]
            )
        ]
        current = current.to_xarray().broadcast_like(investment.mask).fillna(0)
        outside = (1 - current).min("set_years")
        renamed = investment.rename({"set_years": "set_time_steps_construction"})
        return align_and_mask(renamed, outside)
