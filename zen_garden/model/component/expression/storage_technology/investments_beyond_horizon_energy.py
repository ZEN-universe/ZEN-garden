"""Storage energy investments completed after the modeled horizon."""

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.model.component.index import SetConstructionTimeSteps
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_investment_energy import (  # noqa: E501
    CapacityInvestmentEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class InvestmentsBeyondHorizonEnergy(GenericExpression):
    """Storage energy investments that cannot be completed within the horizon."""

    name = "investments_beyond_horizon_energy"
    symbol = r"\Delta E^{\mathrm{inv,beyond}}"
    unit_category = {"energy_quantity": 1}
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetConstructionTimeSteps,
    )
    formulation = (
        r"\sym[h,n,v]{capacity_investment_energy} \quad \text{if } "
        r"v + \ell_h \notin \set{set_years}, \quad \text{with } "
        r"\ell_h = \lceil \sym{construction_time} / \sym{interval_between_years} "
        r"\rceil"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        investment = m.var(CapacityInvestmentEnergy)
        mapping = get_investment_time_mapping(m).rename_axis(
            index={"set_technologies": "set_storage_technologies"}
        )
        mapping = mapping.loc[m.sets[SetStorageTechnologies].members]
        in_horizon = mapping[
            mapping.index.get_level_values("set_time_steps_construction").isin(
                m.sets[SetYears]
            )
        ]
        current = in_horizon.to_xarray().broadcast_like(investment.mask).fillna(0)
        outside = (1 - current).min("set_years")
        renamed = investment.rename({"set_years": "set_time_steps_construction"})
        return align_and_mask(renamed, outside)
