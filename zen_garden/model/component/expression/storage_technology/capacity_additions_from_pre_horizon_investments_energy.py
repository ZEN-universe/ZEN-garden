"""Storage energy capacity commissioned from pre-horizon investments."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.model.component.parameter.storage_technology.capacity_investment_existing_energy import (  # noqa: E501
    CapacityInvestmentExistingEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.energy_system.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionsFromPreHorizonInvestmentsEnergy(GenericExpression):
    """Storage energy capacity commissioned from investments before the horizon."""

    name = "capacity_additions_from_pre_horizon_investments_energy"
    symbol = r"\Delta E^{\mathrm{pre}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sym[h,n,y - \ell_h]{capacity_investment_existing_energy} \quad "
        r"\text{if } y - \ell_h \in \set{set_years_entire_horizon} \setminus "
        r"\set{set_years}, \text{ else } 0, \quad \text{with } "
        r"\ell_h = \lceil \sym{construction_time} / \sym{interval_between_years} "
        r"\rceil"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        template = m.template(CapacityAdditionEnergy)
        mapping = get_investment_time_mapping(m).rename_axis(
            index={"set_technologies": "set_storage_technologies"}
        )
        mapping = mapping.loc[m.sets[SetStorageTechnologies].members]
        investment_years = mapping.index.get_level_values("set_time_steps_construction")
        pre_horizon = mapping[
            investment_years.isin(m.sets[SetYearsEntireHorizon])
            & ~investment_years.isin(m.sets[SetYears])
        ]
        parameter = m.param(CapacityInvestmentExistingEnergy).rename(
            {"set_years_entire_horizon": "set_time_steps_construction"}
        )
        existing = (
            pre_horizon.to_xarray()
            .broadcast_like(parameter)
            .fillna(0)
            .transpose(*template.dims, "set_time_steps_construction")
        )
        result = (existing * parameter.broadcast_like(existing)).sum(
            "set_time_steps_construction"
        )
        return result.transpose(*template.dims)
