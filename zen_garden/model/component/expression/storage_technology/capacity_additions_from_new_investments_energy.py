"""Storage energy capacity commissioned from modeled investments."""

from zen_garden.model.component.algebra import transpose_linear_expression
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.component.variable.storage_technology.capacity_investment_energy import (  # noqa: E501
    CapacityInvestmentEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionsFromNewInvestmentsEnergy(GenericExpression):
    """Storage energy capacity commissioned from investments in modeled years."""

    name = "capacity_additions_from_new_investments_energy"
    symbol = r"\Delta E^{\mathrm{new}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sym[h,n,y - \ell_h]{capacity_investment_energy} \quad \text{if } "
        r"y - \ell_h \in \set{set_years}, \text{ else } 0, \quad \text{with } "
        r"\ell_h = \lceil \sym{construction_time} / \sym{interval_between_years} "
        r"\rceil"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        template = m.template(CapacityAdditionEnergy)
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
        current = (
            in_horizon.to_xarray()
            .broadcast_like(investment.mask)
            .fillna(0)
            .transpose(*template.dims, "set_time_steps_construction")
        )
        shifted = investment.rename(
            {"set_years": "set_time_steps_construction"}
        ).broadcast_like(current)
        aligned = transpose_linear_expression(1 * shifted, current.dims)
        return (current * aligned).sum("set_time_steps_construction")
