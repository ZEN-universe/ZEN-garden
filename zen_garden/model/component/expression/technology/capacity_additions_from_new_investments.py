"""Capacity commissioned from decisions inside the modeled horizon."""

from zen_garden.model.component.algebra import transpose_linear_expression
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.component.variable.technology.capacity_investment import (
    CapacityInvestment,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionsFromNewInvestments(GenericExpression):
    """Capacity commissioned from investments made within the modeled horizon."""

    name = "capacity_additions_from_new_investments"
    symbol = r"\Delta K^{\mathrm{new}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sum_{y' \in \set{set_years}:\ y' = y - \lceil \sym{construction_time} / "
        r"\sym{interval_between_years} \rceil} \sym[h,p,y']{capacity_investment}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        addition = m.template(CapacityAddition)
        investment = m.var(CapacityInvestment)
        mapping = get_investment_time_mapping(m)
        in_horizon = mapping[
            mapping.index.get_level_values("set_time_steps_construction").isin(
                m.sets[SetYears]
            )
        ]
        current = (
            in_horizon.to_xarray()
            .broadcast_like(investment.mask)
            .fillna(0)
            .transpose(*addition.dims, "set_time_steps_construction")
        )
        shifted = investment.rename(
            {"set_years": "set_time_steps_construction"}
        ).broadcast_like(current)
        aligned = transpose_linear_expression(1 * shifted, current.dims)
        return (current * aligned).sum("set_time_steps_construction")
