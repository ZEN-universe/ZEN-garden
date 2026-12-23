"""Capacity commissioned from investments made before the model horizon."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.construction_time import (
    get_investment_time_mapping,
)
from zen_garden.model.component.parameter.technology.capacity_investment_existing import (  # noqa: E501
    CapacityInvestmentExisting,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.energy_system.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionsFromPreHorizonInvestments(GenericExpression):
    """Capacity commissioned in the modeled years from pre-horizon investments."""

    name = "capacity_additions_from_pre_horizon_investments"
    symbol = r"\Delta K^{\mathrm{pre}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sum_{y' \in \set{set_years_entire_horizon} \setminus \set{set_years}:\ "
        r"y' = y - \lceil \sym{construction_time} / \sym{interval_between_years} "
        r"\rceil} \sym[h,p,y']{capacity_investment_existing}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        addition = m.template(CapacityAddition)
        mapping = get_investment_time_mapping(m)
        investment_years = mapping.index.get_level_values("set_time_steps_construction")
        pre_horizon = mapping[
            investment_years.isin(m.sets[SetYearsEntireHorizon])
            & ~investment_years.isin(m.sets[SetYears])
        ]
        parameter = m.param(CapacityInvestmentExisting).rename(
            {"set_years_entire_horizon": "set_time_steps_construction"}
        )
        existing = (
            pre_horizon.to_xarray()
            .broadcast_like(parameter)
            .fillna(0)
            .transpose(*addition.dims, "set_time_steps_construction")
        )
        result = (existing * parameter.broadcast_like(existing)).sum(
            "set_time_steps_construction"
        )
        return result.transpose(*addition.dims)
