from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.retrofitting_technology.expressions.retrofit_activity import (
    RetrofitActivity,
)
from zen_garden.elements.retrofitting_technology.expressions.retrofit_base_activity import (  # noqa: E501
    RetrofitBaseActivity,
)
from zen_garden.elements.retrofitting_technology.parameters.retrofit_flow_coupling_factor import (  # noqa: E501
    RetrofitFlowCouplingFactor,
)
from zen_garden.elements.technology.sets import SetConversionTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class RetrofitFlowCouplingConstraint(GenericConstraint):
    """Limit retrofit activity by the activity of its base technology."""

    name = "constraint_retrofit_flow_coupling"
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )

    formulation = (
        r"\sym{retrofit_base_activity} \le"
        r" \sym{retrofit_flow_coupling_factor} \, \sym{retrofit_activity}"
    )

    @staticmethod
    def define(m):
        coupling = m.param(RetrofitFlowCouplingFactor).rename(
            {"set_retrofitting_technologies": "set_conversion_technologies"}
        )
        return m.expr(RetrofitBaseActivity) <= coupling * m.expr(RetrofitActivity)
