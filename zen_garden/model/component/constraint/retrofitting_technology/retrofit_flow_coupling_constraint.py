from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.retrofitting_technology.retrofit_activity import (  # noqa: E501
    RetrofitActivity,
)
from zen_garden.model.component.expression.retrofitting_technology.retrofit_base_activity import (  # noqa: E501
    RetrofitBaseActivity,
)
from zen_garden.model.component.parameter.retrofitting_technology.retrofit_flow_coupling_factor import (  # noqa: E501
    RetrofitFlowCouplingFactor,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        coupling = m.param(RetrofitFlowCouplingFactor).rename(
            {"set_retrofitting_technologies": "set_conversion_technologies"}
        )
        return m.expr(RetrofitBaseActivity) <= coupling * m.expr(RetrofitActivity)
