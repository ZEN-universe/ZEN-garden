from zen_garden.model.component.parameter.conversion_technology.conversion_factor import (  # noqa: E501
    ConversionFactor,
)
from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetRetrofittingTechnologies


class RetrofitFlowCouplingFactor(InputParameter):
    """Flow coupling between a retrofitting technology and its base technology."""

    name = "retrofit_flow_coupling_factor"
    symbol = r"\eta^{\mathrm{retro}}"
    indices = (
        SetRetrofittingTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Parameter which specifies the flow coupling between a retrofitting "
        "technology and its base technology."
    )
    unit_category = {}
    time_series = True
    dependencies = (ConversionFactor,)
