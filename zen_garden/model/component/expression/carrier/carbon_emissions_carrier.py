from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.carrier.carbon_intensity_carrier_export import (  # noqa: E501
    CarbonIntensityCarrierExport,
)
from zen_garden.model.component.parameter.carrier.carbon_intensity_carrier_import import (  # noqa: E501
    CarbonIntensityCarrierImport,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.carrier.flow_export import FlowExport
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsCarrier(GenericExpression):
    """Hourly carrier emissions from imports minus exported emissions."""

    name = "carbon_emissions_carrier"
    symbol = r"M^{\mathrm{carrier}}"
    unit_category = {"emissions": 1, "time": -1}
    indices = (SetCarriers, SetNodes, SetYears, SetRepresentativeHours)
    formulation = (
        r"\sym{carbon_intensity_carrier_import} \, \sym{flow_import}"
        r" - \sym{carbon_intensity_carrier_export} \, \sym{flow_export}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        imported = m.var(FlowImport) * m.param(CarbonIntensityCarrierImport)
        exported = m.var(FlowExport) * m.param(CarbonIntensityCarrierExport)
        return imported - exported
