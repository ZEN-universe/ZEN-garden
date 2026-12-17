from zen_garden.elements.carrier.parameters.carbon_intensity_carrier_export import (
    CarbonIntensityCarrierExport,
)
from zen_garden.elements.carrier.parameters.carbon_intensity_carrier_import import (
    CarbonIntensityCarrierImport,
)
from zen_garden.elements.carrier.variables.flow_export import FlowExport
from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.expression.expression import GenericExpression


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
    def define(m):
        imported = m.var(FlowImport) * m.param(CarbonIntensityCarrierImport)
        exported = m.var(FlowExport) * m.param(CarbonIntensityCarrierExport)
        return imported - exported
