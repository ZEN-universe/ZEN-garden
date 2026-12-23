from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears


class CarbonIntensityCarrierExport(InputParameter):
    """Parameter which specifies the carbon intensity of carrier export."""

    name = "carbon_intensity_carrier_export"
    symbol = r"\varepsilon^{\mathrm{exp}}"
    indices = (SetCarriers, SetNodes, SetYears)
    doc = (
        "Parameter which specifies the carrier carbon intensity for carrier "
        "export flows."
    )
    unit_category = {"emissions": 1, "energy_quantity": -1}
