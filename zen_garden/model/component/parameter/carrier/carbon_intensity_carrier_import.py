from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetCarriers, SetNodes, SetYears


class CarbonIntensityCarrierImport(InputParameter):
    """Parameter which specifies the carbon intensity of carrier import."""

    name = "carbon_intensity_carrier_import"
    symbol = r"\varepsilon^{\mathrm{imp}}"
    indices = (SetCarriers, SetNodes, SetYears)
    doc = (
        "Parameter which specifies the carrier carbon intensity for carrier "
        "import flows."
    )
    unit_category = {"emissions": 1, "energy_quantity": -1}
