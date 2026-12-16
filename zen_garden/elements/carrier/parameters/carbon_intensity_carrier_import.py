from zen_garden.elements.energy_system.sets import SetCarriers, SetNodes, SetYears
from zen_garden.model.component_types.parameter import GenericParameter


class CarbonIntensityCarrierImport(GenericParameter):
    """Parameter which specifies the carbon intensity of carrier import."""

    name = "carbon_intensity_carrier_import"
    symbol = r"\varepsilon^{\mathrm{imp}}"
    indices = (SetCarriers, SetNodes, SetYears)
    doc = (
        "Parameter which specifies the carrier carbon intensity for carrier "
        "import flows."
    )
    unit_category = {"emissions": 1, "energy_quantity": -1}
