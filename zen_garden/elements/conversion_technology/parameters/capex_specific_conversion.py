from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetConversionTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class CapexSpecificConversion(InputParameter):
    """Slope of the linear capex."""

    name = "capex_specific_conversion"
    symbol = r"\kappa^{\mathrm{cap}}"
    indices = (SetConversionTechnologies, SetNodes, SetYears)
    doc = "Parameter which specifies the slope of the capex if approximated linearly."
    unit_category = {"money": 1, "energy_quantity": -1, "time": 1}
