from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class OpexSpecificFixedEnergy(InputParameter):
    """Fixed annual OPEX per unit of storage energy capacity."""

    name = "opex_specific_fixed_energy"
    symbol = r"\kappa^{\mathrm{op,fix,E}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Fixed annual OPEX per unit of installed storage energy capacity."
    unit_category = {"money": 1, "energy_quantity": -1}
