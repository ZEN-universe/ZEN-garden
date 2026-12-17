from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class CapacityLimitEnergy(InputParameter):
    """Upper limit on installed storage energy capacity."""

    name = "capacity_limit_energy"
    symbol = r"\overline{e}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Upper limit on installed storage energy capacity."
    unit_category = {"energy_quantity": 1}
