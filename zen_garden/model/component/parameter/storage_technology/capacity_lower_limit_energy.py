from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapacityLowerLimitEnergy(InputParameter):
    """Lower limit on installed storage energy capacity."""

    name = "capacity_lower_limit_energy"
    symbol = r"\underline{e}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Lower limit on installed storage energy capacity."
    unit_category = {"energy_quantity": 1}
    default_value = 0
    default_unit = "capacity_limit_energy"
