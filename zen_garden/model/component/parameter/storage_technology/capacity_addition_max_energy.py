from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapacityAdditionMaxEnergy(InputParameter):
    """Maximum storage energy-capacity addition."""

    name = "capacity_addition_max_energy"
    symbol = r"\overline{\Delta e}"
    indices = (SetStorageTechnologies,)
    doc = "Maximum energy-capacity addition for a storage technology."
    unit_category = {"energy_quantity": 1}
