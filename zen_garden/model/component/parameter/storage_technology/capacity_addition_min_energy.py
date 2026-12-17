from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapacityAdditionMinEnergy(InputParameter):
    """Minimum storage energy-capacity addition."""

    name = "capacity_addition_min_energy"
    symbol = r"\underline{\Delta e}"
    indices = (SetStorageTechnologies,)
    doc = "Minimum energy-capacity addition for a storage technology."
    unit_category = {"energy_quantity": 1}
