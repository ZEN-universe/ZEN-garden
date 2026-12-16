from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.parameter import GenericParameter


class CapacityAdditionMinEnergy(GenericParameter):
    """Minimum storage energy-capacity addition."""

    name = "capacity_addition_min_energy"
    symbol = r"\underline{\Delta e}"
    indices = (SetStorageTechnologies,)
    doc = "Minimum energy-capacity addition for a storage technology."
    unit_category = {"energy_quantity": 1}
