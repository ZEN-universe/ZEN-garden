from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.technology import (
    SetExistingCapacityIds,
    SetStorageTechnologies,
)


class CapacityExistingEnergy(InputParameter):
    """Existing storage energy capacity by vintage."""

    name = "capacity_existing_energy"
    symbol = r"e^{\mathrm{ex}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetExistingCapacityIds,
    )
    doc = "Existing storage energy capacity by node and vintage."
    unit_category = {"energy_quantity": 1}
