from zen_garden.elements.energy_system.sets import SetNodes
from zen_garden.elements.technology.sets import (
    SetExistingCapacityIds,
    SetStorageTechnologies,
)
from zen_garden.model.component.parameter.parameter import InputParameter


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
