from zen_garden.elements.energy_system.sets import SetLocation, SetTechnologies
from zen_garden.elements.technology.sets import SetExistingCapacityIds
from zen_garden.model.component.parameter.parameter import InputParameter


class CapacityExisting(InputParameter):
    """Parameter which specifies the existing technology size."""

    name = "capacity_existing"
    symbol = r"k^{\mathrm{ex}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetExistingCapacityIds,
    )
    doc = "Parameter which specifies the existing technology size."
    unit_category = {"energy_quantity": 1, "time": -1}
