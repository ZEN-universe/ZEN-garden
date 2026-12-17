from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.technology import SetExistingCapacityIds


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
