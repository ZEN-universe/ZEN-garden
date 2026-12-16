from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component_types.parameter import GenericParameter


class CapacityLimit(GenericParameter):
    """Capacity limit of technologies."""

    name = "capacity_limit"
    symbol = r"\overline{k}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Parameter which specifies the capacity limit of technologies."
    unit_category = {"energy_quantity": 1, "time": -1}
