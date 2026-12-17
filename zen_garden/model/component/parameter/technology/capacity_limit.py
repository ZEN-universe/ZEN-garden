from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)


class CapacityLimit(InputParameter):
    """Capacity limit of technologies."""

    name = "capacity_limit"
    symbol = r"\overline{k}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Parameter which specifies the capacity limit of technologies."
    unit_category = {"energy_quantity": 1, "time": -1}
