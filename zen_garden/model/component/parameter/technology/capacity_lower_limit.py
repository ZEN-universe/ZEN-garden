from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)


class CapacityLowerLimit(InputParameter):
    """Lower capacity limit of technologies."""

    name = "capacity_lower_limit"
    symbol = r"\underline{k}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Parameter which specifies the capacity lower limit of technologies."
    unit_category = {"energy_quantity": 1, "time": -1}
    default_value = 0
    default_unit = "capacity_limit"
