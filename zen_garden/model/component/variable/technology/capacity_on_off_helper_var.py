from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.tech_on_var import TechOnVar


class CapacityOnOffHelperVar(TechOnVar):
    """Variable for capacity on/off helper."""

    name = "capacity_on_off_helper_var"
    symbol = r"\widehat{K}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Product of installed capacity and the technology on/off state."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
    variable_type = "continuous"
