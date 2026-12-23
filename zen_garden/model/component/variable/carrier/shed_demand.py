from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.variable import GenericVariable


class ShedDemand(GenericVariable):
    """Variable for shedding carrier demand."""

    name = "shed_demand"
    symbol = r"F^{\mathrm{shed}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Shed carrier demand."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
