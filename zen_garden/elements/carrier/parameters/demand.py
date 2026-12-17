from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.parameter.parameter import InputParameter


class Demand(InputParameter):
    """Parameter which specifies the carrier demand."""

    name = "demand"
    symbol = r"d"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Parameter which specifies the carrier demand."
    unit_category = {"energy_quantity": 1, "time": -1}
    time_series = True
