from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)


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
