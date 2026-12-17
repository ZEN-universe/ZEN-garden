from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYearsEntireHorizon,
)


class CapacityInvestmentExisting(InputParameter):
    """Parameter specifying the size of the previously invested capacities."""

    name = "capacity_investment_existing"
    symbol = r"k^{\mathrm{ex,inv}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYearsEntireHorizon,
    )
    doc = "Parameter which specifies the size of the previously invested capacities."
    unit_category = {"energy_quantity": 1, "time": -1}
