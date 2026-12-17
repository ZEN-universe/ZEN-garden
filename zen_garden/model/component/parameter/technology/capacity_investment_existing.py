from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYearsEntireHorizon,
)
from zen_garden.model.component.parameter.parameter import InputParameter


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
