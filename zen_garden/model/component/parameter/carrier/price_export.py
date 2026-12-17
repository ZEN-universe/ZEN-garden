from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)


class PriceExport(InputParameter):
    """Parameter which specifies the price of carrier export."""

    name = "price_export"
    symbol = r"\pi^{\mathrm{exp}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Parameter which specifies the export carrier price."
    unit_category = {"money": 1, "energy_quantity": -1}
    time_series = True
