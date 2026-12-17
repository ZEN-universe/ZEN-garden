from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.parameter.parameter import InputParameter


class PriceImport(InputParameter):
    """Parameter which specifies the price of carrier import."""

    name = "price_import"
    symbol = r"\pi^{\mathrm{imp}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Parameter which specifies the import carrier price."
    unit_category = {"money": 1, "energy_quantity": -1}
    time_series = True
