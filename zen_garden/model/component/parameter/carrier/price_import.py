from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)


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
