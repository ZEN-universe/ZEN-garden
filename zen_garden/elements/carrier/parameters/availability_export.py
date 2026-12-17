from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.parameter.parameter import InputParameter


class AvailabilityExport(InputParameter):
    """Parameter which specifies the availability of carrier export."""

    name = "availability_export"
    symbol = r"a^{\mathrm{exp}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Parameter which specifies the maximum energy that can be exported to "
        "outside the system boundaries."
    )
    unit_category = {"energy_quantity": 1, "time": -1}
    time_series = True
