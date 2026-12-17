from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.variable import GenericVariable


class FlowExport(GenericVariable):
    """Variable for export flow."""

    name = "flow_export"
    symbol = r"F^{\mathrm{exp}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Node- and time-dependent carrier export from the grid."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
