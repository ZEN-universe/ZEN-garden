from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.variable import GenericVariable


class FlowImport(GenericVariable):
    """Variable for import flow."""

    name = "flow_import"
    symbol = r"F^{\mathrm{imp}}"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Node- and time-dependent carrier import from the grid."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
