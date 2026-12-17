from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class FlowStorageInflow(InputParameter):
    """Energy inflow into storage technologies."""

    name = "flow_storage_inflow"
    symbol = r"q^{\mathrm{in}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Energy inflow for storage technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    time_series = True
