from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies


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
