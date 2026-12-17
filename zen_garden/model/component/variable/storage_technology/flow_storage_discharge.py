from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.storage_technology.variables.flow_storage_charge import (
    FlowStorageCharge,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies


class FlowStorageDischarge(FlowStorageCharge):
    """Variable for carrier flow out of storage technology."""

    name = "flow_storage_discharge"
    symbol = r"F^{\mathrm{dis}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Carrier flow discharged from a storage technology."
    unit_category = {"energy_quantity": 1, "time": -1}
