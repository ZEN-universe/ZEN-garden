from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.flow_storage_charge import (
    FlowStorageCharge,
)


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
