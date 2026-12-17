from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class ChargeStorageBinary(GenericVariable):
    """Variable for charge storage binary."""

    name = "charge_storage_binary"
    symbol = r"z^{\mathrm{ch}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Binary variable indicating whether the storage technology is in "
        "charging mode (1) or discharging mode (0)."
    )
    unit_category = {}
    variable_type = "binary"
    masks = (PowerOperationMask,)
    mask_default_value = 0.0

    @classmethod
    def should_construct(cls, m):
        return m.config.system.storage_charge_discharge_binary
