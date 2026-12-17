from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.model_view import ModelViewProtocol


class FlowStorageCharge(GenericVariable):
    """Variable for carrier flow into storage technology."""

    name = "flow_storage_charge"
    symbol = r"F^{\mathrm{ch}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Carrier flow into a storage technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (PowerOperationMask,)
    mask_default_value = 0.0

    @classmethod
    def get_bounds(cls, m: ModelViewProtocol):
        """Bound the flow by the bounds of the capacity in every hour."""
        capacity = m.var(Capacity, restrict=True)
        return capacity.lower, capacity.upper
