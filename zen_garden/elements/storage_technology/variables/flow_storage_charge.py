from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.model.component_types.variable import GenericVariable


class FlowStorageCharge(GenericVariable):
    """Variable for carrier flow into storage technology."""

    name = "flow_storage_charge"
    symbol = r"F^{\mathrm{ch}}"
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    doc = "Carrier flow into a storage technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (PowerOperationMask,)
    mask_default_value = 0.0

    @classmethod
    def get_bounds(cls, m):
        """Bound the flow by the bounds of the capacity in every hour."""
        capacity = m.var(Capacity, restrict=True)
        return capacity.lower, capacity.upper
