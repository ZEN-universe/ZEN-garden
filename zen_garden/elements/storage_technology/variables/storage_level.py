from zen_garden.elements.storage_technology.masks import StorageStateMask
from zen_garden.model.component_types.variable import GenericVariable


class StorageLevel(GenericVariable):
    """Variable for storage level."""

    name = "storage_level"
    symbol = r"S^{\mathrm{level}}"
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_years",
        "set_representative_hours_storage",
    )
    doc = "Storage level of storage technology on node in each storage time step."
    unit_category = {"energy_quantity": 1}
    lower = 0.0
    masks = (StorageStateMask,)
    mask_default_value = 0.0
