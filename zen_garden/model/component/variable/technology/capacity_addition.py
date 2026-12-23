from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.variable import GenericVariable


class CapacityAddition(GenericVariable):
    """Variable for built/added technology capacity."""

    name = "capacity_addition"
    symbol = r"\Delta K"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = (
        "Size of built technology h (invested capacity after construction) at "
        "location p and period y."
    )
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
    masks = (CapacityAdditionEligibleMask,)
    mask_default_value = 0.0
