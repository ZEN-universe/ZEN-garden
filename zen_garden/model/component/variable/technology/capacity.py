from zen_garden.model.component.helper.technology.capacity_bounds import (
    on_off_capacity_upper_bound,
)
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.parameter.technology.capacity_addition_max import (
    CapacityAdditionMax,
)
from zen_garden.model.component.parameter.technology.capacity_existing import (
    CapacityExisting,
)
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.model_view import ModelViewProtocol


class Capacity(GenericVariable):
    """Variable for installed technology capacity."""

    name = "capacity"
    symbol = r"K"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Size of installed technology h at location p and period y."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (CapacityAvailableMask,)
    mask_default_value = 0.0

    lower = 0.0

    @classmethod
    def get_bounds(cls, m: ModelViewProtocol):
        """Return finite upper bounds for technologies with on/off operation."""
        return cls.lower, on_off_capacity_upper_bound(
            m,
            existing=CapacityExisting,
            addition_max=CapacityAdditionMax,
            limit=CapacityLimit,
        )
