"""Mask for active annual CAPEX."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology.existing_capex_mask import (
    ExistingCapexMask,
)
from zen_garden.model.component.mask.technology.modeled_capex_mask import (
    ModeledCapexMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapexActiveMask(GenericMask):
    """Existing or modeled annual CAPEX active in a model year."""

    name = "capex_active"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(ExistingCapexMask) | m.mask(ModeledCapexMask)
