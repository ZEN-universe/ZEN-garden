"""Operational mask derived from available power capacity."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology.capacity_available_mask import (
    CapacityAvailableMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_representative_hours import (
    SetRepresentativeHours,
)
from zen_garden.model.model_view import ModelViewProtocol


class PowerOperationMask(GenericMask):
    """Technology power capacity available in each operational time step."""

    name = "power_operation"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        capacity = m.mask(CapacityAvailableMask)
        representative_hours = list(m.sets[SetRepresentativeHours])
        return capacity.expand_dims(
            {"set_representative_hours": representative_hours}, axis=-1
        )
