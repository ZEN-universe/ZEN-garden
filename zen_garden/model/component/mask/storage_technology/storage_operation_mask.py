"""Mask for storage operation."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.storage_inflow_mask import (
    StorageInflowMask,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageOperationMask(GenericMask):
    """Storage operation required by capacity or exogenous inflow."""

    name = "storage_operation"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(PowerOperationMask) | m.mask(StorageInflowMask)
