"""Mask for CAPEX associated with committed capacity."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.technology.existing_capex import ExistingCapex
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)


class ExistingCapexMask(GenericMask):
    """Outstanding CAPEX from committed capacity, including future vintages."""

    name = "existing_capex"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m):
        existing = m.param(ExistingCapex)
        return existing.fillna(0) != 0
