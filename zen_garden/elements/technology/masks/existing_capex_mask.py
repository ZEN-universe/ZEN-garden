"""Mask for CAPEX associated with committed capacity."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.parameters.existing_capex import ExistingCapex
from zen_garden.model.component_types.mask import GenericMask


class ExistingCapexMask(GenericMask):
    """Outstanding CAPEX from committed capacity, including future vintages."""

    name = "existing_capex"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m):
        existing = m.param(ExistingCapex)
        return existing.fillna(0) != 0
