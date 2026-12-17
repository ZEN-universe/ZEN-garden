"""Mask for capacity potentially supplied by modeled additions."""

import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology._utils import active_previous_years
from zen_garden.model.component.mask.technology.capacity_addition_eligible_mask import (
    CapacityAdditionEligibleMask,
)
from zen_garden.model.component.set.energy_system import SetLocation
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class PotentialNewCapacityMask(GenericMask):
    """Capacity that may be supplied by a surviving modeled addition."""

    name = "potential_new_capacity"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        additions = m.mask(CapacityAdditionEligibleMask)
        capacity = xr.zeros_like(additions, dtype=bool)
        years = list(m.sets[SetYears])
        technologies = m.sets[SetTechnologies]
        for technology in technologies:
            for year in years:
                previous_years = active_previous_years(m, technology, year, "lifetime")
                capacity.loc[technology, :, year] = additions.sel(
                    set_technologies=technology,
                    set_years=previous_years,
                ).any("set_years")
        return capacity
