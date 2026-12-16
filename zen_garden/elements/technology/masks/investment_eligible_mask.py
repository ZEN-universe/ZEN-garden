"""Mask for eligible modeled capacity investments."""

import xarray as xr

from zen_garden.elements.energy_system.sets import SetLocation
from zen_garden.elements.energy_system.sets.set_technologies import SetTechnologies
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.elements.technology.masks._utils import year_offset
from zen_garden.elements.technology.masks.capacity_addition_eligible_mask import (
    CapacityAdditionEligibleMask,
)
from zen_garden.model.component_types.mask import GenericMask


class InvestmentEligibleMask(GenericMask):
    """Investment years that map to an eligible completion inside the horizon."""

    name = "investment_eligible"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (CapacityAdditionEligibleMask,)

    @classmethod
    def get_mask(cls, m):
        additions = m.mask(CapacityAdditionEligibleMask)
        investments = xr.zeros_like(additions, dtype=bool)
        years = list(m.sets[SetYears])
        technologies = m.sets[SetTechnologies]
        for technology in technologies:
            delay = year_offset(m, technology, "construction_time", ceil=True)
            for completion_year in years:
                investment_year = completion_year - delay
                if investment_year in years:
                    investments.loc[technology, :, investment_year] |= additions.loc[
                        technology, :, completion_year
                    ]
        return investments
