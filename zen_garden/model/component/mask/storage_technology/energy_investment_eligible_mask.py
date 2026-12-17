import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.energy_capacity_addition_eligible_mask import (  # noqa: E501
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.mask.technology._utils import year_offset
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyInvestmentEligibleMask(GenericMask):
    """Investment years that produce eligible storage energy additions."""

    name = "energy_investment_eligible"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        additions = m.mask(EnergyCapacityAdditionEligibleMask)
        investments = xr.zeros_like(additions, dtype=bool)
        years = list(m.sets[SetYears])
        technologies = m.sets[SetStorageTechnologies]
        for technology in technologies:
            delay = year_offset(m, technology, "construction_time", ceil=True)
            for completion_year in years:
                investment_year = completion_year - delay
                if investment_year in years:
                    investments.loc[technology, :, investment_year] |= additions.loc[
                        technology, :, completion_year
                    ]
        return investments
