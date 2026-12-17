import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.energy_capacity_addition_eligible_mask import (  # noqa: E501
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.mask.technology._utils import active_previous_years
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyModeledCapexMask(GenericMask):
    """Modeled storage-energy CAPEX within its depreciation period."""

    name = "energy_modeled_capex"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        additions = m.mask(EnergyCapacityAdditionEligibleMask)
        capex = xr.zeros_like(additions, dtype=bool)
        years = list(m.sets[SetYears])
        technologies = m.sets[SetStorageTechnologies]
        for technology in technologies:
            for year in years:
                previous_years = active_previous_years(
                    m, technology, year, "depreciation_time"
                )
                capex.loc[technology, :, year] = additions.sel(
                    set_technologies=technology,
                    set_years=previous_years,
                ).any("set_years")
        return capex
