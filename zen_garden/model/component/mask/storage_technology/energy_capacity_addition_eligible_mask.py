import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology._utils import (
    canonical_storage_array,
)
from zen_garden.model.component.mask.technology._utils import year_offset
from zen_garden.model.component.parameter.storage_technology.capacity_investment_existing_energy import (  # noqa: E501
    CapacityInvestmentExistingEnergy,
)
from zen_garden.model.component.parameter.storage_technology.capacity_limit_energy import (  # noqa: E501
    CapacityLimitEnergy,
)
from zen_garden.model.component.parameter.storage_technology.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyCapacityAdditionEligibleMask(GenericMask):
    """Storage energy additions that may be completed in the modeled horizon."""

    name = "energy_capacity_addition_eligible"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        existing = canonical_storage_array(m.param(ExistingCapacitiesEnergy).fillna(0))
        limit = canonical_storage_array(m.param(CapacityLimitEnergy))
        eligible = limit.notnull() & (limit > existing)
        if not m.config.system.allow_investment:
            return xr.zeros_like(eligible, dtype=bool)

        years = list(m.sets[SetYears])
        existing_investment = canonical_storage_array(
            m.param(CapacityInvestmentExistingEnergy)
        )
        for technology in m.sets[SetStorageTechnologies]:
            delay = year_offset(m, technology, "construction_time", ceil=True)
            for completion_year in years:
                investment_year = completion_year - delay
                if investment_year in years:
                    continue
                existing_years = existing_investment.coords.get(
                    "set_years_entire_horizon"
                )
                if existing_years is None or investment_year not in existing_years:
                    eligible.loc[technology, :, completion_year] = False
                    continue
                committed = (
                    existing_investment.sel(
                        set_technologies=technology,
                        set_years_entire_horizon=investment_year,
                    ).fillna(0)
                    != 0
                )
                eligible.loc[technology, :, completion_year] &= committed
        return eligible.fillna(False)
