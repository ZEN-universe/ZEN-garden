"""Mask for eligible modeled capacity additions."""

import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology._utils import year_offset
from zen_garden.model.component.parameter.technology.capacity_investment_existing import (  # noqa: E501
    CapacityInvestmentExisting,
)
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.parameter.technology.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.model.component.set.energy_system import SetLocation
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionEligibleMask(GenericMask):
    """Locations and completion years where modeled additions may be nonzero."""

    name = "capacity_addition_eligible"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        existing = m.param(ExistingCapacities).fillna(0)
        capacity_limit = m.param(CapacityLimit)
        eligible = capacity_limit.notnull() & (capacity_limit > existing)
        if not m.config.system.allow_investment:
            return xr.zeros_like(eligible, dtype=bool)

        years = list(m.sets[SetYears])
        for technology in m.sets[SetTechnologies]:
            delay = year_offset(m, technology, "construction_time", ceil=True)
            for completion_year in years:
                investment_year = completion_year - delay
                if investment_year in years:
                    continue
                existing_investment = m.param(CapacityInvestmentExisting)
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
