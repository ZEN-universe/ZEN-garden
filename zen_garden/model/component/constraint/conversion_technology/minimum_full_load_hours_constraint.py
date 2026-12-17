import numpy as np
import xarray as xr

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.mask.technology import PowerCapacityYearMask
from zen_garden.model.component.parameter.conversion_technology.min_full_load_hours_fraction import (  # noqa: E501
    MinFullLoadHoursFraction,
)
from zen_garden.model.component.parameter.energy_system.modeled_year_hours import (
    ModeledYearHours,
)
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class MinimumFullLoadHoursConstraint(GenericConstraint):
    """Require a minimum number of full-load hours of each conversion technology."""

    name = "constraint_minimum_full_load_hours"
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
    )
    masks = (PowerCapacityYearMask,)
    formulation = (
        r"\sum_{\idx{set_representative_hours} \in \set{set_representative_hours}}"
        r" \sym{weight_representative_hours} \, \sym{conversion_reference_flow}"
        r" \ge \sym{min_full_load_hours_fraction} \, \sym{modeled_year_hours}"
        r" \, \sym[h,n,y]{capacity}"
        r" \quad \text{if } \sym{min_full_load_hours_fraction} \neq 0"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # The fraction is relative to the hours of the modeled year; the
        # constraint is built only where the fraction is non-zero.
        fraction = m.param(MinFullLoadHoursFraction)
        mask = xr.DataArray(
            ~np.isclose(fraction, 0), dims=fraction.dims, coords=fraction.coords
        )
        term_capacity = (
            fraction * m.param(ModeledYearHours) * m.var(Capacity, restrict=True)
        )
        term_annual_production = (
            m.expr(ConversionReferenceFlow) * m.param(WeightRepresentativeHours)
        ).sum("set_representative_hours")
        lhs = term_annual_production.where(mask) - term_capacity.where(mask)
        return lhs >= 0
