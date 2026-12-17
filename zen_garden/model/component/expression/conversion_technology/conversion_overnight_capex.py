"""Overnight CAPEX of conversion-capacity additions."""

import numpy as np

from zen_garden.elements.conversion_technology.parameters.capex_specific_conversion import (  # noqa: E501
    CapexSpecificConversion,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.energy_system.sets.set_nodes import SetNodes
from zen_garden.elements.technology.sets.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.component.expression.expression import GenericExpression


class ConversionOvernightCapex(GenericExpression):
    """Multiply conversion power additions by their specific CAPEX."""

    name = "conversion_overnight_capex"
    symbol = r"I^{\mathrm{conv}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym[h,p,y]{capex_specific_conversion} \, \sym{capacity_addition}"
        r" \quad \text{if } h \in \set{set_conversion_technologies},\ "
        r"p \in \set{set_nodes}"
    )

    @staticmethod
    def define(m):
        addition = m.var(CapacityAddition).sel(
            set_technologies=m.sets[SetConversionTechnologies],
            set_location=m.sets[SetNodes],
        )
        specific = (
            m.param(CapexSpecificConversion)
            .rename(
                set_conversion_technologies="set_technologies",
                set_nodes="set_location",
            )
            .broadcast_like(addition.lower)
        )
        return (specific * addition).where(~np.isnan(specific))
