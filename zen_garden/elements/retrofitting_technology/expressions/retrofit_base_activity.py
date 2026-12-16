"""Operational activity of technologies that can be retrofitted."""

from zen_garden.elements.conversion_technology.expressions.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.sets import SetConversionTechnologies
from zen_garden.elements.technology.sets.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component_types.expression import GenericExpression


class RetrofitBaseActivity(GenericExpression):
    """Reference flow of each retrofit technology."""

    name = "retrofit_base_activity"
    symbol = r"F^{\mathrm{retro}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    dependencies = (ConversionReferenceFlow,)

    formulation = (
        r"\sym{conversion_reference_flow} \quad \text{for }"
        r" \idx{set_conversion_technologies} \in \set{set_retrofitting_technologies}"
    )

    @staticmethod
    def define(m):
        return m.expr(ConversionReferenceFlow).sel(
            {"set_conversion_technologies": m.sets[SetRetrofittingTechnologies]}
        )
