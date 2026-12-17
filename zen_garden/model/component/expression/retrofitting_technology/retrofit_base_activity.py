"""Operational activity of technologies that can be retrofitted."""

from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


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

    formulation = (
        r"\sym{conversion_reference_flow} \quad \text{for }"
        r" \idx{set_conversion_technologies} \in \set{set_retrofitting_technologies}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(ConversionReferenceFlow).sel(
            {"set_conversion_technologies": m.sets[SetRetrofittingTechnologies]}
        )
