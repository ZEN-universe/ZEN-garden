"""Operational activity of retrofit technologies."""

import pandas as pd

from zen_garden.model.component.algebra import map_and_expand
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.retrofitting_technology.relation_retrofitting_technology_base_technology import (  # noqa: E501
    RelationRetrofittingTechnologyBaseTechnology,
)
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class RetrofitActivity(GenericExpression):
    """Reference flow of the base technology of each retrofit technology."""

    name = "retrofit_activity"
    symbol = r"F^{\mathrm{base}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetConversionTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )

    formulation = (
        r"\sym[b,n,y,r]{conversion_reference_flow}"
        r" \quad \text{with } b \text{ the base technology of }"
        r" \idx{set_retrofitting_technologies}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        base_technologies = {}
        for technology in m.sets[SetRetrofittingTechnologies]:
            related = m.sets.project_relation(
                RelationRetrofittingTechnologyBaseTechnology,
                SetConversionTechnologies,
                set_retrofitting_technologies=technology,
            )
            if len(related) != 1:
                raise ValueError(
                    f"Retrofit technology {technology!r} must have exactly one "
                    f"base technology, found {len(related)}"
                )
            base_technologies[technology] = related[0]
        mapping = pd.Series(base_technologies, name="set_conversion_technologies")
        mapping.index.name = "set_conversion_technologies"
        return map_and_expand(m.expr(ConversionReferenceFlow), mapping)
