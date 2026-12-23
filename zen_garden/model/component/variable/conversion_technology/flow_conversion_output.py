from typing import ClassVar

from zen_garden.model.component.set.conversion_technology.relation_conversion_technology_output_carrier import (  # noqa: E501
    RelationConversionTechnologyOutputCarrier,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.variable.conversion_technology.flow_conversion_input import (  # noqa: E501
    FlowConversionInput,
)


class FlowConversionOutput(FlowConversionInput):
    """Variable for carrier output of conversion technologies."""

    name = "flow_conversion_output"
    symbol = r"F^{\mathrm{conv,out}}"
    indices = (
        SetConversionTechnologies,
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Carrier output of conversion technologies."
    unit_category = {"energy_quantity": 1, "time": -1}
    index_relations: ClassVar[tuple[type[GenericRelationSet], ...]] = (
        RelationConversionTechnologyOutputCarrier,
    )
