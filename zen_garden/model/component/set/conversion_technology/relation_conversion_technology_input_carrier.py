from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)


class RelationConversionTechnologyInputCarrier(GenericRelationSet):
    """Input carriers belonging to each conversion technology."""

    name = "relation_conversion_technology_input_carrier"
    dimensions = (SetConversionTechnologies, SetCarriers)
    apply_by_default = False

    @classmethod
    def get_combinations(cls, builder):
        return cls.pairs(
            builder.element_registry.get_attribute_of_all_elements(
                builder.element_class_of(cls),
                "input_carrier",
            )
        )
