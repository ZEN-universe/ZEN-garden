from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericRelationSet


class RelationTechnologyReferenceCarrier(GenericRelationSet):
    """Reference carrier belonging to each technology."""

    name = "relation_technology_reference_carrier"
    dimensions = (SetTechnologies, SetCarriers)
    apply_by_default = False

    @classmethod
    def get_combinations(cls, builder):
        return cls.pairs(
            builder.element_registry.get_attribute_of_all_elements(
                builder.element_class_of(cls),
                "reference_carrier",
            )
        )
