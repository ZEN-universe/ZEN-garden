from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_existing_capacity_ids import (
    SetExistingCapacityIds,
)


class RelationTechnologyExistingCapacity(GenericRelationSet):
    """Existing-capacity identifiers belonging to each technology."""

    name = "relation_technology_existing_capacity"
    dimensions = (SetTechnologies, SetExistingCapacityIds)

    @classmethod
    def get_combinations(cls, builder):
        return cls.pairs(
            builder.element_registry.get_attribute_of_all_elements(
                builder.element_class_of(cls),
                "set_technologies_existing",
            )
        )
