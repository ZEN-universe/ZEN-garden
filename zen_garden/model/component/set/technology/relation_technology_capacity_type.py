from zen_garden.model.component.set.energy_system.set_capacity_types import (
    SetCapacityTypes,
)
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)


class RelationTechnologyCapacityType(GenericRelationSet):
    """Meaningful capacity categories for each technology."""

    name = "relation_technology_capacity_type"
    dimensions = (SetTechnologies, SetCapacityTypes)

    @classmethod
    def get_combinations(cls, builder):
        sets = builder.optimization_model.sets
        storage_technologies = set(sets[SetStorageTechnologies])
        return [
            (technology, capacity_type)
            for technology in sets[SetTechnologies]
            for capacity_type in sets[SetCapacityTypes]
            if capacity_type != "energy" or technology in storage_technologies
        ]
