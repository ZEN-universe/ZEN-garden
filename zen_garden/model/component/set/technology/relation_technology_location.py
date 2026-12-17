from zen_garden.model.component.set.energy_system.set_location import SetLocation
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)


class RelationTechnologyLocation(GenericRelationSet):
    """Locations at which each technology can be constructed."""

    name = "relation_technology_location"
    dimensions = (SetTechnologies, SetLocation)

    @classmethod
    def get_combinations(cls, builder):
        sets = builder.optimization_model.sets
        node_technologies = list(
            dict.fromkeys(
                [
                    *sets[SetConversionTechnologies],
                    *sets[SetStorageTechnologies],
                    *sets[SetRetrofittingTechnologies],
                ]
            )
        )
        combinations = [
            (technology, node)
            for technology in node_technologies
            for node in builder.network_topology.set_nodes
        ]
        combinations.extend(
            (technology, edge)
            for technology in sets[SetTransportTechnologies]
            for edge in builder.network_topology.set_edges
        )
        return combinations
