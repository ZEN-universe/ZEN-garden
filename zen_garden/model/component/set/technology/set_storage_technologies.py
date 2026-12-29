from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericDomainSet


class SetStorageTechnologies(GenericDomainSet):
    name = "set_storage_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{stor}}"
    doc = "Set of storage technologies."
    subset_of = SetTechnologies
    location_type = "set_nodes"

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_storage_technologies
