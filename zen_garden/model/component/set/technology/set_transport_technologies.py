from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericDomainSet


class SetTransportTechnologies(GenericDomainSet):
    name = "set_transport_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{trans}}"
    doc = "Set of transport technologies."
    subset_of = SetTechnologies
    location_type = "set_edges"

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_transport_technologies
