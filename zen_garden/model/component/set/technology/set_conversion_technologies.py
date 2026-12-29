from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericDomainSet


class SetConversionTechnologies(GenericDomainSet):
    name = "set_conversion_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{conv}}"
    doc = "Set of conversion technologies."
    subset_of = SetTechnologies
    location_type = "set_nodes"

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_conversion_technologies
