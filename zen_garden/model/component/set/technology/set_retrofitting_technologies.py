from zen_garden.model.component.set.set import GenericDomainSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)


class SetRetrofittingTechnologies(GenericDomainSet):
    name = "set_retrofitting_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{retro}}"
    doc = "Set of retrofitting technologies."
    subset_of = SetConversionTechnologies
    location_type = "set_nodes"
    always_construct = False

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_retrofitting_technologies
