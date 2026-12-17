from zen_garden.elements.energy_system.sets.set_technologies import SetTechnologies
from zen_garden.model.component_types.set import GenericDomainSet


class SetConversionTechnologies(GenericDomainSet):
    name = "set_conversion_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{conv}}"
    doc = "Set of conversion technologies."
    subset_of = SetTechnologies

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_conversion_technologies
