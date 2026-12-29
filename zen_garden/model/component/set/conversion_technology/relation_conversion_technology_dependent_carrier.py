from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)


class RelationConversionTechnologyDependentCarrier(GenericRelationSet):
    """Dependent carriers belonging to each conversion technology."""

    name = "relation_conversion_technology_dependent_carrier"
    dimensions = (SetConversionTechnologies, SetCarriers)
    apply_by_default = False

    @classmethod
    def get_combinations(cls, builder):
        data = builder.input_data
        dependent = {}
        for technology, inputs in data.input_carrier.items():
            carriers = inputs + data.output_carrier[technology]
            carriers.remove(data.reference_carrier[technology][0])
            dependent[technology] = carriers
        return cls.pairs(dependent)
