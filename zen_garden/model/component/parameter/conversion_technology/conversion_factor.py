import pandas as pd

from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.set.conversion_technology.relation_conversion_technology_dependent_carrier import (  # noqa: E501
    RelationConversionTechnologyDependentCarrier,
)
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetConversionTechnologies


class ConversionFactor(InputParameter):
    """Conversion factor."""

    name = "conversion_factor"
    symbol = r"\eta^{\mathrm{conv}}"
    indices = (
        SetConversionTechnologies,
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Parameter which specifies the slope of the conversion efficiency if "
        "approximated linearly."
    )
    unit_category = {}
    time_series = True
    input_indices = ("set_nodes", "set_hours")
    index_relations = (RelationConversionTechnologyDependentCarrier,)

    @classmethod
    def get_input_data(cls, loader):
        """Load one conversion-factor series per dependent carrier."""
        data, technology = loader.input_data, loader.element.name
        dependent_carriers = list(
            set(
                data.input_carrier[technology] + data.output_carrier[technology]
            ).difference(data.reference_carrier[technology])
        )
        if not dependent_carriers:
            return ParameterInputData(None, None)

        values = {
            carrier: loader.extract_input_data(
                cls.input_name or cls.name,
                index_sets=cls._input_indices(loader),
                unit_category=cls.unit_category,
                subelement=carrier,
            )
            for carrier in dependent_carriers
        }
        combined = pd.DataFrame.from_dict(values)
        combined.columns.name = "carrier"
        combined = combined.stack()
        levels = [combined.index.names[-1], *combined.index.names[:-1]]
        return ParameterInputData(
            combined.reorder_levels(levels), loader.units.get(cls.name)
        )
