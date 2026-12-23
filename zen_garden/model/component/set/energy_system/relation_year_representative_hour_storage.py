from zen_garden.model.component.set.energy_system.set_representative_hours_storage import (  # noqa: E501
    SetRepresentativeHoursStorage,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.set import GenericRelationSet


class RelationYearRepresentativeHourStorage(GenericRelationSet):
    """Representative storage hours belonging to each modeled year."""

    name = "relation_year_representative_hour_storage"
    dimensions = (SetYears, SetRepresentativeHoursStorage)

    @classmethod
    def get_combinations(cls, builder):
        representative_hours = builder.time_steps.representative_hours_storage
        assert representative_hours is not None
        return [
            (year, hour)
            for year in builder.model_schema.set_years
            for hour in representative_hours[year]
        ]
