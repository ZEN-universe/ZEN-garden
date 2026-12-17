"""Mask for technologies configured for on/off operation."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class OnOffTechnologyMask(GenericMask):
    """Technology-location-time tuples configured for on/off operation."""

    name = "on_off_technology"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        sets = m.sets
        resolved = sets.resolve_indices(
            [
                "set_technologies",
                "set_location",
                "set_years",
                "set_representative_hours",
            ]
        )
        technology_mask = resolved.structural_mask.coords["set_technologies"].isin(
            list(sets[SetOnOffTechnologies])
        )
        return resolved.structural_mask & technology_mask
