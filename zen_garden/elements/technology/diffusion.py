"""Shared technology-diffusion calculations.

The helpers take the ``m`` of a ``define(m)`` hook (the reads are recorded on
it) or a ``ModelConstructor`` (from ``should_construct``).
"""

from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.sets.set_nodes import SetNodes
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.parameters.max_diffusion_rate import (
    MaxDiffusionRate,
)
from zen_garden.elements.technology.sets.relation_technology_location import (
    RelationTechnologyLocation,
)
from zen_garden.elements.technology.sets.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.model_view import as_view


def diffusion_rate(m):
    """Return maximum capacity growth over one investment interval.

    Reads ``max_diffusion_rate`` and ``interval_between_years``:
    :math:`(1 + r^{\\mathrm{diff}})^{\\Delta y} - 1`.
    """
    m = as_view(m)
    rate = (1 + m.param(MaxDiffusionRate)) ** m.param(IntervalBetweenYears) - 1
    return rate.broadcast_like(m.template(CapacityAddition))


def storage_energy_diffusion_rate(m):
    """Return storage energy-capacity growth over one investment interval.

    Reads ``max_diffusion_rate`` and ``interval_between_years``, like
    :func:`diffusion_rate`, on the storage technologies and nodes.
    """
    m = as_view(m)
    rate = (1 + m.param(MaxDiffusionRate)) ** m.param(IntervalBetweenYears) - 1
    rate = rate.sel(set_technologies=m.sets[SetStorageTechnologies])
    rate = rate.rename(
        {
            dimension: replacement
            for dimension, replacement in {
                "set_technologies": "set_storage_technologies",
                "set_location": "set_nodes",
            }.items()
            if dimension in rate.dims
        }
    )
    return rate.broadcast_like(m.template(CapacityAdditionEnergy))


def technology_type_mask(m):
    """Return one for conversion/storage technologies and zero for transport."""
    m = as_view(m)
    location_mask = m.relation(RelationTechnologyLocation)
    return location_mask.sel(set_location=m.sets[SetNodes].members).any("set_location")


def technology_location_mask(m):
    """Select valid node technologies and valid edge transport technologies."""
    return as_view(m).relation(RelationTechnologyLocation)
