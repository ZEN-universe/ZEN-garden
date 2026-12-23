"""Shared technology-diffusion calculations.

The helpers take the model view ``m`` of a hook (``define`` or
``should_construct``); the reads are recorded on it.
"""

from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.technology.max_diffusion_rate import (
    MaxDiffusionRate,
)
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.technology.relation_technology_location import (
    RelationTechnologyLocation,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


def diffusion_rate(m: ModelViewProtocol):
    """Return maximum capacity growth over one investment interval.

    Reads ``max_diffusion_rate`` and ``interval_between_years``:
    :math:`(1 + r^{\\mathrm{diff}})^{\\Delta y} - 1`.
    """
    rate = (1 + m.param(MaxDiffusionRate)) ** m.param(IntervalBetweenYears) - 1
    return rate.broadcast_like(m.template(CapacityAddition))


def storage_energy_diffusion_rate(m: ModelViewProtocol):
    """Return storage energy-capacity growth over one investment interval.

    Reads ``max_diffusion_rate`` and ``interval_between_years``, like
    :func:`diffusion_rate`, on the storage technologies and nodes.
    """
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


def technology_type_mask(m: ModelViewProtocol):
    """Return one for conversion/storage technologies and zero for transport."""
    location_mask = m.relation(RelationTechnologyLocation)
    return location_mask.sel(set_location=m.sets[SetNodes].members).any("set_location")


def technology_location_mask(m: ModelViewProtocol):
    """Select valid node technologies and valid edge transport technologies."""
    return m.relation(RelationTechnologyLocation)
