"""Shared computation for the derived ``existing_*`` technology parameters.

``existing_capacities`` and ``existing_capex`` aggregate, per investment year,
the still-active vintages of existing capacity. They are recomputed at every
model-construction step because rolling-horizon runs mutate the underlying
existing-capacity parameters between steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import xarray as xr

from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.parameter.technology.lifetime_existing import (
    LifetimeExisting,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetNodes,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies

if TYPE_CHECKING:
    from zen_garden.model.component.parameter.parameter import GenericParameter
    from zen_garden.model.model_view import ModelViewProtocol

_QUANTITY_INDEX = [SetTechnologies.name, SetLocation.name, SetYears.name]


def compute_existing_quantity(
    m: ModelViewProtocol,
    source: type["GenericParameter"],
    *,
    storage_energy: bool = False,
) -> xr.DataArray:
    """Sum ``source`` over existing-capacity vintages still active.

    Args:
        m: Model view of the derived parameter being computed.
        source: The per-vintage parameter to aggregate (e.g.
            ``CapacityExisting`` or ``CapexCapacityExisting``).
        storage_energy: Whether ``source`` is a storage energy parameter over
            ``set_storage_technologies`` and ``set_nodes``.

    Returns:
        The aggregated quantity over technologies, locations and years (or
        storage technologies, nodes and years); positions outside the
        technology index are NaN and dropped on registration.
    """
    values = m.param(source)
    if values.size == 0:
        quantity = _restrict_to_technology_index(m, xr.DataArray(0.0))
        return (
            _select_storage_energy_quantity(m, quantity) if storage_energy else quantity
        )
    if storage_energy:
        values = values.rename(
            {
                "set_storage_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
    still_active = _still_active_vintages(
        m, m.param(LifetimeExisting), m.param(Lifetime)
    )
    quantity = (values * still_active).sum("set_existing_capacity_ids")
    quantity = _restrict_to_technology_index(m, quantity)
    if not storage_energy:
        return quantity
    return _select_storage_energy_quantity(m, quantity)


def _select_storage_energy_quantity(
    m: ModelViewProtocol, quantity: xr.DataArray
) -> xr.DataArray:
    """Select storage technologies and expose their energy-capacity indices."""
    return quantity.sel(
        set_technologies=m.sets[SetStorageTechnologies],
        set_location=m.sets[SetNodes],
    ).rename(
        {
            "set_technologies": "set_storage_technologies",
            "set_location": "set_nodes",
        }
    )


def _still_active_vintages(
    m: ModelViewProtocol,
    lifetime_existing: xr.DataArray,
    lifetime: xr.DataArray,
) -> xr.DataArray:
    """Boolean mask over (technology, location, vintage, year).

    A vintage is still active in a year if the years elapsed since the start of
    the optimization horizon cover its remaining lifetime overhang relative to a
    newly built unit. NaN remaining lifetimes (absent vintages) resolve to
    ``False``.
    """
    interval = m.param(IntervalBetweenYears)
    years = list(m.sets[SetYears])
    year = xr.DataArray(years, coords={"set_years": years}, dims="set_years")
    elapsed = (year - years[0]) * interval

    lifetime_overhang = lifetime_existing - lifetime
    active_when_older = elapsed >= lifetime_overhang
    active_when_newer = elapsed + interval <= lifetime_existing
    return xr.where(lifetime_overhang >= 0, active_when_older, active_when_newer)


def _restrict_to_technology_index(
    m: ModelViewProtocol, quantity: xr.DataArray
) -> xr.DataArray:
    """Keep only valid technology, location, and year tuples."""
    structural_mask = m.sets.resolve_indices(_QUANTITY_INDEX).structural_mask
    return quantity.reindex_like(structural_mask).where(structural_mask)
