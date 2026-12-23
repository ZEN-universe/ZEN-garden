"""Finite capacity bounds for technologies with on/off operation."""

from typing import cast

import numpy as np
import xarray as xr

from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.parameter.technology.lifetime_existing import (
    LifetimeExisting,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.relation_technology_existing_capacity import (  # noqa: E501
    RelationTechnologyExistingCapacity,
)
from zen_garden.model.component.set.technology.set_existing_capacity_ids import (
    SetExistingCapacityIds,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


def on_off_capacity_upper_bound(m: ModelViewProtocol, *, existing, addition_max, limit):
    """Return the upper bound of a capacity variable for on/off technologies.

    The on/off formulation multiplies capacity by a binary variable and needs
    a finite upper bound: the existing capacity still available in year ``y``
    plus the smaller of the total maximum addition and the capacity limit.
    Technologies without on/off operation are unbounded (``inf``).

    Args:
        m: Model view of the capacity variable (``Capacity`` or
            ``CapacityEnergy``); its first index is the technology set.
        existing: Existing capacity parameter class (per vintage).
        addition_max: Maximum capacity addition parameter class (per year).
        limit: Capacity limit parameter class.

    Returns:
        The upper bound over the variable's indices, or ``None`` if no
        technology of the variable has on/off operation.
    """
    if m.component is None:
        raise ValueError("on_off_capacity_upper_bound needs the calling variable")
    technology_set = m.component.indices[0]
    on_off_technologies = set(m.sets[SetOnOffTechnologies])
    on_off = [
        technology
        for technology in m.sets[technology_set]
        if technology in on_off_technologies
    ]
    if not on_off:
        return None
    technologies = {technology_set: on_off}
    years = list(m.sets[SetYears])
    year = xr.DataArray(years, coords={"set_years": years}, dims="set_years")

    lifetime = m.param(Lifetime, restrict=True).sel(technologies)
    lifetime_existing = m.param(LifetimeExisting, restrict=True).sel(technologies)
    # An existing vintage with a remaining lifetime beyond the technical
    # lifetime counts from year lifetime_existing - lifetime on; otherwise
    # until year lifetime_existing + 1.
    available = xr.where(
        lifetime_existing > lifetime,
        year > lifetime_existing - lifetime,
        year <= lifetime_existing + 1,
    )
    related = m.relation(
        RelationTechnologyExistingCapacity, (technology_set, SetExistingCapacityIds)
    ).sel(technologies)
    available_existing = (
        m.param(existing, restrict=True)
        .sel(technologies)
        .where(available & related, 0)
        .sum("set_existing_capacity_ids")
    )
    total_addition = len(years) * m.param(addition_max, restrict=True).sel(technologies)
    capacity_limit = m.param(limit, restrict=True).sel(technologies)
    # np.minimum keeps the DataArray type at runtime; the stubs return ndarray.
    upper = cast(
        xr.DataArray,
        np.minimum(
            total_addition + available_existing, capacity_limit + available_existing
        ),
    )
    return upper.reindex(
        {technology_set: list(m.sets[technology_set])}, fill_value=np.inf
    )
