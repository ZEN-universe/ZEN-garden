"""Shared helpers for technology structural masks."""

import numpy as np

from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.model.model_view import as_view


def year_offset(m, technology: str, parameter: str, *, ceil=False):
    """Return a duration parameter as a number of modeled year intervals."""
    m = as_view(m)
    value = m.param(parameter).sel(set_technologies=technology)
    interval = m.param(IntervalBetweenYears)
    ratio = float(value.item()) / interval
    return int(np.ceil(ratio) if ceil else np.floor(ratio))


def active_previous_years(m, technology: str, year, parameter: str) -> list:
    """Return modeled earlier years still active under a duration parameter."""
    m = as_view(m)
    years = list(m.sets[SetYears])
    duration = year_offset(m, technology, parameter)
    first_year = year - (duration - 1)
    return [previous for previous in years if first_year <= previous <= year]
