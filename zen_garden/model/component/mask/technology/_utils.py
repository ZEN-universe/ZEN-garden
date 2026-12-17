"""Shared helpers for technology structural masks."""

import numpy as np

from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


def year_offset(m: ModelViewProtocol, technology: str, parameter: str, *, ceil=False):
    """Return a duration parameter as a number of modeled year intervals."""
    value = m.param(parameter).sel(set_technologies=technology)
    interval = m.param(IntervalBetweenYears)
    ratio = float(value.item()) / interval
    return int(np.ceil(ratio) if ceil else np.floor(ratio))


def active_previous_years(
    m: ModelViewProtocol, technology: str, year, parameter: str
) -> list:
    """Return modeled earlier years still active under a duration parameter."""
    years = list(m.sets[SetYears])
    duration = year_offset(m, technology, parameter)
    first_year = year - (duration - 1)
    return [previous for previous in years if first_year <= previous <= year]
