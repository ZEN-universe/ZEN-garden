"""Lifetime and depreciation-period calculations for technology vintages.

The helpers take the model view ``m`` of a hook; the reads are recorded on it.
"""

import numpy as np

from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.technology.depreciation_time import (
    DepreciationTime,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


def get_active_vintage_years(
    m: ModelViewProtocol,
    technology: str,
    year: int,
    *,
    use_depreciation_time: bool = False,
) -> range:
    """Return modeled investment years still active in ``year``.

    Reads ``lifetime`` (or ``depreciation_time``) and ``interval_between_years``.
    """
    first_year = _get_first_active_vintage_year(
        m,
        technology,
        year,
        use_depreciation_time=use_depreciation_time,
    )
    first_modeled_year = m.sets[SetYears][0]
    return range(max(first_year, first_modeled_year), year + 1)


def _get_first_active_vintage_year(
    m: ModelViewProtocol,
    technology: str,
    year: int,
    *,
    use_depreciation_time: bool = False,
) -> int:
    """Return the earliest investment year still active in ``year``."""
    duration_parameter = DepreciationTime if use_depreciation_time else Lifetime
    duration = m.param(duration_parameter).sel(set_technologies=technology).item()
    interval = m.param(IntervalBetweenYears)
    active_intervals = int(np.floor(duration / interval)) - 1
    return year - active_intervals
