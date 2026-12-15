"""Construction-time mappings shared by capacity expressions.

The helpers take the ``m`` of a ``define(m)`` hook (the reads are recorded on
it) or a ``ModelConstructor``.
"""

import itertools

import numpy as np
import pandas as pd

from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.sets.set_technologies import SetTechnologies
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.elements.technology.parameters.construction_time import ConstructionTime
from zen_garden.model.model_view import as_view


def get_investment_time_mapping(m) -> pd.Series:
    """Return commissioning years mapped to their required investment years.

    Reads ``construction_time`` and ``interval_between_years``: capacity
    commissioned in year ``y`` was invested in year
    :math:`y - \\lceil L^{\\mathrm{con}}_h / \\Delta y \\rceil`.
    """
    m = as_view(m)
    construction_time = m.param(ConstructionTime)
    interval = m.param(IntervalBetweenYears)
    mapping = pd.Series(
        {
            (
                technology,
                year,
                year
                - int(
                    np.ceil(
                        construction_time.sel(set_technologies=technology).item()
                        / interval
                    )
                ),
            ): 1
            for technology, year in itertools.product(
                m.sets[SetTechnologies], m.sets[SetYears]
            )
        }
    )
    mapping.index.names = [
        "set_technologies",
        "set_years",
        "set_time_steps_construction",
    ]
    return mapping
