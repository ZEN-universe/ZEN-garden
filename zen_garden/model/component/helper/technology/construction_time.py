"""Construction-time mappings shared by capacity expressions.

The helpers take the model view ``m`` of a hook; the reads are recorded on it.
"""

import itertools

import numpy as np
import pandas as pd

from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.technology.construction_time import (
    ConstructionTime,
)
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


def get_investment_time_mapping(m: ModelViewProtocol) -> pd.Series:
    """Return commissioning years mapped to their required investment years.

    Reads ``construction_time`` and ``interval_between_years``: capacity
    commissioned in year ``y`` was invested in year
    :math:`y - \\lceil L^{\\mathrm{con}}_h / \\Delta y \\rceil`.
    """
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
