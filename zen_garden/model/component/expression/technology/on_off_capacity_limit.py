"""Finite Big-M capacity limit for technology on/off constraints."""

from typing import cast

import numpy as np
import pandas as pd

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.technology.tech_on_var import TechOnVar
from zen_garden.model.model_view import ModelViewProtocol


class OnOffCapacityLimit(GenericExpression):
    """Upper bound of the capacity, used as Big-M by the on/off linearization."""

    name = "on_off_capacity_limit"
    symbol = r"K^{\mathrm{on}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\overline{\sym{capacity}} \quad \text{(upper bound of the variable; "
        r"must be finite wherever } \sym[h,p,y,r]{tech_on_var} \text{ exists)}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        capacity_limit = m.var(Capacity).upper
        binary_mask = m.var(TechOnVar).mask
        infinite = (capacity_limit.where(binary_mask) == np.inf).to_series()
        infinite_index = cast(pd.MultiIndex, infinite[infinite].index)
        invalid = infinite_index.droplevel(2).unique().to_list()
        if infinite.any():
            raise ValueError(
                f"On/off capacity limit is infinite for {invalid}. Configure finite "
                "capacity limits for these technologies."
            )
        return capacity_limit
