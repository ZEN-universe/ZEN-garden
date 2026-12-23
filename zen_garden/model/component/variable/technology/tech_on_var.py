from typing import ClassVar

from zen_garden.model.component.mask.technology import (
    OnOffTechnologyMask,
    PowerOperationMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.variable import GenericVariable, VariableType
from zen_garden.model.model_view import ModelViewProtocol


class TechOnVar(GenericVariable):
    """Variable for technology on/off binary."""

    name = "tech_on_var"
    symbol = r"z^{\mathrm{on}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Binary variable which equals 1 when technology h is switched on at "
        "location p and operational time step t, else 0."
    )
    unit_category = {}
    variable_type: ClassVar[VariableType] = "binary"
    masks = (PowerOperationMask, OnOffTechnologyMask)
    mask_default_value = 0.0

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])
