from typing import ClassVar

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import (
    OnOffTechnologyMask,
    PowerOperationMask,
)
from zen_garden.elements.technology.sets.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component_types.variable import GenericVariable, VariableType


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
    def should_construct(cls, model_constructor):
        sets = model_constructor.optimization_model.sets
        return bool(sets[SetOnOffTechnologies])
