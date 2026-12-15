"""Reusable structural masks for optimization-model components."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, final

import xarray as xr

from zen_garden.model.component_types.building_blocks import (
    HasIndices,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.linear_expression import validate_component_indices

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor
    from zen_garden.model.registries.mask import MaskRegistry


class GenericMask(HasIndices, GenericComponent):
    """Base class for reusable variable and constraint construction masks.

    Masks are built after all parameters and before any variables. They may
    therefore depend on sets, parameters, configuration, time mappings, and
    other masks, but never on variables or constraints.
    """

    dependencies: ClassVar[tuple[type["GenericMask"], ...]] = ()
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if not all(
            isinstance(dependency, type) and issubclass(dependency, GenericMask)
            for dependency in cls.dependencies
        ):
            raise TypeError(
                f"{cls.__name__}.dependencies must contain GenericMask classes"
            )

    @classmethod
    @final
    def build(
        cls,
        model_constructor: "ModelConstructor",
        registry: "MaskRegistry",
    ) -> xr.DataArray:
        """Construct and validate this structural mask."""
        mask = cls.get_mask(model_constructor, registry)
        if not isinstance(mask, xr.DataArray) or mask.dtype != bool:
            raise TypeError(f"Mask {cls.name!r} must build a boolean DataArray")
        mask = mask.fillna(False)
        validate_component_indices(cls.name, cls.indices, mask)
        return mask

    @classmethod
    @abstractmethod
    def get_mask(
        cls,
        model_constructor: "ModelConstructor",
        registry: "MaskRegistry",
    ) -> xr.DataArray:
        """Return the structural mask using canonical model dimensions."""
