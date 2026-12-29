"""Parameter declarations: values read from the input data or derived from it.

A parameter is either an :class:`InputParameter`, whose values are read from the
input files during preprocessing and stored in the input data, or a
:class:`DerivedParameter`, whose values are computed during model construction
by ``compute(m)`` from configuration and already registered parameters. Both
share :meth:`GenericParameter.build`, which registers the value on the
optimization model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, final

import numpy as np
import pandas as pd
import xarray as xr

from zen_garden.model.component.algebra import validate_component_indices
from zen_garden.model.component.building_blocks import (
    HasIndexRelations,
    HasIndices,
    HasSymbol,
    HasUnit,
    is_abstract_component,
)
from zen_garden.model.component.component import GenericComponent
from zen_garden.model.element_type import ENERGY_SYSTEM, lineage, type_name

if TYPE_CHECKING:
    from zen_garden.input.element_data_loader import ElementDataLoader
    from zen_garden.input.input_data import ElementId
    from zen_garden.model.builder import ModelBuilder
    from zen_garden.model.model_view import ModelViewProtocol
    from zen_garden.model.registries.set import ResolvedIndex

ParameterValues = xr.DataArray | pd.Series | dict | float | int
"""A parameter value before registration.

An ``xarray.DataArray`` over the parameter's indices, a ``pandas.Series`` with
one index level per index, a ``dict`` of values per index tuple (no data for
any element), or a number for a scalar parameter.
"""


_FALLBACK_UNITS: dict[str, tuple[str, str | None]] = {
    "capex_capacity_existing": ("opex_specific_fixed", None),
    "capex_capacity_existing_energy": ("opex_specific_fixed_energy", None),
    "capex_specific_transport": ("opex_specific_fixed", None),
    "capex_per_distance_transport": ("opex_specific_fixed", "[length]"),
}
"""Units of parameters that are not in the input files.

The parameter whose unit is used, and the dimension by which it is divided.
"""


@dataclass(frozen=True, slots=True)
class ParameterInputData:
    """Values and units loaded for one parameter."""

    values: Any
    units: Any


@dataclass(frozen=True, slots=True)
class ParameterData:
    """Final parameter value registered in the optimization model."""

    values: ParameterValues
    indices: tuple[str, ...]
    units: Any = None
    resolved_index: ResolvedIndex | None = None


class GenericParameter(
    HasIndices, HasIndexRelations, HasUnit, HasSymbol, GenericComponent
):
    """Base class of :class:`InputParameter` and :class:`DerivedParameter`.

    A concrete parameter derives from one of the two. :meth:`build` runs during
    model construction -- once per rolling-horizon step -- and registers the
    value returned by :meth:`_parameter_data` on the optimization model.
    """

    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if not issubclass(cls, (InputParameter, DerivedParameter)):
            raise TypeError(
                f"{cls.__name__} must derive from InputParameter or DerivedParameter"
            )

    @classmethod
    @final
    def build(cls, builder: "ModelBuilder") -> None:
        """Register this parameter on the optimization model."""
        model = builder.optimization_model
        parameter = cls._parameter_data(builder)
        resolved = parameter.resolved_index or (
            model.sets.resolve_component_indices(cls, parameter.indices)
        )
        component_data = cls._ensure_multi_index(parameter.values)
        if isinstance(component_data, xr.DataArray):
            validate_component_indices(cls.name, parameter.indices, component_data)
            registry_data: xr.DataArray | tuple[Any, list[str]] = component_data
        else:
            registry_data = (component_data, list(parameter.indices))
        model.parameters.add_parameter(
            cls.name,
            cls.doc,
            registry_data,
            parameter.units,
            structural_mask=resolved.structural_mask,
            applied_relations=resolved.applied_relations,
        )

    @classmethod
    def _parameter_data(cls, builder: "ModelBuilder") -> ParameterData:
        """Return the value, indices and units to register."""
        raise NotImplementedError

    @staticmethod
    def _ensure_multi_index(component_data):
        """Represent a one-dimensional Series index as a MultiIndex."""
        if isinstance(component_data, pd.Series) and not isinstance(
            component_data.index, pd.MultiIndex
        ):
            component_data.index = pd.MultiIndex.from_product(
                [component_data.index.to_list()]
            )
        return component_data


class InputParameter(GenericParameter):
    """A parameter read from the input data.

    Lifecycle:

    * :meth:`get_input_data` returns the values during preprocessing;
      :meth:`load_input_data` stores them for each element.
    * :meth:`build` collects the stored values of all elements of the owning
      element type and registers them.

    ``time_series`` parameters are read over ``set_hours`` and aggregated to
    the representative hours. ``input_name`` and ``input_indices`` override
    the name and the indices used in the input files; ``default_value`` and
    ``default_unit`` apply when an input file omits the parameter.
    ``dependencies`` lists the input parameters whose values
    :meth:`get_input_data` reads from the loader, so they are loaded first.
    """

    dependencies: ClassVar[tuple[type["InputParameter"], ...]] = ()
    _accepts_dependencies = True
    time_series: ClassVar[bool] = False
    set_time_steps: ClassVar[str | None] = None
    input_name: ClassVar[str | None] = None
    input_indices: ClassVar[tuple[str, ...] | None] = None
    default_value: ClassVar[int | float | str | None] = None
    default_unit: ClassVar[str | None] = None
    squeeze_singleton: ClassVar[bool] = True
    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        if cls.default_value is not None and cls.default_value not in (0, 1, "inf"):
            raise TypeError(
                f"{cls.__name__}.default_value must be 0, 1, 'inf', or None"
            )
        if (cls.default_value is None) != (cls.default_unit is None):
            raise TypeError(
                f"{cls.__name__}.default_value and default_unit must be set together"
            )
        if not all(
            isinstance(dependency, type) and issubclass(dependency, InputParameter)
            for dependency in cls.dependencies
        ):
            raise TypeError(
                f"{cls.__name__}.dependencies must contain InputParameter classes"
            )

    @classmethod
    def _parameter_data(cls, builder: "ModelBuilder") -> ParameterData:
        """Collect the stored values, model indices and units of all elements."""
        owner = builder.owner_of(cls)
        elements = builder.input_data.elements_of(owner)
        if owner == ENERGY_SYSTEM:
            return cls._energy_system_data(builder, elements[0])
        return cls._collected_data(builder, elements)

    @classmethod
    def _energy_system_data(
        cls, builder: "ModelBuilder", energy_system: "ElementId"
    ) -> ParameterData:
        """Return the value of the energy system, without an index over elements."""
        sets = builder.optimization_model.sets
        resolved = sets.resolve_component_indices(cls, list(cls.indices))
        component_data = cls._stored_value(builder, energy_system)
        if cls.set_time_steps is not None:
            component_data = component_data[sets[cls.set_time_steps]]
        elif cls.squeeze_singleton and not isinstance(component_data, float):
            component_data = component_data.squeeze()
        units = builder.input_data.units[energy_system].get(cls.name, {})
        return ParameterData(component_data, cls.indices, units, resolved)

    @classmethod
    def _collected_data(
        cls, builder: "ModelBuilder", elements: "list[ElementId]"
    ) -> ParameterData:
        """Return the values of all elements, indexed by the element name first."""
        resolved = builder.optimization_model.sets.resolve_component_indices(
            cls, list(cls.indices)
        )
        custom_set = resolved.values
        component_data: Any = {}
        units: dict[str, Any] = {}
        has_series = False
        for element in elements:
            value = cls._stored_value(builder, element)
            if value is None:
                continue
            if isinstance(value, dict):
                component_data.update(
                    {(element.name, key): item for key, item in value.items()}
                )
            elif isinstance(value, pd.Series):
                unit = cls._stored_unit(builder, element)
                if unit is not None:
                    units[element.name] = unit
                # Preserve non-default indices, such as single-directed transport
                # edges, so that pd.concat retains their dimension downstream.
                is_scalar = len(value) == 1 and value.index[0] == 0
                component_data[element.name] = value.squeeze() if is_scalar else value
                has_series |= not is_scalar
            else:
                component_data[element.name] = (
                    [value] if isinstance(value, int) else value
                )
        if np.size(custom_set):
            if has_series:
                component_data = pd.concat(component_data, keys=component_data.keys())
            else:
                component_data = pd.Series(component_data)
            component_data = cls._select_model_index(component_data, custom_set)
        return ParameterData(
            component_data, tuple(resolved.dimensions), units, resolved
        )

    @classmethod
    def _stored_value(cls, builder: "ModelBuilder", element: "ElementId") -> Any:
        """Return the stored value of an element, ``None`` if it has no data."""
        values = builder.horizon_state.values[element]
        if cls.name not in values:
            values = builder.input_data.values[element]
        assert cls.name in values, f"{element.name} has no value for {cls.name}"
        value = values[cls.name]
        assert not isinstance(value, pd.DataFrame), (
            f"The value of {cls.name} for {element.name} must be a Series, not a "
            "DataFrame"
        )
        return value

    @classmethod
    def _stored_unit(cls, builder: "ModelBuilder", element: "ElementId") -> Any:
        """Return the unit of an element's values, ``None`` if it is not known."""
        units = builder.input_data.units[element]
        name, divisor = cls.name, None
        if name not in units:
            if name not in _FALLBACK_UNITS:
                return None
            name, divisor = _FALLBACK_UNITS[name]
        if cls.name in ("conversion_factor", "retrofit_flow_coupling_factor"):
            return units[name]
        unit = units[name]["unit_in_base_units"].units
        if divisor is not None:
            converter = builder.unit_converter
            base_unit = next(
                key
                for key, dimension in converter.base_units.items()
                if dimension == divisor
            )
            unit = unit / converter.ureg(base_unit)
        return unit

    @classmethod
    def _select_model_index(cls, component_data, custom_set):
        """Restrict parameter data to its model index."""
        try:
            return component_data[custom_set]
        except Exception:
            custom_index = pd.Index(custom_set)
            reduced_index = custom_index.copy()
            assert isinstance(custom_index, pd.MultiIndex), (
                f"Custom set {custom_set} is not a MultiIndex. "
                "Please check the index sets of the component."
            )
            for level, shape in enumerate(custom_index.levshape):
                if shape == 1:
                    reduced_index = reduced_index.droplevel(level)
            try:
                component_data = component_data[reduced_index]
                component_data.index = custom_index
                return component_data
            except KeyError as err:
                raise KeyError(
                    f"Parameter {cls.name!r} data cannot be aligned to resolved "
                    f"index {custom_set!r}; source index is {component_data.index!r}"
                ) from err

    @classmethod
    def get_input_data(cls, loader: "ElementDataLoader") -> ParameterInputData | None:
        """Return this parameter's values from the input folder of one element.

        ``loader`` reads the input files (``loader.extract_input_data``) and gives
        the values (``loader.values``) and units (``loader.units``) that are
        already loaded for this element.

        Return ``None`` if the values are stored otherwise, e.g. by the
        time-series aggregation.
        """
        name = cls.input_name or cls.name
        indices = cls._input_indices(loader)
        value = loader.extract_input_data(
            name,
            index_sets=indices,
            unit_category=cls.unit_category,
            parameter_default_value=cls.default_value,
            parameter_default_unit=cls.default_unit,
        )
        return ParameterInputData(value, loader.units.get(name))

    @classmethod
    def load_input_data(cls, loader: "ElementDataLoader") -> None:
        """Store this parameter's returned input data for its element."""
        data = cls.get_input_data(loader)
        if data is None:
            return
        cls._store_value(loader, cls.name, data.values)
        if data.units is not None:
            loader.units[cls.name] = data.units

    @classmethod
    def _store_value(cls, loader: "ElementDataLoader", name: str, value: Any) -> None:
        """Store a loaded value in its time-series or scalar destination."""
        if cls.time_series:
            loader.input_data.time_series[loader.element][name] = value
        else:
            loader.values[name] = value

    @classmethod
    def _input_indices(cls, loader: "ElementDataLoader") -> list[str]:
        """Return the indices of this parameter in the element's input files.

        Without ``input_indices``, these are the model indices except the
        element's own set, with the hourly indices (``set_years``,
        ``set_representative_hours``) of a time series read as ``set_hours``.
        ``set_location`` is the element's location type, and a set with an
        ``input_index`` is read under that name.
        """
        if cls.input_indices is not None:
            indices = list(cls.input_indices)
        else:
            own_sets = {type_name(owner) for owner in lineage(loader.element.type)}
            indices = [index for index in cls.indices if index not in own_sets]
            if cls.time_series:
                hourly = ("set_years", "set_representative_hours")
                indices = [index for index in indices if index not in hourly]
                indices.append("set_hours")

        location_type = loader.location_type
        if "set_location" in indices and location_type is None:
            raise ValueError(f"Element {loader.element.name!r} has no location type")
        input_names = cls._set_input_names()
        return [
            (
                str(location_type)
                if index == "set_location"
                else input_names.get(index, index)
            )
            for index in indices
        ]

    @classmethod
    def _set_input_names(cls) -> dict[str, str]:
        """Return ``{set name: input name}`` for the sets of ``indices``."""
        return {
            index_set.name: input_index
            for index_set in cls._index_classes
            if (input_index := getattr(index_set, "input_index", None))
        }


class DerivedParameter(GenericParameter):
    """A parameter computed during model construction.

    ``compute(m)`` is a ``@staticmethod`` that receives the model view ``m``
    (:mod:`zen_garden.model.model_view`) and returns the value: an
    ``xarray.DataArray`` over ``indices`` or a number for a scalar parameter.
    It reads configuration (``m.config``) and other parameters (``m.param``,
    which builds a parameter on first use). A derived parameter has no input
    data.
    """

    _abstract_component = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if is_abstract_component(cls):
            return
        owner = next(
            (klass for klass in cls.__mro__ if "compute" in klass.__dict__), None
        )
        if owner is None or owner is DerivedParameter:
            raise TypeError(f"{cls.__name__} must define compute(m)")
        if not isinstance(owner.__dict__["compute"], staticmethod):
            raise TypeError(f"{cls.__name__}.compute must be a @staticmethod")

    @staticmethod
    def compute(m: "ModelViewProtocol") -> xr.DataArray | float:
        """Return the value of the parameter."""
        raise NotImplementedError

    @classmethod
    def _parameter_data(cls, builder: "ModelBuilder") -> ParameterData:
        """Return the computed value over the declared indices."""
        from zen_garden.model.model_view import ModelView

        value = cls.compute(ModelView(builder, cls))
        return ParameterData(value, cls.indices)
