"""Parameter declarations: values read from the input data or derived from it.

A parameter is either an :class:`InputParameter`, whose values are read from the
input files during preprocessing and stored on the elements, or a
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

from zen_garden.model.component_types.building_blocks import (
    HasIndexRelations,
    HasIndices,
    HasSymbol,
    HasUnit,
    is_abstract_component,
)
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.linear_expression import validate_component_indices

if TYPE_CHECKING:
    from zen_garden.model.constructor import ModelConstructor
    from zen_garden.model.model_view import ModelView
    from zen_garden.model.registries.set import ResolvedIndex

ParameterValues = xr.DataArray | pd.Series | dict | float | int
"""A parameter value before registration.

An ``xarray.DataArray`` over the parameter's indices, a ``pandas.Series`` with
one index level per index, a ``dict`` of values per index tuple (no data for
any element), or a number for a scalar parameter.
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
    def build(cls, model_constructor: "ModelConstructor") -> None:
        """Register this parameter on the optimization model."""
        parameter = cls._parameter_data(model_constructor)
        resolved = parameter.resolved_index or (
            model_constructor.optimization_model.sets.resolve_component_indices(
                cls, parameter.indices
            )
        )
        component_data = cls._ensure_multi_index(parameter.values)
        if isinstance(component_data, xr.DataArray):
            validate_component_indices(cls.name, parameter.indices, component_data)
            registry_data: xr.DataArray | tuple[Any, list[str]] = component_data
        else:
            registry_data = (component_data, list(parameter.indices))
        model_constructor.optimization_model.add_parameter(
            cls.name,
            cls.doc,
            registry_data,
            parameter.units,
            structural_mask=resolved.structural_mask,
            applied_relations=resolved.applied_relations,
        )

    @classmethod
    def _parameter_data(cls, model_constructor: "ModelConstructor") -> ParameterData:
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
      :meth:`load_input_data` stores them on each element.
    * :meth:`build` collects the stored values of all elements of the owning
      element class and registers them.

    ``time_series`` parameters are read over ``set_hours`` and aggregated to
    the representative hours. ``input_name`` and ``input_indices`` override
    the name and the indices used in the input files; ``default_value`` and
    ``default_unit`` apply when an input file omits the parameter.
    ``dependencies`` lists the input parameters whose values
    :meth:`get_input_data` reads from the element, so they are loaded first.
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
    def _parameter_data(cls, model_constructor: "ModelConstructor") -> ParameterData:
        """Collect the stored values, model indices and units of all elements."""
        if model_constructor.element_class.singleton:
            return cls._singleton_data(model_constructor)
        return cls._collected_data(model_constructor)

    @classmethod
    def _singleton_data(cls, model_constructor: "ModelConstructor") -> ParameterData:
        """Return the value stored on the only element of a singleton class."""
        sets = model_constructor.optimization_model.sets
        resolved = sets.resolve_component_indices(cls, list(cls.indices))
        element = model_constructor.element_registry.get_singleton(
            model_constructor.element_class
        )
        component_data = getattr(element, cls.name)
        if cls.set_time_steps is not None:
            component_data = component_data[sets[cls.set_time_steps]]
        elif cls.squeeze_singleton and not isinstance(component_data, float):
            component_data = component_data.squeeze()
        units = element.units.get(cls.name, {})
        return ParameterData(component_data, cls.indices, units, resolved)

    @classmethod
    def _collected_data(cls, model_constructor: "ModelConstructor") -> ParameterData:
        """Return the values stored on all elements of the element class."""
        resolved = model_constructor.optimization_model.sets.resolve_component_indices(
            cls, list(cls.indices)
        )
        custom_set = resolved.values
        component_data, units, attribute_is_series = (
            model_constructor.element_registry.get_attribute_of_all_elements_with_units(
                model_constructor.element_class,
                cls.name,
            )
        )
        if np.size(custom_set):
            if attribute_is_series:
                component_data = pd.concat(component_data, keys=component_data.keys())
            else:
                component_data = pd.Series(component_data)
            component_data = cls._select_model_index(component_data, custom_set)
        return ParameterData(
            component_data, tuple(resolved.dimensions), units, resolved
        )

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
    def get_input_data(cls, element: Any) -> ParameterInputData | None:
        """Return this parameter's values from the input dataset.

        Return ``None`` if the values are stored on the element otherwise, e.g.
        by the time-series aggregation.
        """
        name = cls.input_name or cls.name
        indices = cls._input_indices(element)
        value = element.element_data_loader.extract_input_data(
            name,
            index_sets=indices,
            unit_category=cls.unit_category,
            parameter_default_value=cls.default_value,
            parameter_default_unit=cls.default_unit,
        )
        return ParameterInputData(value, element.units.get(name))

    @classmethod
    def load_input_data(cls, element: Any) -> None:
        """Store this parameter's returned input data on its owning element."""
        data = cls.get_input_data(element)
        if data is None:
            return
        cls._store_value(element, cls.name, data.values)
        if data.units is not None:
            element.units[cls.name] = data.units

    @classmethod
    def _store_value(cls, element: Any, name: str, value: Any) -> None:
        """Store a loaded value in its time-series or scalar destination."""
        if cls.time_series:
            element.raw_time_series[name] = value
        else:
            setattr(element, name, value)

    @classmethod
    def _input_indices(cls, element: Any) -> list[str]:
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
            owner_labels = {
                base.__dict__["label"]
                for base in type(element).mro()
                if "label" in base.__dict__
            }
            indices = [index for index in cls.indices if index not in owner_labels]
            if cls.time_series:
                hourly = ("set_years", "set_representative_hours")
                indices = [index for index in indices if index not in hourly]
                indices.append("set_hours")

        location_type = getattr(element, "location_type", None)
        if "set_location" in indices and location_type is None:
            raise ValueError(f"Element {element.name!r} has no location type")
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
            index_set.name: index_set.input_index
            for index_set in cls._index_classes
            if getattr(index_set, "input_index", None)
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
    def compute(m: "ModelView") -> xr.DataArray | float:
        """Return the value of the parameter."""
        raise NotImplementedError

    @classmethod
    def _parameter_data(cls, model_constructor: "ModelConstructor") -> ParameterData:
        """Return the computed value over the declared indices."""
        from zen_garden.model.model_view import ModelView

        value = cls.compute(ModelView(model_constructor, cls))
        return ParameterData(value, cls.indices)
