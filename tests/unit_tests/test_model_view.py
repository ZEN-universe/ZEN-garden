"""Tests for the model view ``m`` passed to ``define(m)`` hooks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import xarray as xr

from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.lazy_build import LazyBuilder
from zen_garden.model.model_view import (
    ModelView,
    ModelViewProtocol,
    as_view,
    call_hook,
    check_reads,
)
from zen_garden.model.registries.expression import ExpressionRegistry
from zen_garden.model.registries.set import DomainSet
from zen_garden.model.registries.set_registry import SetRegistry


class _Lookup(dict):
    """A registry stand-in that raises KeyError for unknown components."""

    def __getitem__(self, key):
        return super().__getitem__(key if isinstance(key, str) else key.name)


def _sets() -> SetRegistry:
    sets = SetRegistry(MagicMock())
    sets.add_domain(DomainSet("set_technologies", ["boiler", "battery", "tank"]))
    sets.add_domain(DomainSet("set_storage_technologies", ["battery", "tank"]))
    sets.add_domain(DomainSet("set_cold_storages", ["tank"]))
    sets.add_domain(DomainSet("set_location", ["CH", "DE", "CH-DE"]))
    sets.add_domain(DomainSet("set_nodes", ["CH", "DE"]))
    sets.subset_parents.update(
        {
            "set_storage_technologies": "set_technologies",
            "set_cold_storages": "set_technologies",
            "set_nodes": "set_location",
        }
    )
    return sets


def _constructor(**registries):
    model = SimpleNamespace(
        variables=_Lookup(registries.get("variables", {})),
        parameters=_Lookup(registries.get("parameters", {})),
        expressions=registries.get("expressions", ExpressionRegistry()),
        masks=_Lookup(registries.get("masks", {})),
        sets=registries.get("sets", _sets()),
        builder=registries.get("builder", LazyBuilder()),
    )
    return SimpleNamespace(
        optimization_model=model, config="config", time_steps="time_steps"
    )


def _component(indices):
    return type(
        "_Caller",
        (GenericConstraint,),
        {
            "name": "constraint_caller",
            "doc": "Caller.",
            "indices": indices,
            "formulation": "0 = 0",
            "define": staticmethod(lambda m: None),
        },
    )


def _spec(name):
    return SimpleNamespace(name=name)


def _lifetime():
    return xr.DataArray(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        coords={
            "set_technologies": ["boiler", "battery", "tank"],
            "set_location": ["CH", "DE", "CH-DE"],
        },
        dims=("set_technologies", "set_location"),
    )


# Reading components ----------------------------------------------------------


def test_view_returns_components_and_records_reads_in_order():
    capacity, cost = object(), xr.DataArray(1.0)
    view = ModelView(
        _constructor(variables={"capacity": capacity}, parameters={"cost": cost})
    )

    assert view.var(_spec("capacity")) is capacity
    assert view.param("cost") is cost
    assert view.var("capacity") is capacity
    assert view.reads == [_spec("capacity"), "cost", "capacity"]


@pytest.mark.parametrize("method", ["var", "param"])
def test_unknown_variables_and_parameters_raise_a_clear_error(method):
    view = ModelView(_constructor(), _component(()))

    with pytest.raises(KeyError, match=f"_Caller: {method}.* 'missing' is not"):
        getattr(view, method)("missing")


def test_skipped_expression_raises_unless_a_default_is_given():
    expressions = ExpressionRegistry()
    expressions.skipped["storage_flow"] = "its index set 'set_storage' has no members"
    view = ModelView(_constructor(expressions=expressions), _component(()))

    with pytest.raises(KeyError, match="was skipped because its index set"):
        view.expr("storage_flow")
    assert view.expr("storage_flow", default=0) == 0


def test_undeclared_expression_raises_even_with_a_default():
    view = ModelView(_constructor(), _component(()))

    with pytest.raises(KeyError, match="'later' is not registered"):
        view.expr("later", default=0)


def test_declared_components_are_built_on_first_read():
    constructor = _constructor()
    model = constructor.optimization_model
    built = []

    def build_expression():
        built.append("expression")
        model.expressions._expressions["net_supply"] = xr.DataArray(3.0)

    def build_parameter():
        built.append("parameter")
        model.parameters["cost"] = xr.DataArray(1.0)

    model.builder.declare("expression", "net_supply", build_expression)
    model.builder.declare("parameter", "cost", build_parameter)
    view = ModelView(constructor)

    assert float(view.expr("net_supply")) == 3.0
    assert float(view.param("cost")) == 1.0
    view.expr("net_supply")
    assert built == ["expression", "parameter"]


def test_mask_read_only_by_other_masks_is_built_in_the_callers_context():
    constructor = _constructor()
    added = []
    constructor.optimization_model.masks = _MaskStore(added)
    helper = type("HelperMask", (), {"name": "helper_mask"})
    view = ModelView(constructor)

    assert view.mask(helper) == "helper_mask built"
    assert added == [(helper, constructor)]
    assert view.mask("helper_mask") == "helper_mask built"
    assert len(added) == 1


class _MaskStore:
    """A mask registry stand-in that records which masks it built."""

    def __init__(self, added):
        self.added = added
        self.built = {}

    def add(self, mask, owner):
        self.added.append((mask, owner))
        self.built[mask.name] = f"{mask.name} built"

    def __getitem__(self, mask):
        return self.built[mask if isinstance(mask, str) else mask.name]


def test_default_is_ignored_for_built_expressions():
    expressions = ExpressionRegistry()
    value = xr.DataArray(3.0)
    expressions._expressions["net_supply"] = value
    view = ModelView(_constructor(expressions=expressions))

    assert view.expr("net_supply", default=0) is value


def test_template_gives_zeros_on_the_variable_coordinates_without_a_read():
    variable = SimpleNamespace(lower=_lifetime())
    view = ModelView(_constructor(variables={"capacity": variable}))

    template = view.template("capacity")

    assert template.dims == ("set_technologies", "set_location")
    assert (template == 0).all()
    assert view.reads == []


def test_as_view_wraps_a_constructor_and_keeps_a_view():
    constructor = _constructor()
    view = ModelView(constructor)

    assert as_view(view) is view
    wrapped = as_view(constructor)
    assert isinstance(wrapped, ModelView)
    assert wrapped.model_constructor is constructor


def test_context_properties_and_relation_masks():
    sets = MagicMock()
    sets.relation_mask.return_value = "mask"
    view = ModelView(_constructor(sets=sets, masks={"mask_a": "built"}))

    assert view.config == "config"
    assert view.time_steps == "time_steps"
    assert view.sets is sets
    assert view.mask("mask_a") == "built"
    assert view.relation("relation_a", ("set_nodes",)) == "mask"
    sets.relation_mask.assert_called_once_with("relation_a", ("set_nodes",))


# restrict=True ---------------------------------------------------------------


def test_restrict_selects_and_renames_subset_dimensions():
    view = ModelView(
        _constructor(parameters={"lifetime": _lifetime()}),
        _component(("set_storage_technologies", "set_nodes", "set_years")),
    )

    restricted = view.param("lifetime", restrict=True)

    assert restricted.dims == ("set_storage_technologies", "set_nodes")
    assert list(restricted.indexes["set_storage_technologies"]) == ["battery", "tank"]
    assert list(restricted.indexes["set_nodes"]) == ["CH", "DE"]
    assert restricted.sel(set_storage_technologies="tank", set_nodes="DE") == 8.0


def test_restrict_keeps_dimensions_the_caller_has_no_subset_for():
    view = ModelView(
        _constructor(parameters={"lifetime": _lifetime()}),
        _component(("set_nodes",)),
    )

    restricted = view.param("lifetime", restrict=True)

    assert restricted.dims == ("set_technologies", "set_nodes")
    assert restricted.sizes == {"set_technologies": 3, "set_nodes": 2}


def test_restrict_rejects_ambiguous_subsets():
    view = ModelView(
        _constructor(parameters={"lifetime": _lifetime()}),
        _component(("set_storage_technologies", "set_cold_storages")),
    )

    with pytest.raises(ValueError, match="ambiguous for dimension 'set_technologies'"):
        view.param("lifetime", restrict=True)


def test_restrict_needs_the_calling_component():
    view = ModelView(_constructor(parameters={"lifetime": _lifetime()}))

    with pytest.raises(ValueError, match="needs the calling component"):
        view.param("lifetime", restrict=True)


# Protocol and dispatch -------------------------------------------------------


def test_model_view_satisfies_the_protocol():
    assert isinstance(ModelView(_constructor()), ModelViewProtocol)


def test_call_hook_passes_a_view_to_define():
    constructor = _constructor()
    with_define = _component(())
    with_define.define = staticmethod(lambda m: m)

    view = call_hook(with_define, constructor)

    assert isinstance(view, ModelView)
    assert view.component is with_define
    assert view.model_constructor is constructor


# Code reads and formulation ----------------------------------------------------


def _formulated(formulation):
    return SimpleNamespace(__name__="_Formulated", formulation=formulation)


def test_check_reads_accepts_matching_reads_in_any_form():
    component = _formulated(r"\sym{storage_level} \le \sym[h,n,y]{capacity}")

    check_reads(component, ["capacity", _spec("storage_level")])


def test_check_reads_reports_both_directions():
    component = _formulated(r"\sym{storage_level} \le \sym{capacity}")

    with pytest.raises(ValueError, match="code and formulation differ") as error:
        check_reads(component, ["storage_level", "efficiency"])

    message = str(error.value)
    assert "not in the formulation: ['efficiency']" in message
    assert "in the formulation but not read: ['capacity']" in message


def test_call_hook_checks_the_reads_of_define():
    caller = type(
        "_Checked",
        (GenericConstraint,),
        {
            "name": "constraint_checked",
            "doc": "Checked.",
            "indices": (),
            "formulation": r"\sym{capacity} \le 1",
            "define": staticmethod(lambda m: m.param("cost")),
        },
    )
    constructor = _constructor(parameters={"cost": xr.DataArray(1.0)})

    with pytest.raises(ValueError, match=r"not in the formulation: \['cost'\]"):
        call_hook(caller, constructor)
