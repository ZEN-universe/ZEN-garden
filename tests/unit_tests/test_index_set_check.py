"""Tests for the empty-set check that decides whether a component is built."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import xarray as xr

from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.component_types.expression import GenericExpression
from zen_garden.model.component_types.set import GenericDomainSet
from zen_garden.model.registries.expression import ExpressionRegistry
from zen_garden.model.registries.set import DomainSet
from zen_garden.model.registries.set_registry import SetRegistry


class _SetDeclaredButNotBuilt(GenericDomainSet):
    name = "set_test_declared_not_built"
    index_symbol = "d"
    set_symbol = r"\mathcal{D}"
    doc = "Declared, but not built in the test model."

    @classmethod
    def get_data(cls, model_constructor):
        return ["x"]


class _ExpressionOverEmptySet(GenericExpression):
    name = "test_expression_over_empty_set"
    doc = "Expression over an empty set."
    indices = ("set_test_empty",)
    unit_category = {}
    symbol = "X^{empty}"
    formulation = "0"

    @staticmethod
    def define(m):
        raise AssertionError("must not be called for an empty set")


class _ExpressionSwitchedOff(GenericExpression):
    name = "test_expression_switched_off"
    doc = "Expression switched off by should_construct."
    indices = ("set_test_full",)
    unit_category = {}
    symbol = "X^{off}"
    formulation = "0"

    @classmethod
    def should_construct(cls, model_constructor):
        return False

    @staticmethod
    def define(m):
        raise AssertionError("must not be called when switched off")


def _model_constructor():
    sets = SetRegistry(MagicMock(), MagicMock())
    sets.add_domain(DomainSet("set_test_full", ["a", "b"]))
    sets.add_domain(DomainSet("set_test_empty", []))
    expressions = ExpressionRegistry()
    return SimpleNamespace(
        optimization_model=SimpleNamespace(
            sets=sets, expressions=expressions, add_expression=expressions.add
        )
    )


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ((), None),
        (("set_test_full",), None),
        (("set_test_full", "set_test_empty"), "set_test_empty"),
        (("set_test_full", "set_time_steps_construction"), None),
        (("set_test_declared_not_built",), "set_test_declared_not_built"),
    ],
)
def test_empty_index_set(indices, expected):
    model_constructor = _model_constructor()

    assert GenericComponent._empty_index_set(model_constructor, indices) == expected
    assert GenericComponent._index_sets_have_members(model_constructor, indices) is (
        expected is None
    )


def test_unknown_index_names_raise():
    with pytest.raises(KeyError, match="Unknown index 'set_test_typo'"):
        GenericComponent._empty_index_set(_model_constructor(), ("set_test_typo",))


def test_skipped_expressions_are_declared_with_a_reason():
    model_constructor = _model_constructor()
    registry = model_constructor.optimization_model.expressions

    _ExpressionOverEmptySet.build(model_constructor)
    _ExpressionSwitchedOff.build(model_constructor)

    assert _ExpressionOverEmptySet.name in registry.specifications
    assert _ExpressionOverEmptySet.name not in registry
    assert registry.skipped == {
        _ExpressionOverEmptySet.name: "its index set 'set_test_empty' has no members",
        _ExpressionSwitchedOff.name: "should_construct() returned False",
    }


def test_scalar_expressions_are_always_built():
    class _Scalar(GenericExpression):
        name = "test_scalar_expression"
        doc = "Scalar expression."
        indices = ()
        unit_category = {}
        symbol = "X"
        formulation = "1"

        @staticmethod
        def define(m):
            return xr.DataArray(1.0)

    model_constructor = _model_constructor()
    _Scalar.build(model_constructor)

    assert float(model_constructor.optimization_model.expressions[_Scalar]) == 1.0
