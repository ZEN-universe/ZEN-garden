"""Tests for building components on first use (zen_garden.model.lazy_build)."""

import pytest

from zen_garden.model.component_types.expression import GenericExpression
from zen_garden.model.component_types.mask import GenericMask
from zen_garden.model.component_types.parameter import (
    DerivedParameter,
    InputParameter,
)
from zen_garden.model.lazy_build import LazyBuilder


def _recording_builder(reads: dict[str, list[str]]):
    """Return a builder and the build log for components that read each other."""
    builder = LazyBuilder()
    log: list[str] = []

    def build(name):
        def run():
            for other in reads.get(name, []):
                builder.require("expression", other)
            log.append(name)

        return run

    for name in reads:
        builder.declare("expression", name, build(name))
    return builder, log


def test_components_are_built_after_what_they_read_in_any_declared_order():
    reads = {"total": ["a", "b"], "a": ["b"], "b": []}
    builder, log = _recording_builder(reads)
    builder.require_all("expression")
    assert log == ["b", "a", "total"]


def test_each_component_is_built_once():
    reads = {"x": ["shared"], "y": ["shared"], "shared": []}
    builder, log = _recording_builder(reads)
    builder.require_all("expression")
    assert log.count("shared") == 1
    assert sorted(log) == ["shared", "x", "y"]


def test_cycle_is_reported_with_its_path():
    reads = {"a": ["b"], "b": ["c"], "c": ["a"]}
    builder, _ = _recording_builder(reads)
    with pytest.raises(ValueError, match="Cyclic expression reads: a -> b -> c -> a"):
        builder.require_all("expression")


def test_undeclared_component_uses_the_fallback_build():
    builder = LazyBuilder()
    log = []
    builder.require("mask", "helper", lambda: log.append("helper"))
    builder.require("mask", "helper", lambda: log.append("again"))
    assert log == ["helper"]


def test_undeclared_component_without_fallback_is_left_to_the_registry():
    builder = LazyBuilder()
    builder.require("parameter", "unknown")  # the registry lookup reports it


def test_declaring_a_name_twice_is_rejected():
    builder = LazyBuilder()
    builder.declare("mask", "m", lambda: None)
    with pytest.raises(ValueError, match="Multiple mask specifications define 'm'"):
        builder.declare("mask", "m", lambda: None)


def test_kinds_are_separate():
    builder = LazyBuilder()
    log = []
    builder.declare("parameter", "x", lambda: log.append("parameter"))
    builder.declare("expression", "x", lambda: log.append("expression"))
    builder.require_all("parameter")
    assert log == ["parameter"]


def test_reset_forgets_built_components():
    builder = LazyBuilder()
    log = []
    builder.declare("mask", "m", lambda: log.append("m"))
    builder.require_all("mask")
    builder.reset()
    builder.declare("mask", "m", lambda: log.append("m"))
    builder.require_all("mask")
    assert log == ["m", "m"]


def test_failed_build_can_be_retried_and_does_not_leave_a_false_cycle():
    builder = LazyBuilder()
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("boom")

    builder.declare("expression", "e", flaky)
    with pytest.raises(RuntimeError):
        builder.require("expression", "e")
    builder.require("expression", "e")
    assert len(attempts) == 2


@pytest.mark.parametrize("base", [GenericExpression, GenericMask, DerivedParameter])
def test_components_read_through_m_must_not_declare_dependencies(base):
    with pytest.raises(TypeError, match="must not declare 'dependencies'"):
        type(
            "WithDependencies",
            (base,),
            {"name": "with_dependencies", "doc": "x", "dependencies": ()},
        )


def test_input_parameter_dependencies_must_be_input_parameters():
    class Loaded(InputParameter):
        name = "loaded"
        symbol = "l"
        indices = ()
        doc = "Loaded first."
        unit_category = {}

    class Dependent(InputParameter):
        name = "dependent"
        symbol = "d"
        indices = ()
        doc = "Read after loaded."
        unit_category = {}
        dependencies = (Loaded,)

    assert Dependent.dependencies == (Loaded,)

    with pytest.raises(TypeError, match="dependencies must contain"):

        class Invalid(InputParameter):
            name = "invalid"
            symbol = "v"
            indices = ()
            doc = "Depends on a non-parameter."
            unit_category = {}
            dependencies = (int,)
