"""Run a model with a plugin that extends the model schema (issue #1333)."""

import shutil
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
import yaml

from zen_garden import EventPublisher, run
from zen_garden.plugin_system.loader import ENTRY_POINT_GROUP

PLUGIN_MODULE = "tests.unit_tests.plugins.fixtures.schema_plugin.plugin"
DATASET = Path(__file__).parents[2] / "end_to_end" / "fixtures" / "test_1a"
TECHNOLOGY_VALUES = {
    "natural_gas_boiler": 1.0,
    "natural_gas_storage": 2.0,
    "natural_gas_pipeline": 3.0,
}
NODE_VALUE = 4.0


@pytest.fixture(autouse=True)
def _plugin(monkeypatch):
    """Install the plugin and import it anew, so that it registers itself."""
    monkeypatch.delitem(sys.modules, PLUGIN_MODULE, raising=False)
    entry_point = EntryPoint("schema_plugin", PLUGIN_MODULE, ENTRY_POINT_GROUP)
    monkeypatch.setattr(
        "zen_garden.plugin_system.loader.entry_points", lambda *, group: [entry_point]
    )
    EventPublisher.deregister_all()
    yield
    EventPublisher.deregister_all()


def _add_attribute(folder: Path, name: str, value: float) -> None:
    path = folder / "attributes.yaml"
    attributes = yaml.safe_load(path.read_text())
    attributes[name] = {"default_value": value, "unit": "1"}
    path.write_text(yaml.safe_dump(attributes))


@pytest.fixture
def run_model(tmp_path):
    """Return a function that solves the test model with the given plugins."""
    dataset = tmp_path / "dataset"
    shutil.copytree(DATASET, dataset)
    for technology, value in TECHNOLOGY_VALUES.items():
        (folder,) = (dataset / "set_technologies").glob(f"*/{technology}")
        _add_attribute(folder, "plugin_technology_parameter", value)
    _add_attribute(dataset / "energy_system", "plugin_node_parameter", NODE_VALUE)

    def _run(plugins: dict):
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump({"plugins": plugins}))
        workflow = run(config=config, dataset=dataset, folder_output=tmp_path / "out")
        return workflow.service_container.get("optimization_model")

    return _run


def test_plugin_components_are_loaded_built_and_solved(run_model):
    model = run_model({"schema_plugin": {}})

    # A parameter added for SetTechnologies is read for every technology type.
    technology_parameter = model.parameters["plugin_technology_parameter"]
    assert technology_parameter.to_series().to_dict() == TECHNOLOGY_VALUES
    node_parameter = model.parameters["plugin_node_parameter"]
    assert node_parameter.to_series().to_dict() == {
        "CH": NODE_VALUE,
        "DE": NODE_VALUE,
    }
    assert list(model.sets["set_plugin"]) == ["a", "b"]
    solution = model.lp_model.solution["plugin_variable"].to_series().to_dict()
    assert solution == pytest.approx(TECHNOLOGY_VALUES)


def test_plugin_only_affects_the_runs_that_use_it(run_model):
    """The same process runs with the plugin twice, without it, and with it again."""
    for plugins in ({"schema_plugin": {}}, {"schema_plugin": {}}, {}):
        model = run_model(plugins)
        assert ("plugin_variable" in model.lp_model.variables) == bool(plugins)

    model = run_model({"schema_plugin": {}})
    assert "plugin_variable" in model.lp_model.variables
