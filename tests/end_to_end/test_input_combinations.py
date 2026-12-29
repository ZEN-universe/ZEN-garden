"""Combinations of input data that the fixtures of ``run_test.py`` do not cover.

Every test changes a few files in a temporary copy of the fixture ``test_3i``.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from zen_garden import Results, run

FIXTURES = Path(__file__).parent / "fixtures"
YEARS = [2023, 2024, 2025]
BOILER = "set_conversion_technologies/natural_gas_boiler"
STORAGE = "set_storage_technologies/natural_gas_storage"
PIPELINE = "set_transport_technologies/natural_gas_pipeline"


@pytest.fixture
def dataset(tmp_path) -> Path:
    """Return a copy of ``test_3i`` without its year-specific file."""
    path = tmp_path / "test_3i"
    shutil.copytree(FIXTURES / "test_3i", path)
    (path / "set_carriers/natural_gas/availability_import_2024.csv").unlink()
    return path


def _update_yaml(path: Path, changes: dict) -> None:
    content = yaml.safe_load(path.read_text())
    for name, value in changes.items():
        if isinstance(content[name], dict):
            content[name]["default_value"] = value
        else:
            content[name] = value
    path.write_text(yaml.safe_dump(content))


def _run(dataset: Path) -> Results:
    outputs = dataset.parent / "outputs"
    run(
        config=FIXTURES / "config.yaml",
        dataset=dataset,
        folder_output=outputs,
    )
    return Results(outputs / dataset.name)


@pytest.mark.parametrize("year", YEARS)
def test_yearly_variation_with_year_specific_time_series(dataset, year):
    """A year-specific file must not change how other series vary by year.

    The year-specific import availability equals the regular one, so only the
    yearly variation changes the demand.
    """
    natural_gas = dataset / "set_carriers/natural_gas"
    shutil.copy(
        natural_gas / "availability_import.csv",
        natural_gas / f"availability_import_{year}.csv",
    )
    variation = pd.DataFrame(1.0, index=pd.Index(YEARS, name="year"), columns=["CH"])
    variation["DE"] = 1.0
    variation.loc[year] = [1.2, 1.1]
    variation.to_csv(dataset / "set_carriers/heat/demand_yearly_variation.csv")

    demand = _run(dataset).get_total("demand").loc["heat"]

    hourly_demand = pd.read_csv(dataset / "set_carriers/heat/demand.csv").iloc[:30]
    for node in ["CH", "DE"]:
        expected = hourly_demand[node].sum() * variation[node]
        np.testing.assert_allclose(demand.loc[node, YEARS], expected, rtol=1e-6)


@pytest.mark.parametrize("optimized_years", [1, 3])
@pytest.mark.parametrize(
    "delayed", [[STORAGE], [BOILER, STORAGE, PIPELINE]], ids=["storage", "all"]
)
def test_construction_time(dataset, delayed, optimized_years):
    """Capacity is added one year after the investment, for all technologies.

    The existing capacity covers the first year; the demand then grows.
    """
    technologies = dataset / "set_technologies"
    for technology in delayed:
        _update_yaml(
            technologies / technology / "attributes.yaml", {"construction_time": 1.0}
        )
    _update_yaml(
        technologies / STORAGE / "attributes.yaml",
        {"capacity_addition_max": 500.0, "capacity_addition_max_energy": 2000.0},
    )
    _update_yaml(dataset / "system.yaml", {"optimized_years": optimized_years})
    for technology, suffix, capacities in [
        (BOILER, "", {"DE": 200, "CH": 35}),
        (STORAGE, "", {"DE": 220, "CH": 40}),
        (STORAGE, "_energy", {"DE": 560, "CH": 110}),
    ]:
        name = f"capacity_existing{suffix}"
        rows = [(node, 2015, value) for node, value in capacities.items()]
        pd.DataFrame(rows, columns=["node", "year_construction", name]).to_csv(
            technologies / technology / f"{name}.csv", index=False
        )
    (dataset / "set_carriers/heat/demand_yearly_variation.csv").write_text(
        "year,CH,DE\n2023,1,1\n2024,1.1,1.1\n2025,1.2,1.2\n"
    )

    results = _run(dataset)

    addition = results.get_total("capacity_addition")
    investment = results.get_total("capacity_investment")
    for technology in delayed:
        name = technology.split("/")[1]
        added = addition.loc[name].to_numpy()
        invested = investment.loc[name].to_numpy()
        np.testing.assert_allclose(added[:, 0], 0, atol=1e-6)
        np.testing.assert_allclose(added[:, 1:], invested[:, :-1], atol=1e-6)
        # nothing can be finished within the horizon if ordered in the last year
        np.testing.assert_allclose(invested[:, -1], 0, atol=1e-6)
    if optimized_years > 1:
        energy = addition.loc["natural_gas_storage", "energy"]
        assert (energy.sum() > 1).tolist() == [False, True, True]
