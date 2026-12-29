import os
import warnings
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from zen_garden import Results, compare_configs, compare_model_values, run

# fixtures
##########


@pytest.fixture
def folder_path():
    """
    :return: Returns the path containing the end-to-end test fixtures.
    """
    return os.path.join(os.path.dirname(__file__), "fixtures")


# helper functions
##################


def compare_variables_results(test_model: str, results: Results, folder_path: str):
    """
    Compares the variables of a Results object from the test run to precomputed
    values.

    Args:
        test_model: The model to test (name of the data set)
        results: The Results object
        folder_path: The path to the folder containing the file with the
            correct variables
    """
    # import json file containing selected variable values of test model
    # collection
    with open(os.path.join(os.path.dirname(folder_path), "test_variables.yaml")) as f:
        test_variables = yaml.safe_load(f)
    # dictionary to store variable names, indices, values and test values of
    # variables which don't match the test values
    failed_variables: defaultdict[str, dict[Any, Any]] = defaultdict(dict)
    compare_counter = 0
    # iterate through dataframe rows
    if test_model in test_variables:
        for s in test_variables[test_model]:
            if s in results.scenarios:
                scenario = results.scenarios[s]
                test_values = test_variables[test_model][s]
                for c in test_values:
                    if c in scenario.components:
                        values = results.get_unprocessed_result(c, scenario_name=s)
                        assert isinstance(values, pd.Series)
                        for test_value in test_values[c]:
                            if isinstance(test_value["index"], list):
                                if len(test_value["index"]) == 1:
                                    test_index = test_value["index"][0]
                                else:
                                    test_index = tuple(test_value["index"])
                            else:
                                test_index = test_value["index"]
                            if test_index in values.index:
                                if not np.isclose(
                                    values[test_index], test_value["value"], rtol=1e-3
                                ):
                                    failed_variables[c][test_index] = {
                                        "computed_values": values[test_index],
                                        "test_value": test_value["value"],
                                    }
                                compare_counter += 1
                            else:
                                print(
                                    f"Index {test_value['index']} not found in "
                                    f"results for component {c}"
                                )
                    else:
                        print(f"Component {c} not found in results")
            else:
                print(f"Scenario {s} not found in results")
    # create the string of all failed variables
    assertion_string = ""
    for failed_var, failed_value in failed_variables.items():
        assertion_string += f"\n{failed_var}: {failed_value}"

    assert (
        len(failed_variables) == 0
    ), f"The variables {assertion_string} don't match their test values"
    if compare_counter == 0:
        warnings.warn(
            UserWarning(
                f"No variables have been compared in {test_model}. If not "
                f"intended, check the test_variables.yaml file."
            ),
            stacklevel=2,
        )


def check_get_total_get_full_ts(
    results: Results,
    specific_scenario=False,
    year=None,
    discount_to_first_step=True,
    get_doc=False,
):
    """
    Tests the functionality of the Results methods get_total() and get_full_ts().

    Args:
        get_doc:
        discount_to_first_step: Apply annuity to first year of interval or
            entire interval
        year: Specific year
        specific_scenario: Specific scenario
        results: Results instance of testcase function has been called from
    """
    test_variables = ["demand", "capacity", "storage_level", "capacity_limit"]
    scenario = None
    if specific_scenario:
        scenario = next(iter(results.scenarios.keys()))
    for test_variable in test_variables:
        results.get_total(test_variable, scenario_name=scenario, year=year)
        if test_variable != "capacity_limit":
            results.get_full_ts(
                test_variable,
                scenario_name=scenario,
                year=year,
                discount_to_first_step=discount_to_first_step,
            )
    if get_doc:
        results.get_doc(test_variables[0])


def check_comparison_functions(results: list[Results], scenarios: list[str]):
    """
    Tests the functionality of the Results comparison functions.

    Args:
        results: List of Results instances
        scenarios: List of scenario names
    """
    _cc = compare_configs(results, scenarios)
    _cp = compare_model_values(results, component_type="parameter", scenarios=scenarios)
    _cv = compare_model_values(
        results, component_type="variable", scenarios=scenarios, compare_total=False
    )


def check_sectoral_costs_emissions(
    results: Results,
    scenario_name: str | None = None,
    spatially_resolved: bool = False,
):
    """
    Tests the functionality of the Results methods get_sectoral_costs() and
    get_sectoral_emissions().

    Args:
        results: Results instance of testcase function has been called from
        scenario_name: Name of the scenario to test
        spatially_resolved: Whether to return spatially resolved data
    """
    costs, direct_costs = results.get_sectoral_costs(
        scenario_name=scenario_name,
        spatially_resolved=spatially_resolved,
        overwrite=True,
    )
    emissions, direct_emissions = results.get_sectoral_emissions(
        scenario_name=scenario_name,
        spatially_resolved=spatially_resolved,
        overwrite=True,
    )
    if "cost_total" in results.get_component_names():
        total_costs = results.get_total("cost_total", scenario_name=scenario_name)
        assert np.isclose(
            total_costs, costs.sum(), rtol=1e-3
        ).all(), "Total costs do not match the sum of sectoral costs"
    if "carbon_emissions_annual" in results.get_component_names():
        total_emissions = results.get_total(
            "carbon_emissions_annual", scenario_name=scenario_name
        )
        assert np.isclose(
            total_emissions, emissions.sum(), rtol=1e-3
        ).all(), "Total emissions do not match the sum of sectoral emissions"


# All the tests
###############
def test_1a(folder_path):
    # add duals for this test

    # test also whether config and dataset can take just file name in cwd
    cwd = os.getcwd()
    os.chdir(folder_path)

    # run the test
    data_set_name = "test_1a"
    run(
        config=os.path.join("config_duals.yaml"),
        dataset=os.path.join(data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)
    # test sectoral costs and emissions
    check_sectoral_costs_emissions(res, spatially_resolved=True)
    os.chdir(cwd)


def test_1b(folder_path):
    # run the test
    data_set_name = "test_1b"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1c(folder_path):
    # run the test
    data_set_name = "test_1c"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1d(folder_path):
    # run the test
    data_set_name = "test_1d"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1e(folder_path):
    # run the test
    data_set_name = "test_1e"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1f(folder_path):
    # run the test
    data_set_name = "test_1f"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1g(folder_path):
    # run the test
    data_set_name = "test_1g"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1h(folder_path):
    # run the test
    data_set_name = "test_1h"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1i(folder_path):
    # run the test
    data_set_name = "test_1i"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_1j(folder_path):
    # run the test
    data_set_name = "test_1j"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test sectoral costs and emissions
    check_sectoral_costs_emissions(res, spatially_resolved=True)


def test_2a(folder_path):
    # run the test
    data_set_name = "test_2a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_2b(folder_path):
    # run the test
    data_set_name = "test_2b"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_3a(folder_path):
    # run the test
    data_set_name = "test_3a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_3b(folder_path):
    # run the test
    data_set_name = "test_3b"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_3c(folder_path):
    # run the test
    data_set_name = "test_3c"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res, year=2022)


def test_3d(folder_path):
    # run the test
    data_set_name = "test_3d"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # compare the variables of the optimization setup ## disabled for myopic
    # foresight tests!
    # compare_variables(data_set_name, optimization_setup, folder_path)
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res, discount_to_first_step=False)


def test_3e(folder_path):
    # run the test
    data_set_name = "test_3e"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # compare the variables of the optimization setup ## disabled for myopic
    # foresight tests!
    # compare_variables(data_set_name, optimization_setup, folder_path)
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_3f(folder_path):
    # run the test
    data_set_name = "test_3f"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # compare the variables of the optimization setup ## disabled for myopic
    # foresight tests!
    # compare_variables(data_set_name, optimization_setup, folder_path)
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_3g(folder_path):
    # run the test
    data_set_name = "test_3g"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_3h(folder_path):
    # run the test
    data_set_name = "test_3h"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_3i(folder_path):
    # run the test
    data_set_name = "test_3i"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_3j(folder_path):
    # run the test
    data_set_name = "test_3j"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)

    # The values in test_variables.yaml only cover the first horizon step. These
    # results depend on what the previous steps pass on: the capacity they built, the
    # boilers they ordered (one year of construction), the remaining lifetimes (50 GW
    # of boilers expire after 2023), the capital costs and the carbon emissions.
    capacity = res.get_total("capacity").loc[:, [2024, 2025]]
    expected_capacity = {
        ("natural_gas_boiler", "power", "CH"): [35, 40.827696],
        ("natural_gas_boiler", "power", "DE"): [212.0206, 231.2952],
        ("natural_gas_storage", "power", "DE"): [233.22266, 254.42472],
        ("natural_gas_storage", "energy", "DE"): [596.785663, 651.051623],
    }
    for index, expected in expected_capacity.items():
        np.testing.assert_allclose(capacity.loc[index], expected, rtol=1e-3)
    capacity_addition = res.get_total("capacity_addition").loc[:, [2024, 2025]]
    expected_capacity_addition = {
        ("natural_gas_boiler", "power", "CH"): [0, 5.827696],
        ("natural_gas_boiler", "power", "DE"): [62.0206, 19.2746],
        ("natural_gas_storage", "power", "DE"): [21.20206, 21.20206],
        ("natural_gas_storage", "energy", "DE"): [54.242644, 54.265959],
    }
    for index, expected in expected_capacity_addition.items():
        np.testing.assert_allclose(
            capacity_addition.loc[index], expected, rtol=1e-3, atol=1e-6
        )
    np.testing.assert_allclose(
        res.get_total("carbon_emissions_cumulative").loc[[2024, 2025]],
        [2.366148, 3.728236],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        res.get_total("carbon_emissions_budget_overshoot").loc[[2024, 2025]],
        [0, 1.228236],
        rtol=1e-3,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res.get_total("cost_capex_yearly_total").loc[[2024, 2025]],
        [78.395042, 86.417034],
        rtol=1e-3,
    )


def test_4a(folder_path):
    # run the test
    data_set_name = "test_4a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)
    # test comparison functions
    res_0 = res
    res_1 = res
    scen_0 = list(res_0.scenarios.keys())[0]
    scen_1 = list(res_0.scenarios.keys())[1]
    check_comparison_functions([res_0, res_1], [scen_0, scen_1])


def test_4b(folder_path):
    # run the test
    data_set_name = "test_4b"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res, specific_scenario=True)


def test_4c(folder_path):
    # run the test
    data_set_name = "test_4c"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_4d(folder_path):
    # run the test
    data_set_name = "test_4d"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_5a(folder_path):
    # run the test
    data_set_name = "test_5a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_5b(folder_path):
    # run the test
    data_set_name = "test_5b"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_5c(folder_path):
    # run the test
    data_set_name = "test_5c"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_5d(folder_path):
    # run the test
    data_set_name = "test_5d"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_6a(folder_path):
    # run the test
    data_set_name = "test_6a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    # test functions get_total() and get_full_ts()
    check_get_total_get_full_ts(res)


def test_7a(folder_path):
    # run the test
    data_set_name = "test_7a"
    run(
        config=os.path.join(folder_path, "config_objective.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )

    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    assert str(res.get_unit("objective")) == "Mton"


def test_8a(folder_path):
    # run the test
    data_set_name = "test_8a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)
    check_get_total_get_full_ts(res)


def test_9a(folder_path):
    # run the test
    data_set_name = "test_9a"
    with pytest.raises(
        AssertionError,
        match="The attribute units defined in the energy_system are not consistent!",
    ):
        run(
            config=os.path.join(folder_path, "config.yaml"),
            dataset=os.path.join(folder_path, data_set_name),
            folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
        )


def test_10a(folder_path):
    # run the test
    data_set_name = "test_10a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


def test_11a(folder_path):
    # run the test
    data_set_name = "test_11a"
    run(
        config=os.path.join(folder_path, "config.yaml"),
        dataset=os.path.join(folder_path, data_set_name),
        folder_output=os.path.join(os.path.dirname(folder_path), "outputs"),
    )
    # read the results and check again
    res = Results(os.path.join(os.path.dirname(folder_path), "outputs", data_set_name))
    compare_variables_results(data_set_name, res, folder_path)


if __name__ == "__main__":
    import argparse

    available_tests = {
        name: func
        for name, func in globals().items()
        if name.startswith("test_") and callable(func)
    }
    parser = argparse.ArgumentParser(description="Run end-to-end test(s) by hand.")
    parser.add_argument(
        "tests",
        nargs="*",
        help="Test(s) to run, e.g. '4a' or 'test_4a'. Use --all to run all tests.",
    )
    parser.add_argument("--all", action="store_true", help="Run all tests.")
    parser.add_argument(
        "--list", action="store_true", help="List the available tests and exit."
    )
    args = parser.parse_args()

    if args.list:
        print("\n".join(available_tests))
        parser.exit()
    if args.all:
        selected_tests = list(available_tests)
    elif args.tests:
        selected_tests = [
            t if t.startswith("test_") else f"test_{t}" for t in args.tests
        ]
        unknown_tests = [t for t in selected_tests if t not in available_tests]
        if unknown_tests:
            parser.error(
                f"Unknown test(s): {', '.join(unknown_tests)}. "
                f"Use --list to see the available tests."
            )
    else:
        parser.error("Specify at least one test or use --all.")

    testcase_folder = os.path.join(os.path.dirname(__file__), "fixtures")
    for test_name in selected_tests:
        print(f"Running {test_name}")
        available_tests[test_name](testcase_folder)
