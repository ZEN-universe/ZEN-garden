"""Exact fingerprints of the constructed LP models of the end-to-end tests.

The end-to-end tests compare a few selected variable values. Refactorings of the
model construction must keep the *whole* LP identical, so this module records,
for every model built during a test run:

* every variable: index set, bounds and type,
* every constraint row: coordinates, sign, right-hand side and the terms with the
  variables identified by name and coordinates (not by linopy label),
* the objective terms and constant,
* the relations applied to every parameter and variable,
* the objective value after solving.

Usage (PowerShell)::

    # record a reference (on the unchanged branch)
    $env:ZEN_FINGERPRINT_DIR = "<dir>/reference"; pytest tests/end_to_end
    # record the candidate and compare
    $env:ZEN_FINGERPRINT_DIR = "<dir>/candidate"; pytest tests/end_to_end
    python tests/end_to_end/fingerprint.py <dir>/reference <dir>/candidate

Recording is switched on by ``tests/end_to_end/conftest.py`` only when
``ZEN_FINGERPRINT_DIR`` is set, so normal test runs are not affected.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ENV_VAR = "ZEN_FINGERPRINT_DIR"
_counters: Counter[str] = Counter()


def _number(value: float) -> str:
    """Return a stable text form of a float (12 significant digits)."""
    value = float(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == 0:
        return "0"
    return f"{value:.12g}"


def _coordinate_tuples(data_array) -> list[tuple]:
    """Return the coordinate tuple of every entry of a DataArray (C order)."""
    if not data_array.dims:
        return [()]
    index = data_array.to_series().index
    if data_array.ndim == 1:
        return [(str(value),) for value in index]
    return [tuple(str(value) for value in entry) for entry in index]


def _variable_keys(lp_model) -> dict[int, str]:
    """Map every active variable label to ``name[coord,...]``."""
    keys: dict[int, str] = {}
    for name in lp_model.variables:
        labels = lp_model.variables[name].labels
        flat = np.asarray(labels.values).ravel()
        for label, coords in zip(flat, _coordinate_tuples(labels), strict=True):
            if label != -1:
                keys[int(label)] = f"{name}[{','.join(coords)}]"
    return keys


def _terms(coeffs: np.ndarray, variables: np.ndarray, keys: dict[int, str]) -> str:
    """Return the canonical text of a sum of terms (merged, sorted, no zeros)."""
    merged: dict[str, float] = defaultdict(float)
    for coeff, var in zip(coeffs, variables, strict=True):
        if var == -1 or not np.isfinite(coeff):
            continue
        merged[keys[int(var)]] += float(coeff)
    return " ".join(
        f"{_number(coeff)}*{key}"
        for key, coeff in sorted(merged.items())
        if abs(coeff) > 1e-14
    )


def _constraint_rows(constraint, keys: dict[int, str]) -> list[str]:
    """Return one canonical text line per active row of a linopy constraint."""
    labels = constraint.labels
    dims = list(labels.dims)
    coeffs = constraint.coeffs.transpose(*dims, "_term").values
    variables = constraint.vars.transpose(*dims, "_term").values
    n_terms = coeffs.shape[-1] if coeffs.ndim else 0
    coeffs = coeffs.reshape(-1, n_terms)
    variables = variables.reshape(-1, n_terms)
    sign = np.broadcast_to(constraint.sign.values, labels.shape).ravel()
    rhs = np.broadcast_to(constraint.rhs.transpose(*dims).values, labels.shape).ravel()
    rows = []
    for position, (label, coords) in enumerate(
        zip(np.asarray(labels.values).ravel(), _coordinate_tuples(labels), strict=True)
    ):
        if label == -1:
            continue
        lhs = _terms(coeffs[position], variables[position], keys)
        rows.append(
            f"[{','.join(coords)}] {lhs} {sign[position]} {_number(rhs[position])}"
        )
    return sorted(rows)


def _variable_entries(variable) -> list[str]:
    """Return one canonical text line per active entry of a linopy variable."""
    labels = variable.labels
    shape = labels.shape
    lower = np.broadcast_to(variable.lower.transpose(*labels.dims).values, shape)
    upper = np.broadcast_to(variable.upper.transpose(*labels.dims).values, shape)
    entries = []
    for position, (label, coords) in enumerate(
        zip(np.asarray(labels.values).ravel(), _coordinate_tuples(labels), strict=True)
    ):
        if label == -1:
            continue
        entries.append(
            f"[{','.join(coords)}] "
            f"{_number(lower.ravel()[position])} {_number(upper.ravel()[position])}"
        )
    return sorted(entries)


def model_fingerprint(optimization_model) -> dict[str, Any]:
    """Return the fingerprint of a constructed (not yet scaled) optimization model."""
    lp_model = optimization_model.lp_model
    keys = _variable_keys(lp_model)
    variables = {}
    for name in lp_model.variables:
        variable = lp_model.variables[name]
        kind = (
            "binary"
            if variable.attrs.get("binary")
            else "integer"
            if variable.attrs.get("integer")
            else "continuous"
        )
        variables[name] = {"type": kind, "entries": _variable_entries(variable)}
    constraints = {
        name: _constraint_rows(lp_model.constraints[name], keys)
        for name in lp_model.constraints
    }
    objective = lp_model.objective.expression
    objective_terms = _terms(
        np.asarray(objective.coeffs.values).ravel(),
        np.asarray(objective.vars.values).ravel(),
        keys,
    )
    applied = {}
    for kind in ("parameters", "variables"):
        registry = getattr(optimization_model, kind)
        for name, relations in getattr(registry, "applied_relations", {}).items():
            applied[f"{kind}:{name}"] = sorted(relations)
    return {
        "sense": str(lp_model.objective.sense),
        "objective_terms": objective_terms,
        "objective_constant": _number(optimization_model.objective_constant),
        "variables": variables,
        "constraints": constraints,
        "applied_relations": applied,
    }


def _current_test() -> str:
    """Return a file-name friendly id of the running pytest test."""
    current = os.environ.get("PYTEST_CURRENT_TEST", "no_test")
    test = current.split(" ")[0].split("::")[-1]
    return re.sub(r"[^A-Za-z0-9_.-]", "_", test)


def record(kind: str, data: dict[str, Any]) -> None:
    """Write one fingerprint file for the running test into ``ZEN_FINGERPRINT_DIR``."""
    directory = os.environ.get(ENV_VAR)
    if not directory:
        return
    test = _current_test()
    _counters[f"{test}:{kind}"] += 1
    path = Path(directory) / f"{test}__{kind}_{_counters[f'{test}:{kind}']:02d}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as file:
        json.dump(data, file, indent=0, sort_keys=True)


def _load(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _compare_lists(label: str, old: list[str], new: list[str], report: list[str]):
    if old == new:
        return
    old_set, new_set = set(old), set(new)
    removed = sorted(old_set - new_set)
    added = sorted(new_set - old_set)
    report.append(
        f"  {label}: {len(old)} -> {len(new)} entries, "
        f"{len(removed)} removed, {len(added)} added"
    )
    for line in removed[:3]:
        report.append(f"    - {line[:300]}")
    for line in added[:3]:
        report.append(f"    + {line[:300]}")


def _compare_objective(old: dict, new: dict, report: list[str]) -> None:
    old_value, new_value = old.get("value"), new.get("value")
    if old_value is None or new_value is None:
        if old_value != new_value:
            report.append(f"  objective value: {old_value} -> {new_value}")
        return
    if not math.isclose(old_value, new_value, rel_tol=1e-9, abs_tol=1e-9):
        report.append(f"  objective value: {old_value!r} -> {new_value!r}")


def _compare_models(old: dict, new: dict, report: list[str]) -> None:
    for key in ("sense", "objective_terms", "objective_constant"):
        if old[key] != new[key]:
            report.append(f"  {key} differs")
    for kind in ("variables", "constraints"):
        for name in sorted(set(old[kind]) | set(new[kind])):
            if name not in new[kind]:
                report.append(f"  {kind[:-1]} {name} missing")
                continue
            if name not in old[kind]:
                report.append(f"  {kind[:-1]} {name} new")
                continue
            old_item, new_item = old[kind][name], new[kind][name]
            if kind == "variables":
                if old_item["type"] != new_item["type"]:
                    report.append(f"  variable {name}: type differs")
                old_item, new_item = old_item["entries"], new_item["entries"]
            _compare_lists(f"{kind[:-1]} {name}", old_item, new_item, report)
    for name in sorted(set(old["applied_relations"]) | set(new["applied_relations"])):
        if old["applied_relations"].get(name) != new["applied_relations"].get(name):
            report.append(
                f"  applied relations {name}: "
                f"{old['applied_relations'].get(name)} -> "
                f"{new['applied_relations'].get(name)}"
            )


def compare(reference: Path, candidate: Path) -> list[str]:
    """Return a human-readable list of differences (empty when identical)."""
    report: list[str] = []
    old_files = {path.name: path for path in reference.glob("*.json.gz")}
    new_files = {path.name: path for path in candidate.glob("*.json.gz")}
    if not old_files:
        return [f"No fingerprints found in {reference}"]
    for name in sorted(set(old_files) | set(new_files)):
        if name not in new_files:
            report.append(f"{name}: missing in candidate")
            continue
        if name not in old_files:
            report.append(f"{name}: new in candidate")
            continue
        file_report: list[str] = []
        old, new = _load(old_files[name]), _load(new_files[name])
        if "__objective_" in name:
            _compare_objective(old, new, file_report)
        else:
            _compare_models(old, new, file_report)
        if file_report:
            report.append(f"{name}:")
            report.extend(file_report)
    return report


def main(argv: list[str]) -> int:
    """Compare two fingerprint directories; exit code 1 when they differ."""
    if len(argv) != 2:
        print("usage: python fingerprint.py <reference_dir> <candidate_dir>")
        return 2
    report = compare(Path(argv[0]), Path(argv[1]))
    if report:
        print("\n".join(report))
        return 1
    count = len(list(Path(argv[0]).glob("*.json.gz")))
    print(f"identical ({count} fingerprints)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
