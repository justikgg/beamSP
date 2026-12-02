"""Settings propagation and source-preserving Excel export."""

from copy import copy
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from test_pipeline import dynamic

from core.data.loader import load_dataset_bundle
from core.evaluation.runner import run
from core.evaluation.tuning import TuningResult
from core.excel_export import export_workbook
from core.models.parameters import (
    configured_model,
    parameter_defaults,
    validate_parameters,
)
from core.models.registry import available_models


def test_defaults_for_every_method():
    for name in available_models():
        defaults = parameter_defaults(name)
        assert validate_parameters(name, defaults) == defaults
        assert configured_model(name, defaults).name == name


@pytest.mark.parametrize(
    "name,values",
    [
        ("ridge", {"alpha": -1}),
        ("svr", {"C": float("nan")}),
        ("mlp", {"hidden": (0, 3)}),
        ("bio_de", {"mutation": (1.5, 0.5)}),
        ("bio_pso", {"w_lo": 1, "w_hi": 0.2}),
        ("bio_ga", {"elite_frac": 1}),
        ("knn", {"weights": "bad"}),
        ("gbr", {"subsample": 0}),
        ("gbr", {"subsample": 1.01}),
        ("gbr", {"min_samples_leaf": 0}),
        ("gbr", {"min_samples_leaf": 1.5}),
        ("bio_cmaes", {"sigma0": -0.1}),
        ("bio_cmaes", {"normalize_search": "yes"}),
        ("bio_cmaes", {"boundary_penalty": 1}),
        ("ridge", {"unknown": 1}),
    ],
)
def test_invalid_settings(name, values):
    with pytest.raises(ValueError):
        validate_parameters(name, values)


def test_settings_reach_each_fold_and_metadata():
    from core.evaluation import runner

    original = runner.configured_model
    calls = []

    def build(name, values, fixed):
        calls.append(dict(values))
        return original(name, values, fixed)

    with patch.object(runner, "configured_model", side_effect=build):
        result = run(
            ["ridge"],
            dataset=dynamic(),
            targets={"a": "target_a"},
            model_parameters={"ridge": {"alpha": 7}},
        )
    assert len(calls) == 5  # four held-out groups and final fit
    assert all(values["alpha"] == 7 for values in calls)
    assert result.metadata["model_config"]["ridge"]["parameters"]["alpha"] == 7


def test_gbr_sampling_settings_reach_estimator_and_tuning_editor():
    from PyQt6.QtWidgets import QApplication

    from entrypoint.method_parameters import MethodParameters

    app = QApplication.instance() or QApplication([])
    panel = MethodParameters(["gbr"])
    defaults = panel.snapshot(["gbr"])["gbr"]
    assert defaults["subsample"] == 1.0
    assert defaults["min_samples_leaf"] == 1

    panel._editors["subsample"].setValue(0.7)
    panel._editors["min_samples_leaf"].setValue(3)
    model = configured_model("gbr", panel.snapshot(["gbr"])["gbr"])
    params = model._m.get_params()
    assert params["subsample"] == 0.7
    assert params["min_samples_leaf"] == 3

    panel.tune_mode.setChecked(True)
    _, start, stop, step, *_ = panel._tune_editors["subsample"]
    start.setValue(0.5)
    stop.setValue(1.0)
    step.setValue(0.25)
    _, start, stop, step, *_ = panel._tune_editors["min_samples_leaf"]
    stop.setValue(3)
    step.setValue(1)
    grid = panel.tuning_snapshot(["gbr"])["gbr"]
    assert grid["subsample"] == [0.5, 0.75, 1.0]
    assert grid["min_samples_leaf"] == [1, 2, 3]
    panel.close()
    app.processEvents()


def test_bio_fixed_parameters():
    ds = dynamic()
    result = run(
        ["bio_pso", "bio_pso_fixed"],
        dataset=ds,
        targets={"a": "target_a"},
        fixed_exponents={"x1": 1},
        model_parameters={"bio_pso": {"n_particles": 3, "iters": 2}},
    )
    assert result.metadata["model_config"]["bio_pso_fixed"]["parameters"]["iters"] == 2
    assert result.metadata["model_config"]["bio_pso_fixed"]["fixed_exponents"] == {
        "x1": 1
    }


def test_cmaes_editor_passes_step_and_boundary_settings_to_optimizer():
    import cma
    from PyQt6.QtWidgets import QApplication

    from entrypoint.method_parameters import MethodParameters

    app = QApplication.instance() or QApplication([])
    panel = MethodParameters(["bio_cmaes"])
    panel._editors["maxiter"].setValue(3)
    panel._editors["sigma0"].setValue(0.15)
    panel._editors["normalize_search"].setChecked(True)
    panel._editors["boundary_penalty"].setChecked(True)
    ds = dynamic()
    X = ds.frame[ds.schema.features].to_numpy()
    model = configured_model("bio_cmaes", panel.snapshot(["bio_cmaes"])["bio_cmaes"])
    model.configure_features(ds.schema.features, ds.schema)

    with patch.object(
        cma, "CMAEvolutionStrategy", wraps=cma.CMAEvolutionStrategy
    ) as strategy:
        model.fit(X, ds.frame["target_a"].to_numpy())

    start, step, options = strategy.call_args.args
    assert start == [0.5] * 9
    assert step == 0.15
    assert options["bounds"] == [0.0, 1.0]
    assert options["BoundaryHandler"] is cma.BoundPenalty
    assert np.isfinite(model.predict(X)).all()
    panel.close()
    app.processEvents()


@pytest.mark.parametrize("normalize_search", [False, True])
def test_cmaes_penalty_keeps_best_coefficients_in_original_bounds(normalize_search):
    from core.models.bioinspired.optimizers import cmaes

    coefficients = cmaes(
        lambda x: float((x[0] - 25.0) ** 2),
        [(-20.0, 20.0)],
        seed=1337,
        maxiter=80,
        normalize_search=normalize_search,
        boundary_penalty=True,
    )
    assert 19.99 < coefficients[0] <= 20.0


def test_workbook_preserves_source_and_snapshot(tmp_path):
    ds = dynamic()
    path = tmp_path / "source.xlsx"
    ds.frame.to_excel(path, index=False)
    book = load_workbook(path)
    book.active["A2"].font = Font(bold=True, color="FF0000")
    other = book.create_sheet("Notes")
    other.merge_cells("A1:C1")
    other["A1"] = "=1+2"
    book.save(path)
    before = path.read_bytes()
    loaded = load_dataset_bundle(path, schema=ds.schema)
    result = run(["linear", "ridge"], dataset=loaded)
    path.write_bytes(b"changed after calculation")
    output = tmp_path / "result.xlsx"
    export_workbook(result, output)
    assert path.read_bytes() == b"changed after calculation"
    exported = load_workbook(output)
    original = load_workbook(BytesIO(before))
    assert exported.sheetnames == original.sheetnames
    assert exported["Notes"]["A1"].value == "=1+2"
    assert str(exported["Notes"].merged_cells) == "A1:C1"
    assert copy(exported.active["A2"].font) == copy(original.active["A2"].font)
    column = original.active.max_column + 1
    for methods in result.predictions.values():
        for values in methods.values():
            np.testing.assert_allclose(
                [exported.active.cell(r, column).value for r in range(2, 34)],
                values["y_pred"],
            )
            column += 1
    with pytest.raises(FileExistsError):
        export_workbook(result, output)


def test_legacy_row_mapping_and_headers(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet["B1"] = "Исходные данные"
    sheet.merge_cells("B1:K1")
    sheet["B4"] = "a/h0"
    for index, row in enumerate((5, 7, 8, 10)):
        values = [
            1,
            "same-id",
            "стальной",
            100 + index * 10,
            3,
            200,
            200000,
            "=1+2",
            40 + index,
            50 + index,
        ]
        for col, value in enumerate(values, 2):
            sheet.cell(row, col, value)
    source = tmp_path / "legacy.xlsx"
    book.save(source)
    before = source.read_bytes()
    dataset = load_dataset_bundle(source)
    result = run(
        ["linear"],
        dataset=dataset,
        synth_cfg={"enabled": True, "samples_per_profile": 1},
    )
    output = tmp_path / "export.xlsx"
    export_workbook(result, output)
    exported = load_workbook(output).active
    assert source.read_bytes() == before
    assert exported["L4"].value.endswith("LOGO (кН)")
    assert exported["L6"].value is None
    np.testing.assert_allclose(
        [exported.cell(row, 12).value for row in (5, 7, 8, 10)],
        result.predictions["SP63"]["linear"]["y_pred"],
    )
    assert exported["I5"].value == "=1+2"


def test_csv_and_gui_editor(tmp_path):
    from PyQt6.QtWidgets import QApplication

    from entrypoint.method_parameters import MethodParameters

    app = QApplication.instance() or QApplication([])
    panel = MethodParameters(["ridge", "mlp"])
    panel._editors["alpha"].setValue(9)
    panel.methods.setCurrentIndex(1)
    panel._editors["hidden"].setText("8, 4")
    assert panel.snapshot(["ridge", "mlp"])["mlp"]["hidden"] == (8, 4)
    panel.methods.setCurrentIndex(0)
    assert panel._editors["alpha"].value() == 9
    panel.reset()
    assert panel._editors["alpha"].value() == 100
    panel.methods.setCurrentIndex(1)
    panel._editors["hidden"].setText("0, bad")
    with pytest.raises(ValueError):
        panel.snapshot(["mlp"])
    assert panel.error.text()
    panel.close()
    app.processEvents()
    ds = dynamic()
    source = tmp_path / "input.csv"
    ds.frame.to_csv(source, index=False)
    result = run(["linear"], dataset=load_dataset_bundle(source, schema=ds.schema))
    output = tmp_path / "output.xlsx"
    export_workbook(result, output)
    sheet = load_workbook(output).active
    assert [
        sheet.cell(1, c).value for c in range(1, len(ds.frame.columns) + 1)
    ] == list(ds.frame.columns)


def test_excel_only_creates_no_other_files_or_figures(tmp_path):
    from core.reporting import export_results

    result = run(["linear"], dataset=dynamic())
    with patch("core.reporting._pyplot") as pyplot:
        saved = export_results(result, tmp_path, stamp="test", excel_only=True)
        pyplot.assert_not_called()
    assert saved == ["results_test.xlsx"]
    assert sorted(path.name for path in tmp_path.iterdir()) == saved
    sheet = load_workbook(tmp_path / saved[0]).active
    assert sheet.cell(1, len(dynamic().frame.columns) + 1).value.endswith("LOGO")


def test_excel_only_without_source_fails_without_files(tmp_path):
    from core.evaluation.run_result import RunResult
    from core.reporting import export_results

    with pytest.raises(ValueError, match="исходных данных"):
        export_results(RunResult(), tmp_path, excel_only=True)
    assert not list(tmp_path.iterdir())


def test_tuning_summary_is_preserved_in_excel_only_export(tmp_path):
    from core.reporting import export_results

    result = run(["ridge"], dataset=dynamic(), targets={"a": "target_a"},
                 model_parameters={"ridge": {"alpha": 2}})
    result.metadata["tuning"] = {"a": {
        "best_parameters": {"alpha": 2}, "combinations": 2,
        "selection_metrics": {"RMSE": 1.0, "MAE": 0.8, "R2": 0.9},
        "independent_metrics": {"RMSE": 1.2, "MAE": 1.0, "R2": 0.8},
    }}
    saved = export_results(result, tmp_path, stamp="tuned", excel_only=True)
    book = load_workbook(tmp_path / saved[0])
    summary = book["Подбор параметров"]
    assert summary["B2"].value == '{"alpha": 2}'
    assert summary["C2"].value == 2
    assert summary["G2"].value == 1.2
    book.close()


def test_two_target_tuning_merge_keeps_configs_predictions_formulas_and_export(tmp_path):
    from entrypoint.gui import merge_tuned_results

    ds = dynamic()
    results = {
        "a": run(["symreg"], dataset=ds, targets={"a": "target_a"},
                 model_parameters={"symreg": {"population_size": 10,
                                               "generations": 1,
                                               "parsimony_coefficient": 0.08}}),
        "b": run(["symreg"], dataset=ds, targets={"b": "target_b"},
                 model_parameters={"symreg": {"population_size": 11,
                                               "generations": 1,
                                               "parsimony_coefficient": 0.08}}),
    }
    tuning = {
        "a": TuningResult({"population_size": 10, "generations": 1,
                           "parsimony_coefficient": 0.08},
                          {"RMSE": 1, "MAE": 1, "R2": 0},
                          {"RMSE": 1, "MAE": 1, "R2": 0}, 1, 0.1, []),
        "b": TuningResult({"population_size": 11, "generations": 1,
                           "parsimony_coefficient": 0.08},
                          {"RMSE": 2, "MAE": 2, "R2": 0},
                          {"RMSE": 2, "MAE": 2, "R2": 0}, 1, 0.1, []),
    }
    merged = merge_tuned_results(results, tuning)
    assert merged.metadata["model_config"]["a"]["symreg"]["parameters"]["population_size"] == 10
    assert merged.metadata["model_config"]["b"]["symreg"]["parameters"]["population_size"] == 11
    assert set(merged.predictions) == {"a", "b"}
    assert set(merged.formulas) == {"a", "b"}
    assert all(merged.formulas[key]["symreg"] for key in ("a", "b"))
    output = tmp_path / "merged.xlsx"
    export_workbook(merged, output)
    sheet = load_workbook(output).active
    prediction_columns = [
        cell.value for cell in sheet[1]
        if cell.value and "LOGO" in str(cell.value)
    ]
    assert len(prediction_columns) == 2
