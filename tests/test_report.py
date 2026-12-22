"""The README generator and the resume-bullet facts must never read results/dev/."""
import builtins
import io
import json
import statistics
from pathlib import Path

from pawmatch import report

DEV, REAL = 0.987654, 0.123456


def _result(v):
    m = {"value": v, "ci95": [v, v]}
    return {"model": "x", "closed_set": {"rank1": m, "rank5": m}, "map_leave_one_out": m,
            "verification": {"auc_clamped_as_paper": m}}


def test_report_never_reads_results_dev(tmp_path, monkeypatch):
    (tmp_path / "results" / "dev").mkdir(parents=True)
    (tmp_path / "results" / "dev" / "m1_dev.json").write_text(json.dumps(_result(DEV)))
    (tmp_path / "results" / "m1_real.json").write_text(json.dumps(_result(REAL)))
    (tmp_path / "README.md").write_text("<!-- m1:start -->\n<!-- m1:end -->\n<!-- m4:start -->\n<!-- m4:end -->\n")
    monkeypatch.chdir(tmp_path)

    real_open = io.open

    def guarded_open(file, *args, **kwargs):
        assert "dev" not in Path(file).resolve().relative_to(tmp_path).parts, f"read {file}"
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)

    report.readme()
    readme = Path("README.md").read_text()
    assert "12.35%" in readme and "98.77" not in readme

    facts = "\n".join(report.facts())
    assert str(REAL) in facts and str(DEV) not in facts


def test_external_figures_are_never_offered_as_results(tmp_path):
    (tmp_path / "external.json").write_text(json.dumps({"shelter_intakes_2025": {"value": 5800000}}))
    assert report.facts(tmp_path) == []


def test_vecstore_numbers_are_never_offered_as_results(tmp_path):
    (tmp_path / "m2_ann.json").write_text(json.dumps({"vecstore": {"brute_force": {"p50_ms": 0.068}}, "flat_ms": 0.141}))
    assert report.facts(tmp_path) == ["m2_ann.json: flat_ms = 0.141"]


def test_detector_table_reads_only_reportable_results():
    root = Path(__file__).resolve().parent.parent / "results"
    results = report.load_results(root)
    table = report.detector_table(results)
    trained = results["detection_oxford_trained.json"]["half_b_result"]
    assert f"{100 * trained['recall_at_iou50']['value']:.2f}%" in table
    assert f"{100 * trained['baseline_owlvit_half_b']['value']:.2f}%" in table
    assert report.detector_table({}) == "No detector results yet."


def test_cuda_table_comes_from_its_json_and_medians_match_the_raw_runs():
    r = json.loads(Path("results/cuda.json").read_text())
    for s in r["summary"]:
        runs = [x for x in r["raw_runs"] if (x["gallery"], x["version"]) == (s["gallery"], s["version"])]
        assert len(runs) == r["runs"]
        for p in ("p50_us", "p99_us"):
            assert s[p] == statistics.median(x[p] for x in runs)
    table = report.cuda_table({"cuda.json": r})
    assert "| 100,000 | CUDA, with transfers | 827.8 | 854.2 |" in table
    assert report.cuda_table({}) == "No CUDA benchmark yet."


def test_readme_tables_are_current(tmp_path):
    copy = tmp_path / "README.md"
    copy.write_text(Path("README.md").read_text())
    report.readme(copy)
    assert copy.read_text() == Path("README.md").read_text(), "run make readme"
