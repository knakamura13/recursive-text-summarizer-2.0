import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "experiments" / "benchmark" / "coverage_check.py"
_spec = importlib.util.spec_from_file_location("coverage_check", _PATH)
coverage_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coverage_check)


def _unit(*segments):
    return {"kind": "fact", "qualified": False, "uncertain": False,
            "evidence": [{"segment_id": s, "quoted": True} for s in segments]}


def _audit():
    leaf = lambda node_id, units: {"node_id": node_id, "children": [], "summary": {"content_units": units}}
    return {
        "tree_nodes": [
            leaf("n1", [_unit("s1"), _unit("s1", "s2")]),
            leaf("n2", [_unit("s3"), _unit()]),
            {"node_id": "root", "children": ["n1", "n2"], "summary": {"content_units": [_unit("s3")]}},
        ],
        "publication": {"sentences": [{"text": "x", "evidence": [{"segment_id": "s1"}]}]},
    }


def test_counts_leaf_units_whose_segment_a_published_sentence_cites():
    result = coverage_check.check(_audit(), "x")
    assert (result["reached"], result["units"]) == (2, 4)
    assert result["leaves"] == {"n1": {"reached": 2, "units": 2}, "n2": {"reached": 0, "units": 2}}


def test_empty_summary_reaches_nothing():
    assert coverage_check.check(_audit(), "  \n")["reached"] == 0


def test_spearman_handles_ties_and_order():
    assert coverage_check.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert coverage_check.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert coverage_check.ranks([5, 1, 5]) == [2.5, 1.0, 2.5]
    assert coverage_check.spearman([1, 1, 1], [1, 2, 3]) is None


def test_compare_pairs_audited_documents_with_judged_coverage(tmp_path):
    for label, judged, cited in (("a", 0.2, ["s2"]), ("b", 0.5, ["s1"]), ("c", 0.9, ["s1", "s3"])):
        doc = tmp_path / label / "doc"
        doc.mkdir(parents=True)
        audit = _audit()
        audit["publication"]["sentences"][0]["evidence"] = [{"segment_id": s} for s in cited]
        (doc / "audit.json").write_text(json.dumps(audit))
        (doc / "summary.txt").write_text("x")
        report = {"documents": {"doc": {"coverage[claude]": judged}, "agent-only": {"coverage[claude]": 1.0}}}
        (tmp_path / label / "judging").mkdir()
        (tmp_path / label / "judging" / "report.json").write_text(json.dumps(report))
    result = coverage_check.compare([tmp_path])
    assert result["documents"] == 3
    assert [p["reached"] for p in result["pairs"]] == [0.25, 0.5, 0.75]
    assert result["spearman"] == pytest.approx(1.0)
