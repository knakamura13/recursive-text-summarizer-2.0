"""Tests for the benchmark helper tools in experiments/benchmark, on invented fixtures."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "experiments" / "benchmark"


def load(name: str):
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location(f"benchmark_{name}", TOOLS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TOOLS))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def anchor_row(spans: list[tuple[str, str]], *, as_repr: bool = False) -> str:
    items = [{"span_id": span_id, "text": text} for span_id, text in spans]
    request = {
        "response_format": {"json_schema": {"name": "verification_claim_anchors"}},
        "messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "Spans:\n" + json.dumps(items)}],
    }
    return json.dumps({"event": "end", "path": "/v1/chat/completions", "request": repr(request) if as_repr else request})


def write_trace(path: Path, sentences: list[str]) -> None:
    spans = [(f"V01S{index:03d}", text) for index, text in enumerate(sentences, 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"event": "start", "path": "/v1/chat/completions"}),
        anchor_row(spans[1:], as_repr=True),  # later batch, logged as a Python repr
        anchor_row(spans[:1] + [("V02S001", "Second pass span.")]),
        "not json verification_claim_anchors",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit(published: list[str], removed: list[dict]) -> dict:
    return {"publication": {"sentences": [{"text": t} for t in published], "removed_sentences": removed}}


# draft_from_trace


def test_draft_from_trace_orders_first_pass_spans_and_counts(tmp_path, capsys):
    tool = load("draft_from_trace")
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, ["The cat sat.", "The  dog ran.", "Birds flew."])
    write_json(tmp_path / "run" / "audit.json", audit(["The cat sat."], [{"text": "The dog ran."}]))
    out = tmp_path / "draft.txt"
    tool.main([str(trace), str(tmp_path / "run"), str(out)])
    assert tool.draft_sentences(trace) == ["The cat sat.", "The dog ran.", "Birds flew."]
    assert out.read_text() == "The cat sat. The  dog ran. Birds flew.\n"
    assert "3 draft sentences" in capsys.readouterr().out


def test_draft_from_trace_keeps_original_spacing_when_spans_carry_it():
    tool = load("draft_from_trace")
    assert tool.join_draft(["A. ", "B.\n\n", "C."]) == "A. B.\n\nC."


# removed_packets


def make_root(root: Path, traces: Path, label: str, doc: str, draft: list[str], published: list[str], removed: list[dict]):
    write_json(root / "runs" / label / doc / "audit.json", audit(published, removed))
    write_trace(traces / f"{label}-{doc}.jsonl", draft)


def test_cause_of_names_each_removal_reason():
    tool = load("removed_packets")
    assert tool.cause_of({"verdict": "unfinished"}) == "unfinished"
    assert tool.cause_of({"verdict": "contradicted", "claims": [{}]}) == "contradicted"
    floor = {"verdict": "insufficient", "claims": [{"downgrades": ["evidence_overlap_below_floor"]}]}
    assert tool.cause_of(floor) == "overlap_floor"
    assert tool.cause_of({"verdict": "insufficient", "claims": [{"downgrades": ["invalid_evidence_quotes"]}]}) == "invalid_quotes"
    assert tool.cause_of({"verdict": "insufficient", "claims": [{"downgrades": ["x"]}]}) == "other_downgrade"
    assert tool.cause_of({"verdict": "insufficient", "claims": [{}]}) == "verifier_insufficient"
    assert tool.cause_of({"verdict": "insufficient"}) == "insufficient_no_claim_record"


def test_removed_packets_mixes_removed_and_controls_blind(tmp_path, capsys):
    tool = load("removed_packets")
    root, other, traces = tmp_path / "priv", tmp_path / "pub", tmp_path / "traces"
    make_root(
        root, traces, "qwen4-iq2m-v1", "doc-a",
        ["One.", "Two.", "Three.", "Four."], ["One.", "Three.", "Four."],
        [{"text": "Two.", "verdict": "insufficient", "claims": [{"downgrades": ["evidence_overlap_below_floor"]}]}],
    )
    make_root(other, traces, "qwen4-q4-v1", "doc-b", ["Five.", "Six."], ["Five."], [{"text": "Six.", "verdict": "unfinished"}])
    make_root(root, traces, "qwen4-iq2m-draft", "doc-a", ["One."], [], [{"text": "One."}])
    write_json(root / "runs" / "other-v1" / "doc-a" / "audit.json", audit([], [{"text": "x"}]))
    rubric = tmp_path / "rubric.json"
    write_json(rubric, {"coverage_rubric": "C", "grounding_rubric": "G"})
    out = tmp_path / "out"
    tool.main(["--root", str(root), "--root", str(other), "--traces", str(traces),
               "--rubric", str(rubric), "--out", str(out), "--max", "1"])
    mapping = json.loads((out / "map.json").read_text())
    kinds = sorted((info["document"], info["kind"]) for info in mapping.values())
    assert kinds == [("doc-a", "published"), ("doc-a", "removed"), ("doc-b", "published"), ("doc-b", "removed")]
    parts = sorted(out.glob("J*.json"))
    assert len(parts) == 4
    removed_task = next(t for t, i in mapping.items() if i["document"] == "doc-a" and i["kind"] == "removed")
    assert mapping[removed_task]["occurrences"] == [{"label": "qwen4-iq2m-v1", "cause": "overlap_floor"}]
    packet = json.loads((out / f"{mapping[removed_task]['part']}.json").read_text())
    task = packet["grounding_tasks"][0]
    assert task == {"task_id": removed_task, "preceding": "One.", "sentence": "Two."}
    assert "kind" not in json.dumps(packet)
    assert packet["source_path"] == str(root.resolve() / "corpus" / "doc-a.txt")
    doc_b = json.loads((out / f"{mapping[next(t for t in mapping if 'doc-b' in t)]['part']}.json").read_text())
    assert doc_b["source_path"] == str(other.resolve() / "corpus" / "doc-b.txt")
    printed = capsys.readouterr().out
    assert "2 runs used" in printed and "Two." not in printed


# removed_report


def test_removed_report_tabulates_by_kind_cause_and_quant(tmp_path, capsys):
    tool = load("removed_report")
    mapping = {
        "rm:d:0000": {"part": "J001", "document": "d", "kind": "removed",
                      "occurrences": [{"label": "qwen4-iq2m-v1", "cause": "overlap_floor"},
                                      {"label": "qwen4-q4-v1", "cause": "contradicted"}]},
        "rm:d:0001": {"part": "J001", "document": "d", "kind": "published", "occurrences": [{"label": "qwen4-q4-v1"}]},
        "rm:d:0002": {"part": "J001", "document": "d", "kind": "removed", "occurrences": [{"label": "qwen4-q4-v1", "cause": "unfinished"}]},
    }
    write_json(tmp_path / "map.json", mapping)
    (tmp_path / "J001.labels.jsonl").write_text(
        json.dumps({"task_id": "rm:d:0000", "label": "supported"}) + "\n"
        + json.dumps({"task_id": "rm:d:0001", "label": "partial"}) + "\n", encoding="utf-8")
    tables = tool.tabulate(mapping, tool.load_labels(tmp_path), "iq2m")
    assert tables["By kind"]["removed"] == {"supported": 1}
    assert tables["Removed sentences by quant"].keys() == {"iq2m", "q4"}
    assert tables["Removed sentences by cause, iq2m runs only"].keys() == {"overlap_floor"}
    tool.main([str(tmp_path), "--quant", "iq2m"])
    assert "tasks 3 labelled 2 missing 1" in capsys.readouterr().out


# report_cols


def test_report_cols_prints_columns_and_thirds(tmp_path, capsys):
    tool = load("report_cols")
    report = {
        "documents": {"d": {"coverage[claude]": 0.5, "grounding[claude]": 0.9, "words": 100}},
        "agreement": {"coverage": 0.8},
        "coverage_by_source_third": {
            "coverage[claude]": {"start": 0.6, "start_points": 3, "middle": 0.5, "middle_points": 2,
                                 "end": 0.4, "end_points": 1, "unplaced_points": 1},
            "coverage[haiku]": {"start": 0, "start_points": 0, "middle": 0, "middle_points": 0, "end": 0, "end_points": 0},
        },
    }
    write_json(tmp_path / "runs" / "run-v1" / "judging" / "report.json", report)
    tool.main(["columns", "--root", str(tmp_path), "run-v1"])
    out = capsys.readouterr().out
    assert "coverage[claude]" in out and "words" not in out and "agreement coverage 0.8" in out
    tool.main(["thirds", "--root", str(tmp_path), "run-v1"])
    out = capsys.readouterr().out
    assert "start 0.6 (3), middle 0.5 (2), end 0.4 (1) unplaced 1" in out and "haiku" not in out


# blind_packets


def score_packet(doc: str, grounding: int) -> dict:
    return {
        "document_id": doc, "source_path": f"/src/{doc}.txt", "coverage_rubric": "C", "grounding_rubric": "G",
        "summary": "S", "coverage_tasks": [{"task_id": f"cov:{doc}:0"}],
        "grounding_tasks": [{"task_id": f"gnd:{doc}:{i}"} for i in range(grounding)],
    }


def test_blind_packets_prepare_and_collect_round_trip(tmp_path, capsys):
    tool = load("blind_packets")
    root = tmp_path / "root"
    write_json(root / "runs" / "run-v1" / "judging" / "packets" / "d.json", score_packet("d", 3))
    out = tmp_path / "blind"
    tool.main(["prepare", "--out", str(out), "--max-grounding", "2", f"{root}:run-v1"])
    mapping = json.loads((out / "map.json").read_text())
    assert sorted(o["part"] for o in mapping.values()) == ["coverage", "grounding-1", "grounding-2"]
    for name in mapping:
        assert "run-v1" not in (out / f"{name}.json").read_text()
        packet = json.loads((out / f"{name}.json").read_text())
        rows = [{"task_id": t["task_id"], "label": "full" if t["task_id"].startswith("cov") else "supported"}
                for t in packet["coverage_tasks"] + packet["grounding_tasks"]]
        (out / f"{name}.labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tool.main(["collect", "--dir", str(out)])
    labels = (root / "runs" / "run-v1" / "judging" / "labels" / "claude.jsonl").read_text().splitlines()
    assert len(labels) == 4
    tool.main(["prepare", "--out", str(tmp_path / "again"), f"{root}:run-v1"])
    assert json.loads((tmp_path / "again" / "map.json").read_text()) == {}


def test_blind_packets_collect_rejects_bad_part(tmp_path, capsys):
    tool = load("blind_packets")
    root = tmp_path / "root"
    write_json(root / "runs" / "r" / "judging" / "packets" / "d.json", score_packet("d", 0))
    out = tmp_path / "blind"
    tool.main(["prepare", "--out", str(out), f"{root}:r"])
    (out / "J001.labels.jsonl").write_text(json.dumps({"task_id": "cov:d:0", "label": "supported"}) + "\n")
    with pytest.raises(SystemExit) as raised:
        tool.main(["collect", "--dir", str(out)])
    assert raised.value.code == 1
    assert "1 bad labels" in capsys.readouterr().out
    assert not (root / "runs" / "r" / "judging" / "labels" / "claude.jsonl").exists()


def test_draft_from_trace_orders_unpadded_span_ids_numerically(tmp_path):
    tool = load("draft_from_trace")
    trace = tmp_path / "trace.jsonl"
    trace.write_text(anchor_row([("V01S10", "Ten."), ("V01S2", "Two."), ("V01S1", "One.")]) + "\n", encoding="utf-8")
    assert tool.draft_spans(trace) == ["One.", "Two.", "Ten."]


def test_blind_packets_collect_refuses_missing_run_folder(tmp_path):
    tool = load("blind_packets")
    out = tmp_path / "blind"
    write_json(out / "map.json", {"J001": {"root": str(tmp_path / "gone"), "label": "r1", "document": "d", "part": "coverage"}})
    write_json(out / "J001.json", {"coverage_tasks": [{"task_id": "cov-1"}], "grounding_tasks": []})
    (out / "J001.labels.jsonl").write_text(json.dumps({"task_id": "cov-1", "label": "full"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no runs/r1 folder"):
        tool.main(["collect", "--dir", str(out)])
    assert not (tmp_path / "gone").exists()


def test_blind_packets_prepare_refuses_a_folder_with_earlier_labels(tmp_path):
    tool = load("blind_packets")
    root = tmp_path / "root"
    write_json(root / "runs" / "r" / "judging" / "packets" / "d.json", score_packet("d", 1))
    out = tmp_path / "blind"
    out.mkdir()
    stale = out / "J001.labels.jsonl"
    stale.write_text(json.dumps({"task_id": "cov:d:0", "label": "full"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not empty"):
        tool.main(["prepare", "--out", str(out), f"{root}:r"])
    assert not (out / "map.json").exists()
    assert stale.read_text(encoding="utf-8").startswith("{")
