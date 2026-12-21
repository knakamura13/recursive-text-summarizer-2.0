"""The second-pass cost script splits traced requests by pass and diffs unchanged sentences."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "experiments" / "benchmark" / "second_pass_cost.py"
_spec = importlib.util.spec_from_file_location("second_pass_cost", _PATH)
assert _spec is not None and _spec.loader is not None
second_pass_cost = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(second_pass_cost)


def _record(system: str, user: str, answer: dict, prompt_tokens: int, seconds: float) -> dict:
    return {
        "event": "end",
        "path": "/v1/chat/completions",
        "seconds": seconds,
        "request": {"messages": [{"content": system}, {"content": user}]},
        "response": {
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            "choices": [{"message": {"content": json.dumps(answer)}}],
        },
    }


def _decompose(prefix: str, texts: list[str]) -> dict:
    spans = [{"span_id": f"{prefix}S{i:06d}", "text": t} for i, t in enumerate(texts, 1)]
    user = "-----DECOMPOSITION-SPANS-BEGIN x-----\n" + json.dumps(spans) + "\n-----END x-----"
    answer = {"spans": [{"span_id": s["span_id"], "anchors": []} for s in spans]}
    return _record("Identify independently checkable exact text anchors.", user, answer, 10, 1.0)


def _assess(claim_id: str, span_id: str, verdict: str) -> dict:
    user = "-----CLASSIFICATION-DATA-BEGIN x-----\n" + json.dumps(
        {"claims": [{"claim_id": claim_id, "span_id": span_id, "evidence": []}]}
    )
    answer = {"findings": [{"claim_id": claim_id, "verdict": verdict}]}
    return _record("Assess every claim only against its evidence.", user, answer, 100, 2.0)


def test_counts_cost_per_pass_and_verdict_changes_of_unchanged_sentences() -> None:
    records = [
        _decompose("V01", ["Alpha one. ", "Beta two. ", "Gamma three."]),
        _assess("V01C000001", "V01S000001", "supported"),
        _assess("V01C000002", "V01S000002", "supported"),
        _assess("V01C000003", "V01S000003", "insufficiently_supported"),
        _record("Each supplied draft span says something unsupported.",
                '{"rewrites":[{"span_id":"V01S000003"}]}', {"repairs": []}, 50, 3.0),
        _decompose("V02", ["Alpha one. ", "Beta two. ", "Gamma rewritten."]),
        _assess("V02C000001", "V02S000001", "insufficiently_supported"),
        _assess("V02C000002", "V02S000002", "contradicted"),
        _assess("V02C000003", "V02S000003", "supported"),
        {"event": "end", "path": "/tokenize"},
    ]

    result = second_pass_cost.analyse(records)

    assert result["cost"]["V01/assess"]["requests"] == 3
    assert result["cost"]["V01/assess"]["input_tokens"] == 300
    assert result["cost"]["V01/rewrite"]["seconds"] == 3.0
    assert result["cost"]["V02/decompose"]["requests"] == 1
    assert result["changes"] == {
        "unchanged_sentences": 2,
        "changed_sentences": 1,
        "supported->insufficient": 1,
        "supported->contradicted": 1,
    }
