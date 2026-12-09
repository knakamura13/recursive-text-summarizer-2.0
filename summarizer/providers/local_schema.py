"""JSON schema tightening shared by the local grammar-constrained providers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy

from summarizer.providers.base import GenerationRequest, ProviderRequestError
from summarizer.summaries import (
    MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES,
    MAX_QUOTATIONS_PER_NODE,
)

_SUMMARY_SCHEMA_NAMES = frozenset(("leaf_summary", "merged_summary"))


def local_response_schema(
    request: GenerationRequest, *, provider_label: str
) -> Mapping[str, object]:
    """Strengthen generated-summary constraints a local grammar decoder enforces.

    The shared schema stays within OpenAI's smaller supported subset. Ollama
    and llama-server compile the whole schema into a grammar, so they support
    additional constraints that prevent locally generated records
    from reaching application validation with blank required values or empty
    evidence. Source-dependent provenance and quotation checks remain in the
    application validator.
    """
    schema = deepcopy(request.response_schema)
    if (
        request.schema_name not in _SUMMARY_SCHEMA_NAMES
        or not isinstance(schema, dict)
    ):
        return schema

    definitions = schema.get("$defs")
    root_properties = schema.get("properties")
    if not isinstance(definitions, dict) or not isinstance(root_properties, dict):
        return schema

    summary = root_properties.get("summary")
    provenance = root_properties.get("provenance")
    quotations = root_properties.get("quotations")
    level = root_properties.get("level")
    evidence_item = definitions.get("EvidenceItem")
    content_unit = definitions.get("ContentUnit")
    annotation = definitions.get("GroundedAnnotation")
    if not all(
        isinstance(value, dict)
        for value in (
            summary,
            provenance,
            quotations,
            level,
            evidence_item,
            content_unit,
            annotation,
        )
    ):
        return schema

    summary["minLength"] = 1
    quotations["maxItems"] = MAX_QUOTATIONS_PER_NODE
    for definition in (content_unit, annotation):
        properties = definition.get("properties")
        if not isinstance(properties, dict):
            return schema
        text = properties.get("text")
        evidence = properties.get("evidence")
        if not isinstance(text, dict) or not isinstance(evidence, dict):
            return schema
        text["minLength"] = 1
        evidence["minItems"] = 1

    evidence_properties = evidence_item.get("properties")
    if not isinstance(evidence_properties, dict):
        return schema
    segment_id = evidence_properties.get("segment_id")
    if not isinstance(segment_id, dict):
        return schema
    segment_id["minLength"] = 1
    quote = evidence_properties.get("quote")
    if not isinstance(quote, dict):
        return schema
    variants = quote.get("anyOf")
    if not isinstance(variants, list):
        return schema
    for variant in variants:
        if isinstance(variant, dict) and variant.get("type") == "string":
            variant["minLength"] = 1

    provenance["minItems"] = 1
    if request.schema_name == "leaf_summary" and request.operation_id:
        segment_id["enum"] = [request.operation_id]
        provenance["maxItems"] = 1
    if request.expected_summary_level is not None:
        level["enum"] = [request.expected_summary_level]

    candidate_sources: dict[str, list[str]] = {}
    for source_id, candidates in (request.quote_candidates_by_segment or {}).items():
        for candidate in candidates:
            candidate_sources.setdefault(candidate, []).append(source_id)
    allowed_sources = list(request.allowed_summary_segment_ids or ())
    if not allowed_sources and request.schema_name == "leaf_summary" and request.operation_id:
        allowed_sources = [request.operation_id]

    if candidate_sources or allowed_sources:
        base_bytes = len(
            json.dumps(request.response_schema, separators=(",", ":"), sort_keys=True)
            .encode("utf-8")
        )

        def evidence_variant(
            *, source_ids: list[str] | None, candidate: str | None
        ) -> dict[str, object]:
            source_schema: dict[str, object] = {"type": "string", "minLength": 1}
            if source_ids is not None:
                source_schema["enum"] = source_ids
            quote_schema: dict[str, object] = (
                {"type": "null"}
                if candidate is None
                else {"type": "string", "enum": [candidate]}
            )
            return {
                "type": "object",
                "properties": {
                    "segment_id": source_schema,
                    "quote": quote_schema,
                },
                "required": ["segment_id", "quote"],
                "additionalProperties": False,
            }

        accepted_sources: list[str] = []
        if allowed_sources:
            for source_id in allowed_sources:
                trial_sources = [*accepted_sources, source_id]
                evidence_item.clear()
                evidence_item["anyOf"] = [
                    evidence_variant(source_ids=trial_sources, candidate=None)
                ]
                provenance["items"] = {"type": "string", "enum": trial_sources}
                emitted_bytes = len(
                    json.dumps(schema, separators=(",", ":"), sort_keys=True).encode(
                        "utf-8"
                    )
                )
                if emitted_bytes - base_bytes > MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES:
                    break
                accepted_sources = trial_sources
            if not accepted_sources:
                raise ProviderRequestError(
                    f"{provider_label} summary schema reserve cannot fit one source identifier"
                )
            provenance["items"] = {"type": "string", "enum": accepted_sources}

        pair_variants = [
            evidence_variant(
                source_ids=accepted_sources or None,
                candidate=None,
            )
        ]
        evidence_item.clear()
        evidence_item["anyOf"] = pair_variants
        capacity_exhausted = False
        for candidate, source_ids in candidate_sources.items():
            eligible_sources = [
                source_id
                for source_id in source_ids
                if not accepted_sources or source_id in accepted_sources
            ]
            represented_sources: list[str] = []
            for source_id in eligible_sources:
                represented_sources.append(source_id)
                candidate_variant = evidence_variant(
                    source_ids=represented_sources, candidate=candidate
                )
                evidence_item["anyOf"] = [*pair_variants, candidate_variant]
                emitted_bytes = len(
                    json.dumps(schema, separators=(",", ":"), sort_keys=True).encode(
                        "utf-8"
                    )
                )
                if emitted_bytes - base_bytes > MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES:
                    represented_sources.pop()
                    capacity_exhausted = True
                    break
            if represented_sources:
                pair_variants.append(
                    evidence_variant(
                        source_ids=represented_sources,
                        candidate=candidate,
                    )
                )
            evidence_item["anyOf"] = pair_variants
            if capacity_exhausted:
                break
    return schema
