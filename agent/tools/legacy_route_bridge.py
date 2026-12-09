"""Adapters that keep the legacy clinical judgment flow behind the v2 I/O.

The v2 route owns candidate identity, evidence, and serialization.  The
legacy route owns the three clinical judgment calls because changing those
prompts and their sequencing was shown to change benchmark behaviour:
Tentative diagnosis -> one Reflection per candidate -> Final diagnosis.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from ..state.state_types import (
    DiagnosisFormat,
    DiagnosisFormatV2,
    DiagnosisOutputV2,
    MergedDiseaseCandidateV2,
    ReflectionFormatV2,
    ReflectionOutputV2,
)
from .candidate_metadata import canonical_omim_id, enrich_candidates


def _dump(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return dict(value) if isinstance(value, dict) else value


def _omim(value):
    value = canonical_omim_id(value)
    return value


def _name_key(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _candidate_maps(candidates):
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    by_omim = {_omim(candidate.OMIM_id): candidate for candidate in candidates if _omim(candidate.OMIM_id)}
    by_name = {_name_key(candidate.disease_name): candidate for candidate in candidates}
    return by_id, by_omim, by_name


def _find_candidate(item, by_omim, by_name):
    candidate = by_omim.get(_omim(getattr(item, "OMIM_id", None)))
    if candidate is not None:
        return candidate
    return by_name.get(_name_key(getattr(item, "disease_name", "")))


def _legacy_memory(state):
    """Expose new literature records through the old ``memory`` shape."""
    records = []
    for source in state.get("sources", []) or []:
        source = _dump(source)
        if source.get("source_type") not in {"literature", "web_search"}:
            continue
        records.append({
            "title": source.get("title") or source.get("source_name") or "Literature",
            "url": source.get("url") or "",
            "content": source.get("raw_content") or "",
            "disease_name": source.get("disease_name") or "",
            # Keep candidate identity metadata at the legacy boundary.  The
            # old Reflection prompt format is unchanged, but its knowledge
            # block must not lose the identity assigned by the literature
            # searcher.
            "candidate_ids": list(source.get("candidate_ids") or []),
            "OMIM_id": source.get("OMIM_id"),
            "gene_symbols": list(source.get("gene_symbols") or []),
        })
    # Keep already-created legacy records if the caller has them.  This is
    # important for old saved/replayed states and does not duplicate the new
    # records when their URL/title is identical.
    seen = {(item.get("title"), item.get("url")) for item in records}
    for item in state.get("memory", []) or []:
        item = _dump(item)
        key = (item.get("title"), item.get("url"))
        if key not in seen:
            records.append(item)
            seen.add(key)
    return records


def _legacy_state(state, candidates):
    legacy = dict(state)
    legacy_candidates = []
    for candidate in candidates:
        item = _dump(candidate)
        # The legacy prompts consume ``tool_rankings`` while the v2 model
        # stores the same signals as ``tool_supports``.  Preserve every
        # signal at this boundary instead of silently reducing the prompt to
        # consensus_count/best_rank only.
        item["tool_rankings"] = [
            {
                "tool": support.get("tool") if isinstance(support, dict) else getattr(support, "tool", "UnknownTool"),
                "rank": support.get("rank") if isinstance(support, dict) else getattr(support, "rank", None),
                "score": support.get("score") if isinstance(support, dict) else getattr(support, "score", None),
                "matched_hpo_id": support.get("matched_hpo_id") if isinstance(support, dict) else getattr(support, "matched_hpo_id", None),
                "note": support.get("note") if isinstance(support, dict) else getattr(support, "note", None),
            }
            for support in (candidate.tool_supports or [])
        ]
        legacy_candidates.append(item)
    legacy["mergedDiseaseCandidates"] = legacy_candidates
    legacy["memory"] = _legacy_memory(state)
    # The old prompt reads webresources.  Literature remains supplementary
    # context; the authoritative new source/evidence ledger is retained too.
    legacy["webresources"] = [
        item for item in legacy["memory"]
        if item.get("url") or item.get("content")
    ]
    return legacy


def _description_ja(candidate_name: str, evidence_status: str = "not_retrieved"):
    if evidence_status == "supported":
        return f"患者所見と診断情報を踏まえた候補です。関連文献Evidenceによる支持を確認していますが、確定診断ではありません。"
    return f"患者所見と診断ツールの情報から鑑別に残した候補です。今回の実行では候補特異的な文献支持を確定できていません。"


def _remove_legacy_reference_numbers(value) -> str:
    """Prevent old ``[1]`` references from colliding with v2 numbering.

    The legacy Reflection prompt numbers its own free-form reference list.
    The v2 serializer assigns numbers from the authoritative Evidence/Source
    ledger, so carrying the old numbers into the new public field creates a
    false citation mismatch.  The underlying legacy references remain in the
    provenance text; citation numbers are re-added by the v2 projection when
    an Evidence claim is actually available.
    """
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", str(value or "")).strip()


def _to_v2_diagnosis(item, candidate, rank, evidence):
    candidate_evidence = [entry for entry in evidence if entry.candidate_id == candidate.candidate_id]
    status = "supported" if any(entry.support == "supports" for entry in candidate_evidence) else (
        "contradictory" if any(entry.support == "contradicts" for entry in candidate_evidence) else "not_retrieved"
    )
    description = str(getattr(item, "description", "") or "").strip()
    if not description:
        description = "Retained by the legacy diagnostic differential for further review."
    return DiagnosisFormatV2(
        candidate_id=candidate.candidate_id,
        disease_name_en=candidate.disease_name,
        disease_name_ja=candidate.disease_name,
        OMIM_id=_omim(candidate.OMIM_id),
        rank=rank,
        description_en=description,
        description_ja=_description_ja(candidate.disease_name, status),
        evidence_ids=[entry.evidence_id for entry in candidate_evidence],
        literature_basis_en="; ".join(entry.claim_en for entry in candidate_evidence),
        literature_basis_ja="；".join(entry.claim_ja for entry in candidate_evidence),
        tool_considerations_en="Legacy diagnosis synthesis considered the merged diagnostic-tool rankings and patient phenotype.",
        tool_considerations_ja="旧経路の診断統合で、統合済みの各診断ツール順位と患者表現型を考慮しました。",
        model_inference_en="Legacy-route clinical synthesis; this is a differential diagnosis hypothesis, not confirmation.",
        model_inference_ja="旧経路による臨床的統合推論であり、確定診断ではありません。",
        uncertainty_en="The candidate remains subject to incomplete phenotype and retrieval information.",
        uncertainty_ja="患者表現型および文献取得情報が不完全である可能性があります。",
        literature_status=status,
    )


def legacy_tentative_v2(state):
    """Run the original ``createDiagnosis`` and project its ranking to v2."""
    from .diagnosis import createDiagnosis

    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    if not candidates:
        return DiagnosisOutputV2(ans=[], evidence=list(state.get("evidence", []) or [])), "", {"status": "empty_input"}
    # candidateMetadataNode saves the exact pre-v2 merged dictionaries before
    # enriching them for literature. Feed those dictionaries to the legacy
    # Tentative function unchanged so field values, labels, list order, and
    # tool-ranking representation match the pre-v2 input contract.
    legacy_candidates = state.get("legacyTentativeCandidates") or [
        {
            "disease_name": candidate.disease_name,
            "OMIM_id": candidate.OMIM_id,
            "consensus_count": candidate.consensus_count,
            "best_rank": candidate.best_rank,
            "tool_rankings": [support.model_dump() for support in candidate.tool_supports],
        }
        for candidate in candidates
    ]
    old_state = dict(state)
    old_state["mergedDiseaseCandidates"] = legacy_candidates
    result, prompt = createDiagnosis(old_state)
    result = result if result is not None else type("Empty", (), {"ans": []})()
    _, by_omim, by_name = _candidate_maps(candidates)
    ordered = []
    seen = set()
    for item in getattr(result, "ans", []) or []:
        candidate = _find_candidate(item, by_omim, by_name)
        if candidate and candidate.candidate_id not in seen:
            ordered.append((item, candidate))
            seen.add(candidate.candidate_id)
    # The old prompt requires all candidates.  Append only if parsing failed
    # to recover one, preserving the authoritative merged-candidate boundary.
    for candidate in candidates:
        if candidate.candidate_id not in seen:
            ordered.append((DiagnosisFormat(
                disease_name=candidate.disease_name,
                OMIM_id=candidate.OMIM_id,
                description="Candidate retained from the merged diagnostic-tool differential.",
                rank=len(ordered) + 1,
            ), candidate))
    answers = [
        _to_v2_diagnosis(item, candidate, rank, list(state.get("evidence", []) or []))
        for rank, (item, candidate) in enumerate(ordered, 1)
    ]
    return DiagnosisOutputV2(ans=answers, evidence=list(state.get("evidence", []) or [])), prompt, {"status": "legacy_accepted"}


def _legacy_diagnosis(item, candidate):
    return DiagnosisFormat(
        disease_name=candidate.disease_name,
        OMIM_id=candidate.OMIM_id,
        description=getattr(item, "description_en", "") or candidate.disease_name,
        rank=int(getattr(item, "rank", 9999) or 9999),
    )


def legacy_reflection_v2(state):
    """Run the original candidate-by-candidate Reflection prompt."""
    from .reflection import create_reflection

    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    tentative = state.get("tentativeDiagnosis")
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    tentative_by_id = {item.candidate_id: item for item in getattr(tentative, "ans", []) or []}
    base = _legacy_state(state, candidates)
    max_workers = max(1, int(__import__("os").getenv("REFLECTION_MAX_WORKERS", "2")))

    def run(candidate):
        item = tentative_by_id.get(candidate.candidate_id)
        if item is None:
            item = _to_v2_diagnosis(type("Item", (), {"description": ""})(), candidate, len(tentative_by_id) + 1, [])
        old_diagnosis = _legacy_diagnosis(item, candidate)
        candidate_state = dict(base)
        candidate_state["mergedDiseaseCandidates"] = [_dump(candidate)]
        old_result, prompt = create_reflection(candidate_state, old_diagnosis)
        return candidate, old_diagnosis, old_result, prompt

    answers = {}
    prompts = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(candidates) or 1)) as executor:
        futures = {executor.submit(run, candidate): candidate for candidate in candidates}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                _, old_diagnosis, old_result, prompt = future.result()
                if old_result is None:
                    continue
                answers[candidate.candidate_id] = ReflectionFormatV2(
                    candidate_id=candidate.candidate_id,
                    disease_name_en=candidate.disease_name,
                    disease_name_ja=candidate.disease_name,
                    correctness=bool(getattr(old_result, "Correctness", False)),
                    patient_summary_en=str(getattr(old_result, "PatientSummary", "") or ""),
                    patient_summary_ja="患者の主要所見を旧経路のReflectionで評価しました。",
                    diagnosis_analysis_en=_remove_legacy_reference_numbers(
                        getattr(old_result, "DiagnosisAnalysis", "")
                    ),
                    diagnosis_analysis_ja="旧経路のReflectionによる候補別評価です。",
                    literature_basis_en="; ".join(getattr(old_result, "references", []) or []),
                    literature_basis_ja="提供された文献情報を旧経路のReflectionで参照しました。",
                    tool_considerations_en="Candidate-specific diagnostic-tool support was supplied to the legacy Reflection prompt.",
                    tool_considerations_ja="候補ごとの診断ツール情報を旧経路のReflectionプロンプトに渡しました。",
                    model_inference_en="Legacy candidate-specific Reflection judgment.",
                    model_inference_ja="旧経路の候補別Reflectionによる判断です。",
                    uncertainty_en="See the legacy Reflection analysis and references for limitations.",
                    uncertainty_ja="制限事項は旧経路のReflection分析と参照情報に記載されています。",
                    evidence_assessments=[],
                    evidence_ids=[entry.evidence_id for entry in state.get("evidence", []) or [] if entry.candidate_id == candidate.candidate_id],
                    literature_status="supported" if getattr(old_result, "references", []) else "insufficient",
                    retention_decision=getattr(old_result, "retention_decision", "uncertain"),
                    phenotype_fit=getattr(old_result, "phenotype_fit", "unknown"),
                    contradiction_status=getattr(old_result, "contradiction_status", "unknown"),
                    literature_assessment=getattr(old_result, "literature_assessment", "unavailable"),
                    decision_basis=getattr(old_result, "decision_basis", ""),
                )
                prompts[candidate.candidate_id] = prompt
            except Exception as exc:
                print(f"[LegacyReflectionBridge] {candidate.candidate_id} failed: {type(exc).__name__}: {exc}")
    return ReflectionOutputV2(ans=[answers[candidate.candidate_id] for candidate in candidates if candidate.candidate_id in answers]), "\n\n".join(prompts.values())


def legacy_final_v2(state):
    """Run the original Final prompt and project its selected diagnoses to v2."""
    from .finalDiagnosis import createFinalDiagnosis

    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    by_id, by_omim, by_name = _candidate_maps(candidates)
    old_state = _legacy_state(state, candidates)
    tentative = state.get("tentativeDiagnosis")
    reflection = state.get("reflection")
    old_state["tentativeDiagnosis"] = DiagnosisOutputV2ToLegacy(
        tentative, candidates
    )
    old_state["reflection"] = ReflectionOutputV2ToLegacy(
        reflection, candidates
    )
    result, prompt = createFinalDiagnosis(old_state)
    evidence = list(state.get("evidence", []) or [])
    selected = []
    seen = set()
    for item in getattr(result, "ans", []) or []:
        candidate = _find_candidate(item, by_omim, by_name)
        if candidate and candidate.candidate_id not in seen:
            selected.append((item, candidate))
            seen.add(candidate.candidate_id)
    if not selected:
        for item in getattr(tentative, "ans", [])[:5]:
            candidate = by_id.get(getattr(item, "candidate_id", None))
            if candidate:
                selected.append((item, candidate))
    answers = [_to_v2_diagnosis(item, candidate, rank, evidence) for rank, (item, candidate) in enumerate(selected[:5], 1)]
    return DiagnosisOutputV2(ans=answers, evidence=evidence), prompt


def DiagnosisOutputV2ToLegacy(output, candidates):
    items = []
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for item in getattr(output, "ans", []) or []:
        candidate = by_id.get(item.candidate_id)
        if candidate:
            items.append(_legacy_diagnosis(item, candidate))
    from ..state.state_types import DiagnosisOutput
    return DiagnosisOutput(ans=items, reference=None)


def ReflectionOutputV2ToLegacy(output, candidates):
    from ..state.state_types import ReflectionFormat, ReflectionOutput
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    items = []
    for item in getattr(output, "ans", []) or []:
        candidate = by_id.get(item.candidate_id)
        if candidate:
            items.append(ReflectionFormat(
                disease_name=candidate.disease_name,
                Correctness=bool(item.correctness),
                PatientSummary=item.patient_summary_en,
                DiagnosisAnalysis=item.diagnosis_analysis_en,
                references=[item.literature_basis_en] if item.literature_basis_en else [],
                retention_decision="retain" if item.correctness else "deprioritize",
                phenotype_fit="unknown",
                contradiction_status="unknown",
                literature_assessment=(
                    "supportive" if item.literature_status == "supported"
                    else "contradictory" if item.literature_status == "contradictory"
                    else "unavailable" if item.literature_status == "not_retrieved"
                    else "limited"
                ),
                decision_basis=item.uncertainty_en or item.model_inference_en or "",
            ))
    return ReflectionOutput(ans=items)
