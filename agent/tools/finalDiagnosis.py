import os
import re
import os
import time
import traceback
from langchain.schema import HumanMessage
from pydantic import BaseModel, Field
from typing_extensions import Optional
from ..state.state_types import (
    State,
    DiagnosisOutput,
    DiagnosisOutputV2,
    DiagnosisFormatV2,
    EvidenceItem,
    FinalDiagnosisGenerationOutput,
    FinalCandidateComparison,
    ReflectionOutputV2,
)
from ..llm.prompt import prompt_dict, build_prompt
from ..llm.llm_wrapper import (
    is_content_filter_error,
    suppress_known_responses_serializer_warnings,
)
from ..utils.response_serializer import omim_number
from ..utils.language_quality import repair_obvious_language_mixing
from .diagnosis import attach_diagnosis_references
from .candidate_metadata import canonical_omim_id, enrich_candidates, names_compatible
from .evidence_validation import validate_v2_identity_fields


INLINE_EVIDENCE_MARKER = re.compile(r"\[\[EVIDENCE:([^\]]+)\]\]")


class _CandidateComparisonItem(BaseModel):
    """Internal-only candidate comparison result used by FinalDiagnosisV2."""

    candidate_id: str
    disposition: str = Field(
        description="strong, retain, uncertain, or deprioritize"
    )
    rationale_en: str = ""
    uncertainty_en: str = ""


class _CandidateComparisonOutput(BaseModel):
    """Internal-only schema; never stored in State or external output."""

    reviews: list[_CandidateComparisonItem] = Field(default_factory=list)


def _candidate_evidence(candidate_id: str, evidence: list[EvidenceItem]) -> list[EvidenceItem]:
    return [item for item in evidence if item.candidate_id == candidate_id]


def _has_tool_top5_support(candidate) -> bool:
    for support in getattr(candidate, "tool_supports", []) or []:
        try:
            rank = int(getattr(support, "rank", None))
        except (TypeError, ValueError):
            continue
        if rank <= 5:
            return True
    return False


def _run_candidate_comparison(
    llm,
    *,
    patient_features: list[str],
    absent_features: list[str],
    candidate_pool_text: str,
    reflection_text: str,
    evidence: list[EvidenceItem],
) -> str:
    """Run an internal comparison pass without mutating State.

    The comparison is deliberately advisory. It is injected into the Final
    prompt as an additional evidence block, while the public output remains
    produced by ``FinalDiagnosisGenerationOutput``.
    """
    evidence_lines = []
    for item in evidence:
        claim = re.sub(r"\s+", " ", item.claim_en).strip()[:260]
        evidence_lines.append(
            f"{item.candidate_id} | support={item.support} | "
            f"type={item.evidence_type} | claim={claim}"
        )
    evidence_summary = "\n".join(evidence_lines) or "No validated candidate-specific Evidence was retrieved."
    prompt = f"""You are an internal differential-diagnosis comparison reviewer.
Do not produce the final diagnosis and do not invent candidates. Compare only the supplied candidates.
For each candidate, assess whether it should be strong, retained, uncertain, or deprioritized for a final Top-5 review.
Use patient-specific matches, explicit contradictions, tool modality and cross-tool agreement, Reflection, and supplied Evidence.
Missing literature, retrieval failure, and unreported facial findings are unknown, not contradictions.
Image-based facial support remains usable when facial findings are absent from the patient text.
Do not use provisional order as evidence. A tool rank is a soft signal, not an automatic decision.
Return one review for each supplied candidate_id and keep the rationale concise.

PATIENT_FEATURES: {', '.join(patient_features) or 'not provided'}
EXPLICITLY_ABSENT_FEATURES: {', '.join(absent_features) or 'not provided'}
CANDIDATE_POOL:
{candidate_pool_text}
REFLECTION:
{reflection_text}
EVIDENCE:
{evidence_summary}
"""
    try:
        with suppress_known_responses_serializer_warnings():
            result = llm.get_structured_llm(_CandidateComparisonOutput).invoke(
                [HumanMessage(content=prompt)]
            )
        if not isinstance(result, _CandidateComparisonOutput):
            result = _CandidateComparisonOutput.model_validate(result)
        allowed_ids = {
            line.split(" | ", 1)[0].strip()
            for line in candidate_pool_text.splitlines()
            if line.strip() and " | " in line
        }
        lines = []
        for review in result.reviews:
            if review.candidate_id not in allowed_ids:
                continue
            rationale = re.sub(r"\s+", " ", review.rationale_en).strip()
            uncertainty = re.sub(r"\s+", " ", review.uncertainty_en).strip()
            line = f"{review.candidate_id} | disposition={review.disposition}"
            if rationale:
                line += f" | rationale={rationale[:500]}"
            if uncertainty:
                line += f" | uncertainty={uncertainty[:300]}"
            lines.append(line)
        return "\n".join(lines) or "Comparison pass returned no usable candidate reviews."
    except Exception as exc:
        print(f"[FinalDiagnosisV2] candidate comparison unavailable: {type(exc).__name__}: {exc}")
        return "Candidate comparison was unavailable; evaluate the supplied candidate pool directly."


def _is_explicit_external_contradiction(item: EvidenceItem) -> bool:
    """Only candidate-specific phenotype mismatch is a ranking contradiction."""
    return item.support == "contradicts" and item.evidence_type == "phenotype_mismatch"


def _evidence_status(items: list[EvidenceItem], candidate_sources=()) -> str:
    if any(item.support == "supports" for item in items):
        return "supported"
    if any(_is_explicit_external_contradiction(item) for item in items):
        return "contradictory"
    # No usable claim after retrieving a candidate-matched source is different
    # from retrieving no source in this run. Neither status is a negative
    # clinical finding.
    return "insufficient" if items or list(candidate_sources) else "not_retrieved"


def _pcf_rank_one_candidate(candidates):
    """Find the PubCaseFinder rank-1 candidate without forcing its final rank."""
    for candidate in candidates:
        for support in getattr(candidate, "tool_supports", []) or []:
            if str(getattr(support, "tool", "")).lower() != "pubcasefinder":
                continue
            try:
                rank = int(getattr(support, "rank", None))
            except (TypeError, ValueError):
                continue
            if rank == 1:
                return candidate
    return None


def _select_retained_tentative_items(tentative_items, reflection_by_id, candidates):
    """Build a conservative fallback differential when final generation fails.

    This helper is intentionally used only by the no-LLM/error fallback. The
    normal FinalDiagnosis path lets the model compare the complete candidate
    pool and determine the final order; it must not replace that comparison
    with a deterministic tentative-rank ordering.
    """
    positive = [
        item for item in tentative_items
        if getattr(reflection_by_id.get(item.candidate_id), "correctness", False)
    ]
    candidate_by_id = {item.candidate_id: item for item in tentative_items}
    anchor_ids: set[str] = set()
    anchor_rank: dict[str, tuple[int, int]] = {}
    for candidate in candidates:
        candidate_id = getattr(candidate, "candidate_id", None)
        if not candidate_id or candidate_id not in candidate_by_id:
            continue
        rank_one_tools = []
        best_rank = 999
        for support in getattr(candidate, "tool_supports", []) or []:
            try:
                rank = int(getattr(support, "rank", None))
            except (TypeError, ValueError):
                continue
            best_rank = min(best_rank, rank)
            if rank == 1:
                rank_one_tools.append(str(getattr(support, "tool", "")))
        if rank_one_tools:
            anchor_ids.add(candidate_id)
            anchor_rank[candidate_id] = (-len(rank_one_tools), best_rank)

    # Fallback-only protection: retain cross-tool rank-1 candidates and
    # Reflection-positive candidates so an infrastructure failure does not
    # erase useful hypotheses. This is not a production ranking policy.
    anchors = [
        candidate_by_id[candidate_id]
        for candidate_id in sorted(anchor_ids, key=lambda value: anchor_rank[value])
    ]
    selected: list = []
    selected_ids: set[str] = set()
    for item in anchors + positive:
        if item.candidate_id in selected_ids:
            continue
        selected.append(item)
        selected_ids.add(item.candidate_id)
        if len(selected) >= 5:
            break
    return selected


def _fallback_description(
    disease_name: str,
    patient_features: list[str],
    evidence: list[EvidenceItem],
) -> tuple[str, str]:
    """Build an auditable long-form fallback when final generation fails."""
    feature_text = ", ".join(patient_features[:8]) or "the supplied phenotype"
    evidence_en = []
    evidence_ja = []
    for item in evidence[:5]:
        marker = f"[[EVIDENCE:{item.evidence_id}]]"
        evidence_en.append(f"{item.claim_en} {marker}")
        evidence_ja.append(f"{item.claim_ja} {marker}")

    if evidence_en:
        joined_en = " ".join(evidence_en)
        joined_ja = " ".join(evidence_ja)
        description_en = (
            f"The patient presents with {feature_text}. The retrieved literature for "
            f"{disease_name} reports the following disease-specific findings: {joined_en} "
            "These findings provide literature-based support for phenotypic similarity, "
            "but they do not by themselves establish a molecular diagnosis or prove that "
            "all disease features are present in this patient."
        )
        description_ja = (
            f"患者には{feature_text}が認められます。{disease_name}について取得された文献では、"
            f"次の疾患特異的所見が報告されています。{joined_ja} "
            "これらは表現型の類似性を文献に基づいて支持しますが、これだけで分子診断を確定したり、"
            "疾患の全所見が患者に存在すると判断したりすることはできません。"
        )
        return description_en, description_ja

    return (
        f"No validated literature Evidence is available for {disease_name} in this run. "
        "This does not establish that no relevant literature exists; the candidate remains a differential hypothesis based on the supplied phenotype and diagnostic-tool signals.",
        f"この実行では{disease_name}について検証済みの文献Evidenceを確認できませんでした。"
        "これは関連文献が存在しないことを意味しません。候補は、提供された表現型と診断ツールの情報に基づく鑑別仮説として扱います。",
    )


def _fill_fallback_provenance(
    item: DiagnosisFormatV2,
    candidate,
    evidence: list[EvidenceItem],
) -> DiagnosisFormatV2:
    """Keep fallback output explicit about evidence, tools, inference, and uncertainty."""
    candidate_items = _candidate_evidence(item.candidate_id, evidence)
    claims_en = [entry.claim_en for entry in candidate_items if entry.support in {"supports", "contradicts"}]
    claims_ja = [entry.claim_ja for entry in candidate_items if entry.support in {"supports", "contradicts"}]
    supports = getattr(candidate, "tool_supports", []) if candidate is not None else []
    tool_summary = ", ".join(
        f"{support.tool} rank={support.rank}"
        for support in supports
        if support.rank is not None
    ) or "no diagnostic-tool ranking was available"
    if not item.literature_basis_en:
        item.literature_basis_en = " ".join(claims_en) if claims_en else (
            "No candidate-matched literature claim was validated in this run."
        )
    if not item.literature_basis_ja:
        item.literature_basis_ja = " ".join(claims_ja) if claims_ja else (
            "この実行では候補に対応する文献主張を検証できませんでした。"
        )
    if not item.tool_considerations_en:
        item.tool_considerations_en = f"Diagnostic-tool signals considered: {tool_summary}."
    if not item.tool_considerations_ja:
        item.tool_considerations_ja = f"考慮した診断ツールの情報: {tool_summary}。"
    if not item.model_inference_en:
        item.model_inference_en = (
            "Model inference: the final ranking combines the supplied phenotype, tool signals, and validated Evidence; it is not itself a literature fact."
        )
    if not item.model_inference_ja:
        item.model_inference_ja = (
            "モデル推論: 最終順位は提供された表現型、ツール情報、検証済みEvidenceを統合した推論であり、それ自体が文献事実ではありません。"
        )
    if not item.uncertainty_en:
        item.uncertainty_en = (
            "Uncertainty: this fallback does not establish a molecular diagnosis, and retrieval or patient-data limitations may remain."
        )
    if not item.uncertainty_ja:
        item.uncertainty_ja = (
            "不確実性: このフォールバック結果は分子診断を確定するものではなく、文献取得または患者情報の不足が残る可能性があります。"
        )
    return item


def _apply_evidence_contract(
    item: DiagnosisFormatV2,
    evidence: list[EvidenceItem],
    patient_features: list[str],
    sources=(),
) -> DiagnosisFormatV2:
    """Keep final descriptions, Evidence IDs, and inline markers consistent."""
    candidate_items = _candidate_evidence(item.candidate_id, evidence)
    candidate_sources = [
        source for source in sources
        if source.source_type == "literature"
        and item.candidate_id in (source.candidate_ids or [])
    ]
    allowed = {evidence_item.evidence_id for evidence_item in candidate_items}

    def keep_valid_markers(text: str) -> str:
        return INLINE_EVIDENCE_MARKER.sub(
            lambda match: match.group(0) if match.group(1) in allowed else "",
            text or "",
        )

    item.description_en = keep_valid_markers(item.description_en)
    item.description_ja = keep_valid_markers(item.description_ja)
    marker_ids = {
        marker_id
        for text in (item.description_en, item.description_ja)
        for marker_id in INLINE_EVIDENCE_MARKER.findall(text or "")
        if marker_id in allowed
    }
    requested_ids = list(dict.fromkeys(
        evidence_id for evidence_id in item.evidence_ids if evidence_id in allowed
    ))

    # Never attach a citation to the end of an unrelated explanation. If the
    # model selected an Evidence ID but omitted its marker, repair it only
    # when that Evidence's exact bilingual claim occurs in both descriptions.
    evidence_by_id = {entry.evidence_id: entry for entry in candidate_items}
    for evidence_id in dict.fromkeys(requested_ids + sorted(marker_ids)):
        evidence_item = evidence_by_id.get(evidence_id)
        if evidence_item is None:
            continue
        marker = f"[[EVIDENCE:{evidence_id}]]"
        claim_en = evidence_item.claim_en.strip()
        claim_ja = evidence_item.claim_ja.strip()
        if claim_en and claim_en in item.description_en and marker not in item.description_en:
            item.description_en = item.description_en.replace(
                claim_en, f"{claim_en} {marker}", 1
            )
        if claim_ja and claim_ja in item.description_ja and marker not in item.description_ja:
            item.description_ja = item.description_ja.replace(
                claim_ja, f"{claim_ja} {marker}", 1
            )

    # Keep the bilingual descriptions and trace list in lockstep. Markers
    # present in only one language are not a valid public citation pair.
    en_markers = set(INLINE_EVIDENCE_MARKER.findall(item.description_en))
    ja_markers = set(INLINE_EVIDENCE_MARKER.findall(item.description_ja))
    paired_markers = en_markers & ja_markers & allowed
    for evidence_id in (en_markers | ja_markers) - paired_markers:
        marker = f"[[EVIDENCE:{evidence_id}]]"
        item.description_en = item.description_en.replace(marker, "")
        item.description_ja = item.description_ja.replace(marker, "")
    evidence_ids = [
        evidence_item.evidence_id
        for evidence_item in candidate_items
        if evidence_item.evidence_id in paired_markers
    ]

    if evidence_ids:
        selected_items = [evidence_by_id[value] for value in evidence_ids]
        item.literature_status = _evidence_status(
            selected_items,
            candidate_sources,
        )
    else:
        item.literature_status = _evidence_status([], candidate_sources)

    item.evidence_ids = evidence_ids
    return item


def _repair_final_generation(
    result: FinalDiagnosisGenerationOutput,
    authoritative_candidates: dict[str, object],
    evidence: list[EvidenceItem],
) -> tuple[FinalDiagnosisGenerationOutput | None, list[str], list[str]]:
    """Repair safe structured-output drift before resorting to fallback.

    The model is allowed to write prose, but candidate identity belongs to the
    application.  Rank gaps, stale disease labels/OMIM formatting, and
    candidate-mismatched Evidence IDs are deterministic normalization issues;
    they should not discard an otherwise usable Final result.  Unknown or
    duplicate candidate IDs are different: there is no safe way to infer which
    candidate the model intended, so those cases remain fallback conditions.
    """
    items = list(getattr(result, "ans", []) or [])
    if not items:
        return None, [], ["Final diagnosis returned no candidates."]
    if len(items) > 5:
        return None, [], ["Final diagnosis returned more than five candidates."]

    candidate_ids = [getattr(item, "candidate_id", None) for item in items]
    unknown = sorted({candidate_id for candidate_id in candidate_ids if candidate_id not in authoritative_candidates})
    duplicates = sorted({candidate_id for candidate_id in candidate_ids if candidate_ids.count(candidate_id) > 1})
    fatal_errors = []
    if unknown:
        fatal_errors.append(f"Unknown candidate_id: {unknown}")
    if duplicates:
        fatal_errors.append(f"Duplicate candidate_id values: {duplicates}")
    if fatal_errors:
        return None, [], fatal_errors

    repaired = result.model_copy(deep=True)
    notes: list[str] = []
    evidence_by_candidate: dict[str, set[str]] = {}
    for evidence_item in evidence:
        evidence_by_candidate.setdefault(evidence_item.candidate_id, set()).add(
            evidence_item.evidence_id
        )

    for item in repaired.ans:
        candidate = authoritative_candidates[item.candidate_id]
        expected_omim = canonical_omim_id(getattr(candidate, "OMIM_id", None))
        actual_omim = canonical_omim_id(item.OMIM_id)
        if actual_omim != expected_omim:
            notes.append(f"canonicalized OMIM_id for {item.candidate_id}")
            item.OMIM_id = expected_omim
        else:
            # Also normalize presentation such as a bare six-digit OMIM value.
            item.OMIM_id = expected_omim

        expected_name = str(getattr(candidate, "disease_name", "") or "").strip()
        # The post-repair validator intentionally checks the canonical
        # candidate title, not aliases.  Normalize aliases such as
        # ``STUVE-WIEDEMANN SYNDROME`` to the authoritative title here so a
        # harmless model naming variant cannot force fallback.
        if expected_name and not names_compatible(item.disease_name_en, expected_name):
            notes.append(f"canonicalized disease_name_en for {item.candidate_id}")
            item.disease_name_en = expected_name
        if not str(item.disease_name_ja or "").strip():
            item.disease_name_ja = expected_name or item.disease_name_en

        allowed_evidence = evidence_by_candidate.get(item.candidate_id, set())
        filtered_evidence_ids = [
            evidence_id
            for evidence_id in item.evidence_ids
            if evidence_id in allowed_evidence
        ]
        if filtered_evidence_ids != list(item.evidence_ids):
            notes.append(f"filtered invalid evidence_ids for {item.candidate_id}")
            item.evidence_ids = filtered_evidence_ids

    original_ranks = [item.rank for item in repaired.ans]
    normalized_ranks = list(range(1, len(repaired.ans) + 1))
    if original_ranks != normalized_ranks:
        notes.append("renumbered Final diagnosis ranks")
    for rank, item in enumerate(repaired.ans, 1):
        item.rank = rank

    remaining_errors = validate_v2_identity_fields(
        repaired, list(authoritative_candidates.values())
    )
    if remaining_errors:
        return None, notes, remaining_errors
    return repaired, notes, []


def _is_content_filter_error(error: Exception) -> bool:
    return is_content_filter_error(error)


def _is_retryable_final_error(error: Exception) -> bool:
    if _is_content_filter_error(error):
        return False
    message = str(error).lower()
    markers = [
        "timeout",
        "timed out",
        "rate limit",
        "too many requests",
        "temporarily unavailable",
        "connection",
        "server error",
        "service unavailable",
        "gateway",
    ]
    return any(marker in message for marker in markers)


def _truncate_text(text: str, limit: int = 500) -> str:
    if not text:
        return ""
    text = str(text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _format_final_tool_support(support) -> str:
    """Format soft tool signals without presenting them as citations."""
    tool_roles = {
        "pubcasefinder": "phenotype/database similarity and published-case retrieval",
        "gestaltmatcher": "facial-image gestalt similarity",
        "phenotypesearch": "HPO phenotype similarity",
        "zeroshot": "patient-level language-model hypothesis generation",
        "phenobrain": "phenotype-based disease retrieval",
    }
    tool = getattr(support, "tool", "UnknownTool")
    rank = getattr(support, "rank", "N/A")
    score = getattr(support, "score", None)
    score_text = f",score={score:.3f}" if isinstance(score, (int, float)) else ""
    note = re.sub(r"\s+", " ", str(getattr(support, "note", "") or "")).strip()
    if len(note) > 320:
        note = note[:317].rstrip() + "..."
    note_text = f",note={note}" if note else ""
    role = tool_roles.get(str(tool).lower(), "diagnostic candidate retrieval")
    return f"{tool}:rank={rank}{score_text},role={role}{note_text}"


def _final_request_timeout_seconds() -> float:
    return float(os.getenv("FINAL_DIAGNOSIS_REQUEST_TIMEOUT_SECONDS", "240"))


def _final_retry_wait_seconds() -> float:
    return float(os.getenv("FINAL_DIAGNOSIS_RETRY_WAIT_SECONDS", "30"))


def _format_tentative_diagnosis(tentative_result, compact: bool = False) -> str:
    if tentative_result is None or not hasattr(tentative_result, "ans"):
        return ""

    lines = []
    for i, item in enumerate(tentative_result.ans):
        if compact:
            lines.append(
                f"{i+1}. {item.disease_name} (Rank: {item.rank}, OMIM: {omim_number(item.OMIM_id) or 'N/A'})"
            )
        else:
            lines.append(
                f"{i+1}. {item.disease_name} (Rank: {item.rank})\n"
                f"Description: {item.description}\n"
                f"References: {'; '.join(getattr(item, 'reference', []) or [])}"
            )

    tentative_result_str = "\n".join(lines)
    if not compact and hasattr(tentative_result, "reference") and tentative_result.reference:
        tentative_result_str += f"\n[DiagnosisOutput Reference]: {tentative_result.reference}"
    return tentative_result_str


def _format_reflection(judgements, compact: bool = False) -> str:
    if judgements is None or not hasattr(judgements, "ans"):
        return ""

    judgements_list = []
    for i, item in enumerate(judgements.ans):
        if compact:
            judgement_entry = (
                f"{i+1}. {getattr(item, 'disease_name', '')}\n"
                f"Correctness: {getattr(item, 'Correctness', '')}\n"
                f"PatientSummary: {_truncate_text(getattr(item, 'PatientSummary', ''), 300)}\n"
                f"DiagnosisAnalysis: {_truncate_text(getattr(item, 'DiagnosisAnalysis', ''), 500)}"
                f"\nRetentionDecision: {getattr(item, 'retention_decision', 'unknown')}"
                f"\nPhenotypeFit: {getattr(item, 'phenotype_fit', 'unknown')}"
                f"\nContradictionStatus: {getattr(item, 'contradiction_status', 'unknown')}"
                f"\nLiteratureAssessment: {getattr(item, 'literature_assessment', 'unavailable')}"
                f"\nDecisionBasis: {_truncate_text(getattr(item, 'decision_basis', ''), 300)}"
            )
        else:
            judgement_entry = (
                f"{i+1}. {getattr(item, 'disease_name', '')}\n"
                f"Correctness: {getattr(item, 'Correctness', '')}\n"
                f"PatientSummary: {getattr(item, 'PatientSummary', '')}\n"
                f"DiagnosisAnalysis: {getattr(item, 'DiagnosisAnalysis', '')}\n"
                f"RetentionDecision: {getattr(item, 'retention_decision', 'unknown')}\n"
                f"PhenotypeFit: {getattr(item, 'phenotype_fit', 'unknown')}\n"
                f"ContradictionStatus: {getattr(item, 'contradiction_status', 'unknown')}\n"
                f"LiteratureAssessment: {getattr(item, 'literature_assessment', 'unavailable')}\n"
                f"DecisionBasis: {getattr(item, 'decision_basis', '')}"
            )
        judgements_list.append(judgement_entry)

    judgements_str = "\n\n".join(judgements_list)
    return judgements_str


def _format_candidate_comparison(tentative_result, judgements, state, compact: bool = False) -> str:
    """Build one comparable, candidate-aligned view for Final.

    Legacy Final historically received Tentative and Reflection as separate
    prose blocks.  Keep those blocks for compatibility, but add a normalized
    row per candidate so the model can compare the same fields across all
    candidates and re-check candidate-matched external information.
    """
    if tentative_result is None or not hasattr(tentative_result, "ans"):
        return "No candidate comparison data available."
    reflections = {
        str(getattr(item, "disease_name", "")).strip().casefold(): item
        for item in (getattr(judgements, "ans", []) or [])
    }
    memory = list(state.get("memory", []) or [])
    merged_candidates = list(state.get("mergedDiseaseCandidates", []) or [])

    def candidate_metadata(item):
        item_omim = omim_number(getattr(item, "OMIM_id", None))
        item_name = str(getattr(item, "disease_name", "") or "").strip().casefold()
        for candidate in merged_candidates:
            candidate_omim = omim_number(
                candidate.get("OMIM_id") if isinstance(candidate, dict) else getattr(candidate, "OMIM_id", None)
            )
            candidate_name = str(
                candidate.get("disease_name", "") if isinstance(candidate, dict)
                else getattr(candidate, "disease_name", "")
            ).strip().casefold()
            if (item_omim and candidate_omim == item_omim) or (
                item_name and candidate_name == item_name
            ):
                return candidate
        return None

    def candidate_value(candidate, key, default=None):
        if candidate is None:
            return default
        return candidate.get(key, default) if isinstance(candidate, dict) else getattr(candidate, key, default)

    rows = []
    for item in tentative_result.ans:
        name = str(getattr(item, "disease_name", "") or "").strip()
        reflection = reflections.get(name.casefold())
        identity = str(getattr(item, "OMIM_id", None) or "N/A")
        candidate = candidate_metadata(item)
        candidate_id = candidate_value(candidate, "candidate_id") or identity
        supports = candidate_value(candidate, "tool_supports") or candidate_value(candidate, "tool_rankings") or []
        tool_summary = []
        for support in supports:
            tool = support.get("tool", "UnknownTool") if isinstance(support, dict) else getattr(support, "tool", "UnknownTool")
            rank = support.get("rank", "N/A") if isinstance(support, dict) else getattr(support, "rank", "N/A")
            score = support.get("score") if isinstance(support, dict) else getattr(support, "score", None)
            tool_summary.append(f"{tool}:rank={rank}" + (f",score={score}" if score is not None else ""))
        tentative_description = re.sub(
            r"\s+", " ", str(getattr(item, "description", "") or "")
        ).strip()[:700]
        reflection_basis = (
            re.sub(r"\s+", " ", str(getattr(reflection, "decision_basis", "") or "")).strip()[:500]
            if reflection
            else "not available"
        )
        matched_sources = []
        matched_statuses = []
        source_chars = max(1000, int(os.getenv("FINAL_EXTERNAL_SOURCE_MAX_CHARS", "6000")))
        total_source_chars = max(2000, int(os.getenv("FINAL_EXTERNAL_SOURCE_TOTAL_CHARS", "16000")))
        used_source_chars = 0
        for source in memory:
            if source.get("include_in_llm") is False:
                continue
            source_name = str(source.get("disease_name", "") or "").strip()
            source_omim = str(source.get("OMIM_id", "") or "").strip()
            same_omim = (
                identity != "N/A"
                and source_omim
                and omim_number(source_omim) == omim_number(identity)
            )
            if same_omim or (
                source_name and source_name.casefold() == name.casefold()
            ):
                title = str(source.get("title", "") or "").strip()
                content = re.sub(r"\s+", " ", str(source.get("content", "") or "")).strip()
                provider = str(source.get("provider") or source.get("source", "") or "unknown")
                status = str(source.get("retrieval_status") or source.get("status") or "retrieved")
                matched_statuses.append(f"{provider}:{status}")
                if used_source_chars >= total_source_chars:
                    continue
                remaining = total_source_chars - used_source_chars
                excerpt = content[:min(source_chars, remaining)]
                if len(content) > len(excerpt):
                    excerpt += " [source content truncated for Final input]"
                matched_sources.append(
                    "\n".join([
                        f"[{provider}]",
                        f"Title: {title or 'Untitled source'}",
                        f"URL: {source.get('url', '')}",
                        f"Retrieval status: {status}",
                        f"Provider content:\n{excerpt}",
                    ])
                )
                used_source_chars += len(excerpt)
        external_status = "retrieved_identity_matched" if matched_sources else "not_retrieved_or_identity_unmatched"
        rows.append(
            "\n".join([
                f"Candidate: {name} | CandidateID: {candidate_id} | OMIM: {identity} | TentativeRank: {getattr(item, 'rank', 'N/A')}",
                f"ToolSupport: {', '.join(tool_summary) or 'not available'} | ConsensusCount: {candidate_value(candidate, 'consensus_count', 0)} | BestToolRank: {candidate_value(candidate, 'best_rank', 'N/A')}",
                f"TentativeDescription: {tentative_description}",
                f"ReflectionCorrectness: {getattr(reflection, 'Correctness', 'unknown') if reflection else 'unknown'}",
                f"ReflectionDecision: {getattr(reflection, 'retention_decision', 'unknown') if reflection else 'unknown'}",
                f"PhenotypeFit: {getattr(reflection, 'phenotype_fit', 'unknown') if reflection else 'unknown'}",
                f"ContradictionStatus: {getattr(reflection, 'contradiction_status', 'unknown') if reflection else 'unknown'}",
                f"LiteratureAssessment: {getattr(reflection, 'literature_assessment', 'unavailable') if reflection else 'unavailable'}",
                f"ReflectionBasis: {reflection_basis}",
                f"ExternalRetrievalStatus: {external_status}",
                "ExternalProviderStatus: " + (", ".join(matched_statuses) if matched_statuses else "unknown"),
                "CandidateMatchedExternalInformation:\n" + ("\n\n".join(matched_sources) if matched_sources else "not retrieved or not identity-matched"),
            ])
        )
    return "\n\n".join(rows) or "No candidate comparison data available."


def _build_final_prompt(
    present_hpo,
    absent_hpo,
    use_absent_hpo,
    onset,
    sex,
    similar_case_detailed_str,
    tentative_result_str,
    judgements_str,
    candidate_comparison_str,
) -> str:
    prompt_template = prompt_dict["final_diagnosis_prompt"]
    inputs = {
        "present_hpo": present_hpo,
        "absent_hpo": absent_hpo,
        "use_absentHPO": use_absent_hpo,
        "onset": onset if onset else "Unknown",
        "sex": sex if sex else "Unknown",
        "similar_case_detailed": similar_case_detailed_str,
        "tentative_result": tentative_result_str,
        "judgements": judgements_str,
        "candidate_comparison": candidate_comparison_str,
    }
    return build_prompt(prompt_template, inputs)


def _ensure_candidate_comparison(result, tentative_result, judgements):
    """Ensure every candidate has an auditable Final disposition.

    The LLM is asked to provide patient-specific reasons. This post-pass only
    fills missing rows so a malformed response cannot silently hide dropped
    candidates; it never changes the generated ranking.
    """
    if result is None or not hasattr(result, "candidate_comparisons"):
        return result
    allowed_names = {
        str(getattr(item, "disease_name", "")).strip().casefold()
        for item in (getattr(tentative_result, "ans", []) or [])
    }
    # Never preserve a comparison row for a disease that was not supplied to
    # Final. This prevents hallucinated audit rows from looking authoritative.
    rows = [
        item for item in (result.candidate_comparisons or [])
        if str(getattr(item, "disease_name", "")).strip().casefold() in allowed_names
    ]
    existing = {
        str(getattr(item, "disease_name", "")).strip().casefold()
        for item in rows
    }
    reflection_by_name = {
        str(getattr(item, "disease_name", "")).strip().casefold(): item
        for item in (getattr(judgements, "ans", []) or [])
    }
    selected_names = {
        str(getattr(item, "disease_name", "")).strip().casefold()
        for item in (getattr(result, "ans", []) or [])
    }
    for item in getattr(tentative_result, "ans", []) or []:
        name = str(getattr(item, "disease_name", "") or "").strip()
        key = name.casefold()
        if not name or key in existing:
            continue
        reflection = reflection_by_name.get(key)
        candidate_id = str(getattr(item, "OMIM_id", None) or "") or None
        if key in selected_names:
            decision = "selected"
            reason = "Selected in the Final differential; detailed comparison rationale was not returned."
            final_rank = next(
                (getattr(selected, "rank", None) for selected in result.ans
                 if str(getattr(selected, "disease_name", "")).strip().casefold() == key),
                None,
            )
        else:
            decision = "uncertain"
            reason = "Candidate was supplied for comparison but Final did not return a candidate-specific disposition."
            final_rank = None
        rows.append(FinalCandidateComparison(
            candidate_id=candidate_id,
            disease_name=name,
            decision=decision,
            final_rank=final_rank,
            reflection_correctness=getattr(reflection, "Correctness", None) if reflection else None,
            reason=reason,
        ))
        existing.add(key)
    result.candidate_comparisons = rows
    return result


def _invoke_final_with_retry(llm, prompt: str, attempt_name: str):
    messages = [HumanMessage(content=prompt)]
    retry_wait_seconds = _final_retry_wait_seconds()
    retry_count = 0
    while True:
        try:
            temp_llm = llm.get_temp_llm_with_max_tokens(
                llm.default_max_tokens,
                timeout_seconds=_final_request_timeout_seconds(),
            )
            structured_llm = temp_llm.with_structured_output(DiagnosisOutput)
            return llm.invoke_with_content_filter_retry(
                structured_llm,
                messages,
                context=f"FinalDiagnosis:{attempt_name}",
            )
        except Exception as e:
            if not _is_retryable_final_error(e):
                raise
            retry_count += 1
            print(
                f"[FinalDiagnosis] Retryable Azure error on {attempt_name} prompt "
                f"({type(e).__name__}: {e}). "
                f"Retry #{retry_count} after {retry_wait_seconds:.1f}s."
            )
            time.sleep(retry_wait_seconds)


def _run_1120_final_reasoning(state: State) -> Optional[DiagnosisOutput]:
    """
    Generate FinalDiagnosis using State, prompt, and DiagnosisOutput
    """
   
    hpo_dict = state.get("hpoDict", {})
    absent_hpo_dict = state.get("absentHpoDict", {}) 
    use_absent_hpo = state.get("use_absentHPO", False)
    similar_case_detailed = state.get("clinicalText", "")
    tentative_result = state.get("tentativeDiagnosis", None)
    judgements = state.get("reflection", None)
    onset=state.get("onset", "Unknown")
    sex=state.get("sex", "Unknown")
    llm = state.get("llm")

    if not llm:
        print("LLM instance not found in state.")
        return None, None

    present_hpo = ", ".join([v for k, v in hpo_dict.items()]) if hpo_dict else ""
    absent_hpo = (
        ", ".join([v for k, v in (absent_hpo_dict or {}).items() if v])
        if use_absent_hpo and absent_hpo_dict
        else ""
    )

    # If memory (similar_case_detailed) is a list, join as string
    if isinstance(similar_case_detailed, list):
        similar_case_detailed_str = "\n".join([str(item) for item in similar_case_detailed])
    else:
        similar_case_detailed_str = str(similar_case_detailed)

    attempts = [
        (
            "full",
            _format_tentative_diagnosis(tentative_result, compact=False),
            _format_reflection(judgements, compact=False),
            similar_case_detailed_str,
            _format_candidate_comparison(tentative_result, judgements, state, compact=False),
        ),
        (
            "compact_without_raw_references",
            _format_tentative_diagnosis(tentative_result, compact=True),
            _format_reflection(judgements, compact=True),
            "",
            _format_candidate_comparison(tentative_result, judgements, state, compact=True),
        ),
        (
            "minimal_tentative_only",
            _format_tentative_diagnosis(tentative_result, compact=True),
            "Reflection details were omitted because a previous final-diagnosis prompt was blocked by the content filter.",
            "",
            _format_candidate_comparison(tentative_result, judgements, state, compact=True),
        ),
    ]

    last_prompt = ""
    for attempt_name, tentative_text, judgement_text, similar_case_text, comparison_text in attempts:
        prompt = _build_final_prompt(
            present_hpo=present_hpo,
            absent_hpo=absent_hpo,
            use_absent_hpo=use_absent_hpo,
            onset=onset,
            sex=sex,
            similar_case_detailed_str=similar_case_text,
            tentative_result_str=tentative_text,
            judgements_str=judgement_text,
            candidate_comparison_str=comparison_text,
        )
        last_prompt = prompt
        try:
            if attempt_name != "full":
                print(f"[FinalDiagnosis] Retrying with {attempt_name} prompt.")
            result = attach_diagnosis_references(
                _invoke_final_with_retry(llm, prompt, attempt_name),
                source_records=(state.get("webresources", []) or []) + (state.get("memory", []) or []),
            )
            result = _ensure_candidate_comparison(result, tentative_result, judgements)
            return result, prompt
        except Exception as e:
            if _is_content_filter_error(e) and attempt_name != attempts[-1][0]:
                print(f"[FinalDiagnosis] Content filter triggered on {attempt_name} prompt. Retrying with less detail.")
                continue
            if _is_content_filter_error(e):
                print("[FinalDiagnosis] Content filter triggered on all retry prompts. Falling back to tentative diagnosis.")
                if tentative_result is not None and hasattr(tentative_result, "ans"):
                    tentative_result.reference = (
                        (tentative_result.reference or "")
                        + "\n[Fallback] Final diagnosis LLM call was blocked by Azure content filter; "
                        "tentative diagnosis was used as finalDiagnosis."
                    ).strip()
                    tentative_result = _ensure_candidate_comparison(
                        tentative_result, tentative_result, judgements
                    )
                    return tentative_result, prompt
                return DiagnosisOutput(
                    ans=[],
                    reference="Final diagnosis LLM call was blocked by Azure content filter.",
                ), prompt
            raise

    return None, last_prompt


def createFinalDiagnosis(state: State) -> Optional[DiagnosisOutput]:
    """Legacy graph entry point for the shared 1120 Final reasoning core."""
    return _run_1120_final_reasoning(state)


def createFinalDiagnosisV2_legacy_complex(state: State) -> tuple[DiagnosisOutputV2 | None, str]:
    """Generate the final bilingual diagnosis from tentative output and Evidence."""
    tentative = state.get("tentativeDiagnosis")
    reflection = state.get("reflection")
    evidence = list(state.get("evidence", []) or [])
    sources = list(state.get("sources", []) or [])
    llm = state.get("llm")
    if tentative is None or not hasattr(tentative, "ans"):
        return DiagnosisOutputV2(ans=[], evidence=evidence), ""

    tentative_items = [item for item in tentative.ans if isinstance(item, DiagnosisFormatV2)]
    if not tentative_items:
        return DiagnosisOutputV2(ans=[], evidence=evidence), ""

    patient_features = list((state.get("hpoDict", {}) or {}).values())
    reflection_by_id = {
        item.candidate_id: item
        for item in (getattr(reflection, "ans", []) or [])
    }

    def fallback() -> DiagnosisOutputV2:
        answers = []
        # The internal tentative differential may now contain every merged
        # candidate; the public final differential remains capped at five.
        merged_candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
        reflection_positive = _select_retained_tentative_items(
            tentative_items,
            reflection_by_id,
            merged_candidates,
        )
        retained_ids = {item.candidate_id for item in reflection_positive}
        fallback_items = reflection_positive + [
            item for item in tentative_items if item.candidate_id not in retained_ids
        ][: max(0, 5 - len(reflection_positive))]
        for original in fallback_items:
            item = original.model_copy(deep=True)
            candidate = next(
                (
                    candidate
                    for candidate in enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
                    if candidate.candidate_id == item.candidate_id
                ),
                None,
            )
            if candidate is not None:
                item.OMIM_id = canonical_omim_id(candidate.OMIM_id)
                if not names_compatible(
                    item.disease_name_en,
                    candidate.disease_name,
                    getattr(candidate, "synonyms", []) or [],
                ):
                    item.disease_name_en = candidate.disease_name
                if not str(item.disease_name_ja or "").strip():
                    item.disease_name_ja = candidate.disease_name
            candidate_items = _candidate_evidence(item.candidate_id, evidence)
            item.description_en, item.description_ja = _fallback_description(
                item.disease_name_en,
                patient_features,
                candidate_items,
            )
            item = _apply_evidence_contract(item, evidence, patient_features, sources)
            item = _fill_fallback_provenance(item, candidate, evidence)
            answers.append(item)
        for rank, item in enumerate(answers, 1):
            item.rank = rank
        return DiagnosisOutputV2(ans=answers, evidence=evidence)

    if not llm:
        return fallback(), ""

    evidence_text = "\n".join(
        f"{item.evidence_id} | candidate={item.candidate_id} | "
        f"source={next((source.identifier or source.title for source in sources if source.source_id == item.source_id), 'unknown')} | "
        f"support={item.support} | "
        f"confidence={item.confidence} | EN={item.claim_en} | JA={item.claim_ja} | "
        f"excerpt={item.excerpt}"
        for item in evidence
    ) or "No validated Evidence"
    reflection_text = "\n".join(
        f"{item.candidate_id} | correctness={item.correctness} | status={item.literature_status} | "
        f"EN={item.diagnosis_analysis_en} | JA={item.diagnosis_analysis_ja} | "
        f"evidence={item.evidence_ids} | assessments="
        f"{[(assessment.evidence_id, assessment.relevance, assessment.supports_patient) for assessment in item.evidence_assessments]}"
        for item in (getattr(reflection, "ans", []) or [])
        if isinstance(item, object)
    ) or "No Reflection output"
    tentative_text = "\n".join(
        f"initial_tentative_order={index} | {item.candidate_id} | {item.disease_name_en}"
        for index, item in enumerate(tentative_items, 1)
    )
    merged_candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    candidates_by_id = {candidate.candidate_id: candidate for candidate in merged_candidates}
    tool_support_text = "\n".join(
        f"{item.candidate_id} | consensus_count={getattr(candidates_by_id.get(item.candidate_id), 'consensus_count', 0)} | "
        f"best_tool_rank={getattr(candidates_by_id.get(item.candidate_id), 'best_rank', 'unknown')} | "
        f"tools={'; '.join(_format_final_tool_support(support) for support in getattr(candidates_by_id.get(item.candidate_id), 'tool_supports', [])) or 'none'}"
        for item in tentative_items
    )
    candidate_pool_text = "\n".join(
        f"{candidate.candidate_id} | {candidate.disease_name} | "
        f"consensus_count={getattr(candidate, 'consensus_count', 0)} | "
        f"best_tool_rank={getattr(candidate, 'best_rank', 'unknown')} | "
        f"tools={'; '.join(_format_final_tool_support(support) for support in getattr(candidate, 'tool_supports', [])) or 'none'}"
        for candidate in merged_candidates
        if _has_tool_top5_support(candidate)
    ) or "No diagnostic-tool Top-5 candidates were available."
    candidate_comparison_text = _run_candidate_comparison(
        llm,
        patient_features=patient_features,
        absent_features=list((state.get("absentHpoDict", {}) or {}).values())
        if state.get("use_absentHPO")
        else [],
        candidate_pool_text=candidate_pool_text,
        reflection_text=reflection_text,
        evidence=evidence,
    )
    prompt = f"""You are the final clinical-genetics reviewer.
Produce a bilingual final differential diagnosis by integrating patient phenotype fit, the diagnostic-tool signals, Reflection, and validated literature Evidence.
Perform the review in three explicit stages: (1) inspect the complete candidate pool, (2) compare plausible candidates against the same patient findings, and (3) return the best final differential of at most five candidates. The final order must come from this candidate comparison, not from copying the provisional order or mechanically applying a tool rank.
Rank candidates primarily by the specificity and overall compatibility of the supplied patient findings, validated literature Evidence, Reflection, and clearly labeled model inference. Use diagnostic-tool rank, cross-tool consensus, and concise tool notes as material modality-specific evidence; no tool has an automatic override, but do not demote a rank-1 or cross-tool-supported candidate without an explicit contradiction or clearly stronger candidate-specific evidence. Prefer candidates with multiple matching findings or one genuinely distinctive match, while recognizing that some rare disorders are documented mainly through broad neurodevelopmental findings; generic findings alone are weak, but they are not an automatic exclusion.
Treat consensus_count and tool rank as soft, defeasible signals. PubCaseFinder, PhenotypeSearch, GestaltMatcher, and ZeroShot answer different questions; a candidate should rise when its tool signal agrees with the patient-specific phenotype and Evidence, not merely because it is rank 1 in one tool. A different candidate may outrank any tool's rank-1 result when it has stronger integrated patient-specific support.
Interpret each tool according to its modality: image similarity informs facial gestalt, HPO similarity informs the supplied phenotype list, and case/database retrieval informs syndrome-level similarity. Tool notes are candidate hypotheses, not literature citations, but a concrete tool rationale should be compared with the patient rather than dismissed as rank-only evidence.
Treat external information as three-way evidence: concordant when it supports a patient-present feature or compatible syndrome pattern; discordant only when an identity-matched external claim explicitly conflicts with the supplied present/absent phenotype; and unknown when no source was retrieved, retrieval failed, the claim is generic, or the feature was not reported. Unknown is not discordant and must not lower a candidate's rank.
Literature retrieval success or the number of retrieved papers must not determine candidate rank. Missing or weakly retrieved literature is unknown, not evidence against a candidate. A candidate with correctness=true remains eligible for the top five even when literature_status is not_retrieved or insufficient; rank-1 candidates from any modality and candidates supported by multiple tools should also remain in the final five unless explicitly contradicted. Do not promote a candidate solely because of one tool rank, but do not demote a strong tool signal using model intuition alone. Exclude or strongly deprioritize a candidate only for a stated clinical incompatibility or decisive, identity-matched phenotype mismatch.
Every diagnosis must use an existing candidate_id and only existing evidence_ids. Do not introduce disease-specific claims unsupported by the supplied Evidence, patient findings, tool signals, or clearly labeled model inference.
A candidate may be described as literature-supported only when a validated literature Evidence item supports it. Tool rankings are not citations.
If no usable literature Evidence was retrieved, say that no candidate-matched literature Evidence was available in this run; do not imply that no literature exists. Explain the patient's clinical findings and tool rationale without presenting either as a literature claim.
Keep the English and Japanese descriptions semantically aligned and use the same evidence_ids.
Write every `*_en` field in English only and every `*_ja` field in Japanese only. Do not append a translation in the other language. Keep standard disease names, gene symbols, medical terms, and identifiers in their accepted spelling.
Explain the concrete patient features in relation to the supplied literature claims and identify important uncertainty.
For each selected diagnosis, distinguish specific phenotype matches, generic matches, explicit phenotype mismatches, and unreported features. Select the five candidates by comparing the whole differential; do not let a polished literature explanation or a single distinctive symptom automatically dominate a candidate with broader patient-specific support.
Write a substantive multi-sentence explanation for each diagnosis. Connect patient findings to the supplied Evidence and tool signals, and use general medical knowledge only as clearly labeled model inference; explain the clinical interpretation and remaining uncertainty. Do not return only a conclusion such as "supported" or "not supported".
For every literature-grounded statement, place an inline marker immediately after that specific statement using [[EVIDENCE:EVD-...]]. The cited Evidence claim must directly support the whole statement; a paper merely being about the disease is not enough. Do not cite tool-derived phenotype profiles as if they came from literature. Do not place a marker at the end of an unrelated paragraph. Use only supplied evidence_id values and pair the same markers with semantically equivalent English and Japanese statements. Do not use numeric [1] markers; the serializer will convert internal markers to reference numbers.
Do not invent absent findings or treat an unreported feature as absent. Use an absent HPO only when it is explicitly supplied as absent. A missing hallmark lowers certainty at most; it is not a contradiction by itself. Lack of external Evidence is unknown, not a phenotype mismatch.
Do not present a mechanism, inheritance pattern, or phenotype from general model knowledge as a literature-supported fact unless it is present in the supplied Evidence. If such knowledge informs the ranking, put it only in the clearly labeled model_inference fields.
Populate literature_basis_en/ja with a concise summary of the supplied literature Evidence only.
Populate tool_considerations_en/ja with the relevant diagnostic-tool signals only; tool signals are not citations.
Populate model_inference_en/ja with clearly labeled clinical interpretation that combines the supplied phenotype, tool signals, and literature. General model knowledge may be used here only as inference, never as a literature claim or Evidence.
Populate uncertainty_en/ja with missing data, conflicting findings, retrieval limitations, and differential uncertainty.
Do not put [[EVIDENCE:...]] markers in these four provenance fields; use the description fields for inline literature citations.
Return at most five diagnoses. The order of the returned items is the final differential order, and their rank fields MUST be exactly 1, 2, ..., N with no gaps or duplicates.
Use Reflection correctness as one comparison signal, not as a hard insertion or deletion rule. A Reflection=false result based mainly on missing/insufficient literature, unreported facial findings, or genericity without an explicit contradiction is a warning to review, not an automatic exclusion. If a plausible Top-5 tool candidate is omitted from the final five, state the candidate-specific reason in the uncertainty or model-inference fields. Do not prepend candidates after generation; the returned order must reflect the comparison performed in this prompt.
Rank 1 is the most likely final diagnosis. Do not copy any rank from a diagnostic tool or from an earlier provisional output; tool/provisional ranks are not final ranks.
Do not use tentative order as a ranking signal. It is only the initial candidate-discovery order created before the full Reflection and Evidence review.

PATIENT_HPO: {', '.join((state.get('hpoDict', {}) or {}).values())}
PATIENT_ABSENT_HPO: {', '.join((state.get('absentHpoDict', {}) or {}).values()) if state.get('use_absentHPO') else 'N/A'}
The tentative order is the initial phenotype/tool differential created before literature retrieval; its order is useful, but it is not evidence of literature coverage.
TENTATIVE:\n{tentative_text}
TOOL_SUPPORT:\n{tool_support_text}
TOOL_TOP5_CANDIDATE_POOL:\n{candidate_pool_text}
CANDIDATE_COMPARISON_REVIEW:\n{candidate_comparison_text}
REFLECTION:\n{reflection_text}
EVIDENCE:\n{evidence_text}"""
    try:
        with suppress_known_responses_serializer_warnings():
            result = llm.get_structured_llm(FinalDiagnosisGenerationOutput).invoke(
                [HumanMessage(content=prompt)]
            )
        # Validate the generated identity against the authoritative merged
        # candidates, not against DiagnosisFormatV2.  The latter uses
        # ``disease_name_en`` while the validator intentionally expects the
        # canonical candidate's ``disease_name``.
        authoritative_candidates = {
            candidate.candidate_id: candidate
            for candidate in enrich_candidates(
                state.get("mergedDiseaseCandidates", []) or []
            )
        }
        for item in tentative_items:
            authoritative_candidates.setdefault(
                item.candidate_id,
                enrich_candidates([{
                    "candidate_id": item.candidate_id,
                    "disease_name": item.disease_name_en,
                    "OMIM_id": item.OMIM_id,
                }])[0],
            )
        repaired_result, repair_notes, repair_errors = _repair_final_generation(
            result,
            authoritative_candidates,
            evidence,
        )
        if repaired_result is None:
            safe = fallback()
            safe.validation_status = "partial"
            safe.validation_errors = [
                "Final diagnosis generation could not be safely repaired; fallback was used.",
                *repair_errors,
            ]
            print(f"[FinalDiagnosisV2] fallback required after repair failure: {repair_errors}")
            return safe, prompt
        if repair_notes:
            print(f"[FinalDiagnosisV2] repaired structured output: {repair_notes}")
        answers = repaired_result.ans
        # The generated order is the result of the explicit candidate
        # comparison requested in the Final prompt. Do not prepend
        # Reflection-positive or rank-1 candidates here: doing so makes the
        # tentative differential a hidden deterministic ranking policy and can
        # displace a clinically better candidate or reorder the model's review.
        answers = answers[:5]

        for rank, item in enumerate(answers, 1):
            item.rank = rank
        for item in answers:
            item.OMIM_id = canonical_omim_id(
                authoritative_candidates[item.candidate_id].OMIM_id
            )
            item = _apply_evidence_contract(item, evidence, patient_features, sources)
            item = _fill_fallback_provenance(
                item,
                authoritative_candidates.get(item.candidate_id),
                evidence,
            )
        answers = repair_obvious_language_mixing(
            llm,
            answers,
            (
                ("description_en", "description_ja"),
                ("literature_basis_en", "literature_basis_ja"),
                ("tool_considerations_en", "tool_considerations_ja"),
                ("model_inference_en", "model_inference_ja"),
                ("uncertainty_en", "uncertainty_ja"),
            ),
        )
        return DiagnosisOutputV2(ans=answers, evidence=evidence), prompt
    except Exception as exc:
        print(f"[FinalDiagnosisV2] structured generation failed: {exc}")
        traceback.print_exc()
        return fallback(), prompt



def createFinalDiagnosisV2(state: State) -> tuple[DiagnosisOutput | None, str]:
    """Run the shared 1120 Final prompt/parser in the native v2 graph.

    The returned object remains in the 1120 reasoning format. The graph's
    post-Final packaging node converts it to the public v2 schema after
    citation Evidence has been extracted.
    """
    return _run_1120_final_reasoning(state)
