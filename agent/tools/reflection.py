import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain.schema import HumanMessage
from openai import LengthFinishReasonError
from ..state.state_types import (
    ReflectionFormat,
    ReflectionOutput,
    ReflectionOutputV2,
    ReflectionFormatV2,
    EvidenceAssessment,
    State,
)
from .candidate_metadata import enrich_candidates
from .diagnosis import is_pubmed_reference
from ..llm.prompt import prompt_dict, build_prompt
from ..llm.llm_wrapper import (
    is_content_filter_error,
    suppress_known_responses_serializer_warnings,
)
from ..utils.language_quality import repair_obvious_language_mixing


def _reflection_token_limits() -> list[int]:
    # Reflection evaluates one Tentative candidate per model call, as in 1120.
    # Operators can override this if their deployment has a smaller output cap.
    raw_limits = os.getenv("REFLECTION_TOKEN_LIMITS", "40000")
    try:
        limits = [int(value.strip()) for value in raw_limits.split(",") if value.strip()]
    except ValueError:
        limits = []
    return limits or [40000]


def _reflection_request_timeout_seconds() -> float:
    return float(os.getenv("REFLECTION_REQUEST_TIMEOUT_SECONDS", "300"))


def _reflection_retry_wait_seconds() -> float:
    return float(os.getenv("REFLECTION_RETRY_WAIT_SECONDS", "20"))


def _is_retryable_reflection_error(error: Exception) -> bool:
    if is_content_filter_error(error):
        return False
    message = str(error).lower()
    retryable_markers = [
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
    return any(marker in message for marker in retryable_markers)


def _invoke_reflection_with_retry(llm, structured_llm, messages, diagnosis_name: str):
    retry_wait_seconds = _reflection_retry_wait_seconds()
    retry_count = 0
    while True:
        try:
            return llm.invoke_with_content_filter_retry(
                structured_llm,
                messages,
                context=f"Reflection:{diagnosis_name}",
            )
        except Exception as e:
            if not _is_retryable_reflection_error(e):
                raise
            retry_count += 1
            print(
                f"[Reflection] Retryable Azure error for {diagnosis_name} "
                f"({type(e).__name__}: {e}). "
                f"Retry #{retry_count} after {retry_wait_seconds:.1f}s."
            )
            time.sleep(retry_wait_seconds)


def _source_matches_candidate(item, candidate, disease_name: str) -> bool:
    """Keep Reflection literature aligned with the candidate being judged.

    Legacy ``memory`` records historically retained only prose and a disease
    label.  When identity metadata is available, candidate_id/OMIM is
    authoritative; a gene-only match is intentionally insufficient because a
    gene may have multiple disease entities.  Metadata-less legacy records are
    accepted only when their disease label exactly matches the candidate name.
    """
    candidate_id = _candidate_value(candidate, "candidate_id") if candidate else None
    candidate_omim = _normalize_omim_id(_candidate_value(candidate, "OMIM_id")) if candidate else None
    candidate_name = _normalize_name(_candidate_value(candidate, "disease_name", disease_name) if candidate else disease_name)
    candidate_aliases = {
        _normalize_name(value)
        for value in ((_candidate_value(candidate, "synonyms", []) or []) if candidate else [])
        if _normalize_name(value)
    }

    source_candidate_ids = {
        str(value).strip()
        for value in (item.get("candidate_ids") or [])
        if str(value).strip()
    }
    source_omim = _normalize_omim_id(item.get("OMIM_id"))
    source_name = _normalize_name(item.get("disease_name", ""))

    if source_candidate_ids or source_omim:
        if candidate_id and candidate_id in source_candidate_ids:
            return True
        if candidate_omim and source_omim == candidate_omim:
            return True
        # 1120 merged candidates do not carry a v2 candidate_id. If no OMIM
        # is available, preserve the legacy disease-name identity fallback.
        if not candidate_id and not candidate_omim and source_name:
            return source_name == candidate_name or source_name in candidate_aliases or source_name in candidate_name
        return False

    if source_name:
        return source_name == candidate_name or source_name in candidate_aliases or source_name in candidate_name

    # A source without any candidate identity is not safe to use as
    # candidate-specific disease knowledge.
    return False


def format_disease_knowledge(info_list, disease_name, candidate=None):
    """Format only identity-matched literature for the judged candidate."""
    if not info_list:
        return "No disease knowledge available."
    lines = []
    for i, item in enumerate(info_list, 1):
        if item.get("include_in_llm") is False:
            continue
        if _source_matches_candidate(item, candidate, disease_name):
            provider = item.get("provider") or item.get("source") or "External source"
            status = item.get("retrieval_status") or "retrieved"
            line = (
                f"[{provider}]\n"
                f"Title: {item.get('title', '')}\n"
                f"URL: {item.get('url', '')}\n"
                f"Retrieval status: {status}\n"
                f"Provider content:\n{item.get('content', '')}\n"
            )
            lines.append(line)
    if not lines:
        return "No disease knowledge available for this rank."
    return "\n".join(lines)


def _normalize_omim_id(value) -> str | None:
    if not value:
        return None
    match = re.search(r"\d+", str(value))
    if not match:
        return None
    return f"OMIM:{match.group(0)}"


def _normalize_name(value: str) -> str:
    value = re.sub(r"\([^)]*\)", " ", str(value or ""))
    value = re.sub(r"[^A-Za-z0-9]+", " ", value.upper())
    return re.sub(r"\s+", " ", value).strip()


def _candidate_value(candidate, key: str, default=None):
    if isinstance(candidate, dict):
        return candidate.get(key, default)
    return getattr(candidate, key, default)


def _candidate_tool_rankings(candidate):
    rankings = _candidate_value(candidate, "tool_rankings")
    if rankings is None:
        rankings = _candidate_value(candidate, "tool_supports", [])
    return rankings or []


def _is_explicit_external_contradiction(item) -> bool:
    """Return whether external evidence explicitly conflicts with phenotype."""
    return (
        getattr(item, "support", None) == "contradicts"
        and getattr(item, "evidence_type", None) == "phenotype_mismatch"
    )


def _ranking_value(ranking, key: str, default=None):
    if isinstance(ranking, dict):
        return ranking.get(key, default)
    return getattr(ranking, key, default)


_TOOL_ROLES = {
    "pubcasefinder": "phenotype/database similarity and published-case retrieval",
    "gestaltmatcher": "facial-image gestalt similarity",
    "phenotypesearch": "HPO phenotype similarity",
    "zeroshot": "patient-level language-model hypothesis generation",
    "phenobrain": "phenotype-based disease retrieval",
}


def _format_tool_context(candidate) -> str:
    """Format tool provenance and short tool notes for model evaluation.

    Tool notes are hypotheses produced by the upstream tool, not validated
    literature or an authoritative disease phenotype table. They are included
    so Reflection can judge whether a high-ranked result has a patient-specific
    rationale instead of seeing only a rank number.
    """
    parts = []
    for ranking in _candidate_tool_rankings(candidate):
        tool = _ranking_value(ranking, "tool", "UnknownTool")
        rank = _ranking_value(ranking, "rank", "N/A")
        score = _ranking_value(ranking, "score")
        score_text = f", score={score:.3f}" if isinstance(score, (int, float)) else ""
        note = re.sub(r"\s+", " ", str(_ranking_value(ranking, "note", "") or "")).strip()
        if len(note) > 320:
            note = note[:317].rstrip() + "..."
        role = _TOOL_ROLES.get(str(tool).lower(), "diagnostic candidate retrieval")
        note_text = f", tool_note={note}" if note else ""
        parts.append(f"{tool}:rank={rank}{score_text},role={role}{note_text}")
    return "; ".join(parts) or "none"


def _compact_reflection_prompt_text(value: str, limit: int = 600) -> str:
    """Bound repeated source excerpts in the Reflection prompt.

    The complete excerpt remains in State and in the external Evidence ledger;
    Reflection only needs enough context to judge relevance and select the
    Evidence IDs it uses.  This keeps the single-call design while avoiding a
    large duplicated prompt for long PMC articles.
    """
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _find_merged_candidate(state: State, diagnosis_to_judge):
    diagnosis_omim = _normalize_omim_id(getattr(diagnosis_to_judge, "OMIM_id", None))
    diagnosis_name = _normalize_name(getattr(diagnosis_to_judge, "disease_name", ""))
    merged_candidates = state.get("mergedDiseaseCandidates", []) or []

    for candidate in merged_candidates:
        candidate_omim = _normalize_omim_id(_candidate_value(candidate, "OMIM_id"))
        if diagnosis_omim and candidate_omim == diagnosis_omim:
            return candidate
        if not diagnosis_omim and _normalize_name(_candidate_value(candidate, "disease_name", "")) == diagnosis_name:
            return candidate
    return None


def _format_tool_support(state: State, diagnosis_to_judge) -> str:
    matched_candidate = _find_merged_candidate(state, diagnosis_to_judge)

    lines = [
        f"TentativeDiagnosis rank: {getattr(diagnosis_to_judge, 'rank', 'N/A')}",
    ]
    if not matched_candidate:
        lines.append("Merged tool ranking details: not available for this candidate.")
        return "\n".join(lines)

    lines.append(
        "Merged candidate summary: "
        f"consensus_count={_candidate_value(matched_candidate, 'consensus_count', 'N/A')}, "
        f"best_tool_rank={_candidate_value(matched_candidate, 'best_rank', 'N/A')}"
    )
    for ranking in _candidate_tool_rankings(matched_candidate):
        score = _ranking_value(ranking, "score")
        score_text = f", score={score:.3f}" if isinstance(score, (int, float)) else ""
        note = str(_ranking_value(ranking, "note", "") or "").replace("\n", " ").strip()
        if len(note) > 180:
            note = note[:177].rstrip() + "..."
        note_text = f", note={note}" if note else ""
        lines.append(
            f"- {_ranking_value(ranking, 'tool', 'UnknownTool')}: "
            f"rank={_ranking_value(ranking, 'rank', 'N/A')}{score_text}{note_text}"
        )
    return "\n".join(lines)


def _has_strong_tool_support(state: State, diagnosis_to_judge) -> bool:
    candidate = _find_merged_candidate(state, diagnosis_to_judge)
    tentative_rank = getattr(diagnosis_to_judge, "rank", None)
    if not candidate:
        return isinstance(tentative_rank, int) and tentative_rank <= 1

    for ranking in _candidate_tool_rankings(candidate):
        tool = str(_ranking_value(ranking, "tool", "")).lower()
        rank = _ranking_value(ranking, "rank")
        try:
            rank = int(rank)
        except (TypeError, ValueError):
            continue

        if tool == "pubcasefinder" and rank <= 1:
            return True
        if tool == "phenotypesearch" and rank <= 3:
            return True
        if tool == "gestaltmatcher" and rank <= 2:
            return True

    return isinstance(tentative_rank, int) and tentative_rank <= 1


def _run_1120_reflection_reasoning(state: State, diagnosis_to_judge):
    prompt_template = prompt_dict["reflection_prompt"]
    
    hpo_dict = state.get("hpoDict", {})
    absent_hpo_dict = state.get("absentHpoDict", {})
    use_absent_hpo = state.get("use_absentHPO", False)
    disease_knowledge_list = state.get("memory", [])
    onset = state.get("onset")
    sex = state.get("sex")
    llm = state.get("llm")

    if not llm:
        print("LLM instance not found in state.")
        return None, None

    diagnosis_name = diagnosis_to_judge.disease_name
    description = diagnosis_to_judge.description
    rank = diagnosis_to_judge.rank
    omim_id = getattr(diagnosis_to_judge, "OMIM_id", None) or "N/A"
    disease_name = diagnosis_to_judge.disease_name

    matched_candidate = _find_merged_candidate(state, diagnosis_to_judge)
    disease_knowledge_str = (
        format_disease_knowledge(disease_knowledge_list, disease_name, matched_candidate)
        if disease_knowledge_list is not None
        else ""
    )

    present_hpo = ", ".join([v for k, v in hpo_dict.items()]) if hpo_dict else ""
    absent_hpo = (
        ", ".join([v for k, v in (absent_hpo_dict or {}).items() if v])
        if use_absent_hpo and absent_hpo_dict
        else ""
    )

    inputs = {
        "present_hpo": present_hpo,
        "absent_hpo": absent_hpo,
        "use_absentHPO": use_absent_hpo,
        "onset": onset if onset else "Unknown",
        "sex": sex if sex else "Unknown",
        "diagnosis_to_judge": f"{diagnosis_name} (Rank: {rank})\nOMIM/MONDO identifier: {omim_id}\nDescription: {description}",
        "tool_support": _format_tool_support(state, diagnosis_to_judge),
        "disease_knowledge": disease_knowledge_str
    }
    
    prompt = build_prompt(prompt_template, inputs)
    messages = [HumanMessage(content=prompt)]
    
    # トークン数を段階的に増やして再試行する。
    # 既存ログでは 25,000 での長さ上限到達がなく、出力も数千文字程度のため、
    # gpt-5 系の内部推論分を見込んでも過剰になりにくい範囲へ抑える。
    token_limits = _reflection_token_limits()
    
    for attempt, max_tokens in enumerate(token_limits, 1):
        try:
            print(f"[Reflection] 試行 {attempt}/{len(token_limits)}: max_completion_tokens={max_tokens}")
            
            # 一時的なLLMインスタンスを作成（元のllmは変更しない）
            temp_llm = llm.get_temp_llm_with_max_tokens(
                max_tokens,
                timeout_seconds=_reflection_request_timeout_seconds(),
            )
            structured_llm = temp_llm.with_structured_output(ReflectionFormat)
            
            # 推論実行
            result = _invoke_reflection_with_retry(llm, structured_llm, messages, diagnosis_name)
            
            print(f"[Reflection] 成功 (max_completion_tokens={max_tokens})")
            
            if isinstance(result, dict):
                reflection_result = ReflectionFormat(**result)
            else:
                reflection_result = result
            reflection_result.references = [
                reference
                for reference in reflection_result.references
                if is_pubmed_reference(reference)
            ]
            return reflection_result, prompt
            
        except LengthFinishReasonError as e:
            print(f"[Reflection] トークン上限到達 (max_completion_tokens={max_tokens})")
            if attempt < len(token_limits):
                print(f"  -> より大きなトークン数で再試行します")
                continue
            else:
                print(f"  -> 最大試行回数に達しました。デフォルト結果を返します。")
                # 最大試行回数に達した場合、保守的な結果を返す
                fallback_result = ReflectionFormat(
                    disease_name=diagnosis_name,
                    Correctness=False,
                    PatientSummary=f"Token limit exceeded for reflection. Present HPO: {present_hpo[:100]}...",
                    DiagnosisAnalysis=f"Reflection could not be completed due to token limit after {len(token_limits)} attempts with max_tokens up to {token_limits[-1]}.",
                    references=[], retention_decision="exclude",
                    phenotype_fit="unknown", contradiction_status="unknown",
                    literature_assessment="unavailable",
                    decision_basis="Reflection could not be completed.",
                )
                return fallback_result, prompt
                
        except Exception as e:
            print(f"[ERROR] Reflection failed for {diagnosis_name}: {type(e).__name__}: {e}")
            # その他のエラーの場合も保守的な結果を返す
            fallback_result = ReflectionFormat(
                disease_name=diagnosis_name,
                Correctness=False,
                PatientSummary=f"Error during reflection: {present_hpo[:100]}...",
                DiagnosisAnalysis=f"Reflection failed with error: {str(e)}",
                references=[], retention_decision="exclude",
                phenotype_fit="unknown", contradiction_status="unknown",
                literature_assessment="unavailable",
                decision_basis="Reflection failed and the candidate cannot be safely retained.",
            )
            return fallback_result, prompt


def create_reflection(state: State, diagnosis_to_judge):
    """Shared 1120 Reflection core used by both graph modes."""
    return _run_1120_reflection_reasoning(state, diagnosis_to_judge)


def _create_reflection_v2_batch(state: State) -> tuple[ReflectionOutputV2, str]:
    """Historical evidence-grounded v2 implementation, no longer on the graph path."""
    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    # In the 1120 reasoning route Reflection consumes candidate-matched raw
    # Sources. Structured Evidence is produced only after Final for v2 output.
    evidence = []
    sources = {source.source_id: source for source in state.get("sources", []) or []}
    present_hpo = ", ".join((state.get("hpoDict", {}) or {}).values())
    llm = state.get("llm")

    def status_for(candidate):
        items = [item for item in evidence if item.candidate_id == candidate.candidate_id]
        candidate_sources = [
            source for source in sources.values()
            if source.source_type in {"literature", "database"}
            and candidate.candidate_id in (source.candidate_ids or [])
        ]
        if any(_is_explicit_external_contradiction(item) for item in items) and not any(
            item.support == "supports" for item in items
        ):
            return "contradictory"
        if any(
            item.support == "supports" and sources.get(item.source_id) and sources[item.source_id].source_type in {"literature", "database"}
            for item in items
        ):
            return "supported"
        # ``not_retrieved`` describes this run's retrieval outcome, not the
        # existence of literature.  If a candidate-matched source was fetched
        # but yielded no validated Evidence, retrieval succeeded but the
        # available evidence is insufficient.
        return "insufficient" if items or candidate_sources else "not_retrieved"

    def fallback() -> ReflectionOutputV2:
        answers = []
        for candidate in candidates:
            items = [item for item in evidence if item.candidate_id == candidate.candidate_id]
            status = status_for(candidate)
            strong_tool_support = _has_strong_tool_support(state, candidate)
            pcf_top = any(
                support.tool == "PubCaseFinder"
                and support.rank is not None
                and support.rank <= 2
                for support in candidate.tool_supports
            )
            phenotype_match = any(
                item.support == "supports"
                and item.evidence_type in {"core_phenotype", "distinctive_phenotype", "phenotype_overlap"}
                for item in items
            )
            disease_specific_support = any(
                item.support == "supports"
                and item.evidence_type in {"core_phenotype", "distinctive_phenotype"}
                for item in items
            )
            literature_claims_en = [item.claim_en for item in items if item.support in {"supports", "contradicts"}]
            literature_claims_ja = [item.claim_ja for item in items if item.support in {"supports", "contradicts"}]
            tool_summary = ", ".join(
                f"{support.tool} rank={support.rank}"
                for support in candidate.tool_supports
                if support.rank is not None
            ) or "no diagnostic-tool ranking was available"
            assessments = [
                EvidenceAssessment(
                    evidence_id=item.evidence_id,
                    relevance="high" if item.evidence_type == "phenotype_overlap" else "low",
                    supports_patient=(
                        "yes" if item.evidence_type == "phenotype_overlap" and item.support == "supports"
                        else "no" if item.evidence_type == "phenotype_mismatch" or item.support == "contradicts"
                        else "unknown"
                    ),
                    reason_en=item.claim_en,
                    reason_ja=item.claim_ja,
                )
                for item in items
            ]
            answers.append(
                ReflectionFormatV2(
                    candidate_id=candidate.candidate_id,
                    disease_name_en=candidate.disease_name,
                    disease_name_ja=candidate.disease_name,
                    # Without an LLM judgment, do not turn retrieval/tool
                    # presence into an automatic positive reflection unless
                    # the candidate has strong, independently recorded tool
                    # support.  In particular, do not use the local disease
                    # phenotype table as a hidden fallback judgement.
                    correctness=(
                        status != "contradictory"
                        and (
                            disease_specific_support
                            or (strong_tool_support and phenotype_match)
                            or pcf_top
                        )
                    ),
                    patient_summary_en=f"Patient features supplied to the flow: {present_hpo or 'not provided'}.",
                    patient_summary_ja=f"フローに入力された患者所見: {present_hpo or '未提供'}。",
                    diagnosis_analysis_en=(
                        "The candidate is supported by validated literature evidence."
                        if status == "supported"
                        else "The candidate cannot be considered literature-supported yet."
                    ),
                    diagnosis_analysis_ja=(
                        "この候補は検証済みの文献Evidenceにより支持されています。"
                        if status == "supported"
                        else "この候補は現時点では文献支持済みとは判断できません。"
                    ),
                    literature_basis_en=(
                        " ".join(literature_claims_en)
                        if literature_claims_en
                        else "No candidate-matched literature claim was validated in this run."
                    ),
                    literature_basis_ja=(
                        " ".join(literature_claims_ja)
                        if literature_claims_ja
                        else "この実行では候補に対応する文献主張を検証できませんでした。"
                    ),
                    tool_considerations_en=f"Diagnostic-tool signals considered: {tool_summary}.",
                    tool_considerations_ja=f"考慮した診断ツールの情報: {tool_summary}。",
                    model_inference_en=(
                        "Model inference: strong diagnostic-tool support and the supplied patient information keep this candidate plausible; no local disease-phenotype table was used in this fallback."
                        if strong_tool_support
                        else "Model inference: this fallback could not establish candidate-specific clinical fit without an LLM judgement."
                    ),
                    model_inference_ja=(
                        "モデル推論: 強い診断ツール支持と提供された患者情報により候補として妥当性が残ります。このフォールバックではローカル疾患表現型表を使用していません。"
                        if strong_tool_support
                        else "モデル推論: LLMによる判断がないため、このフォールバックでは候補特異的な臨床適合性を確定できません。"
                    ),
                    uncertainty_en=(
                        "Uncertainty: literature retrieval or Evidence extraction remains incomplete."
                        if status != "supported"
                        else "Uncertainty: this reflection is not a molecular diagnosis and may be limited by incomplete patient data."
                    ),
                    uncertainty_ja=(
                        "不確実性: 文献取得またはEvidence抽出が不十分な可能性があります。"
                        if status != "supported"
                        else "不確実性: このReflectionは分子診断ではなく、患者情報の不足の影響を受けます。"
                    ),
                    evidence_assessments=assessments,
                    # Only attach evidence that can support or contradict the
                    # reflection and that comes from a citable literature
                    # source.  Unknown retrieval snippets remain available in
                    # evidence_assessments, but are not exposed as references.
                    evidence_ids=[
                        item.evidence_id
                        for item in items
                        if item.support in {"supports", "contradicts"}
                        and sources.get(item.source_id)
                        and sources[item.source_id].source_type in {"literature", "database"}
                        and sources[item.source_id].citation_allowed
                    ],
                    literature_status=status,
                    retention_decision=(
                        "retain" if (
                            disease_specific_support
                            or (strong_tool_support and phenotype_match)
                        ) and status != "contradictory"
                        else "uncertain" if pcf_top and status != "contradictory"
                        else "exclude" if status == "contradictory"
                        else "deprioritize"
                    ),
                    phenotype_fit=(
                        "moderate"
                        if disease_specific_support or phenotype_match
                        else "unknown"
                    ),
                    contradiction_status="explicit" if status == "contradictory" else "unknown",
                    literature_assessment=(
                        "contradictory" if status == "contradictory"
                        else "supportive" if status == "supported"
                        else "unavailable"
                    ),
                    decision_basis=(
                        "Fallback retained the candidate because validated Evidence contains a patient-phenotype match."
                        if (
                            disease_specific_support
                            or (strong_tool_support and phenotype_match)
                        ) and status != "contradictory"
                        else "Fallback preserved the PCF top-ranked candidate as uncertain because no explicit contradiction was established."
                        if pcf_top and status != "contradictory"
                        else "Fallback cannot establish a patient-specific fit without a Reflection judgment."
                    ),
                )
            )
        return ReflectionOutputV2(ans=answers)

    if not llm or not candidates:
        return fallback(), ""

    candidate_sources = [
        source for source in (state.get("sources", []) or [])
        if source.source_type in {"literature", "database"}
        and any(candidate.candidate_id in (source.candidate_ids or []) for candidate in candidates)
    ]
    source_char_limit = max(500, int(os.getenv("REFLECTION_SOURCE_MAX_CHARS", "6000")))
    total_source_char_limit = max(
        source_char_limit,
        int(os.getenv("REFLECTION_SOURCE_TOTAL_CHARS", "12000")),
    )
    source_rows = []
    used_source_chars = 0
    for source in candidate_sources:
        if used_source_chars >= total_source_char_limit:
            break
        remaining = total_source_char_limit - used_source_chars
        content = str(source.raw_content or "")
        excerpt = content[:min(source_char_limit, remaining)]
        if len(content) > len(excerpt):
            excerpt += " [source content truncated for Reflection input]"
        source_rows.append("\n".join((
            f"Provider: {source.source_name}",
            f"Title: {source.title}",
            f"URL: {source.url or 'not available'}",
            "Retrieval status: content retrieved",
            f"Provider content:\n{excerpt}",
        )))
        used_source_chars += len(excerpt)
    source_text = "\n\n".join(source_rows) or "No identity-matched external source text was retrieved."
    tentative_by_id = {
        item.candidate_id: item
        for item in (getattr(state.get("tentativeDiagnosis"), "ans", []) or [])
        if getattr(item, "candidate_id", None)
    }
    candidate_text = "\n".join(
        f"{candidate.candidate_id}: {candidate.disease_name}; "
        f"OMIM={candidate.OMIM_id or 'unknown'}; "
        f"consensus_count={candidate.consensus_count}; best_rank={candidate.best_rank}; "
        f"tool_context={_format_tool_context(candidate)}; "
        f"tentative_rank={getattr(tentative_by_id.get(candidate.candidate_id), 'rank', 'unknown')}; "
        f"tentative_explanation={getattr(tentative_by_id.get(candidate.candidate_id), 'description_en', 'not available')}"
        for candidate in candidates
    )
    prompt = f"""You are reviewing one candidate in a rare-disease differential diagnosis.
Judge this candidate individually: decide whether it should remain in the differential, not whether it is molecularly confirmed or already belongs in the final top five.
Use the patient's findings, the Tentative candidate and its explanation, modality-specific tool ranks/notes, identity-matched external information, and your medical knowledge. Treat external information as disease-specific only when its identity matches this candidate. Do not compare candidates by forcing one to be false because another may be stronger; FinalDiagnosis performs the cross-candidate ranking.
Set correctness=true only when at least one applies: (a) the patient has a disease-specific phenotype or a distinctive combination that fits this candidate; or (b) a strong diagnostic-tool signal is accompanied by a concrete patient-specific phenotype match. A tool rank by itself, a general syndrome resemblance, or generic findings such as developmental delay alone are not enough for true. Use retention_decision=retain or uncertain with correctness=true; use deprioritize or exclude with correctness=false. Use uncertain when evidence is incomplete but there remains a reasonable candidate-specific basis to retain the diagnosis.
For a PCF rank-1 or rank-2 candidate, preserve it as uncertain (correctness=true) when there is no explicit contradiction or clear identity mismatch, even if the available evidence cannot establish a distinctive match. This means it remains in the differential; it does not mean the candidate is confirmed. For other candidates, a tool rank alone is not a patient-specific basis for true.
Do not set false merely because literature was not retrieved, is sparse, or does not mention a feature. Unreported features are unknown, not absent. An explicitly absent finding may count against the candidate only when it appears in the supplied absent-phenotype section and is relevant to this disease.
Treat PCF rank 1–2 as strong prior support, not an automatic true. Do not mark a PCF top candidate false unless there is an explicit patient-level contradiction, a clear disease-identity mismatch, or another candidate has clearly stronger patient-specific evidence. GM image support is especially relevant when facial gestalt is diagnostically important for this candidate. ZeroShot is a supplementary hypothesis source: consider it, but do not treat its rank alone as confirmation or dismiss it automatically.
`correctness` is candidate retention, not literature status and not a quota. Do not mistake source-relevance failures, generic disease-identity claims, retrieval errors, or missing source text for clinical contradiction. Unknown is not discordant and must not lower correctness by itself.
Treat external information as three-way evidence: concordant when it supports a patient-present feature or compatible syndrome pattern; discordant only when an identity-matched external claim explicitly conflicts with the supplied present/absent phenotype; and unknown when no source was retrieved, retrieval failed, the claim is generic, or the feature was not reported. Unknown is not discordant and must not lower correctness.
Missing or weakly retrieved literature is uncertainty/unknown, never evidence against a candidate by itself. Do not set correctness=false solely because no source was retrieved; use the supplied patient findings, the concordance/discordance of candidate-matched external information, diagnostic-tool signals, and general medical knowledge as clearly labeled model inference. No local disease-phenotype table is supplied; do not assume one was supplied.
An explicitly absent finding may count against a candidate only when it is supplied in the absent-phenotype section; unreported findings are unknown. Do not convert a disease name or an unreported hallmark into a negative finding.
Tool rankings and consensus are auxiliary candidate-evaluation information, not literature citations. A candidate returned by a diagnostic tool is a hypothesis to assess, not proof of fit. A tool note is a hypothesis or retrieval summary supplied by that tool, not a validated disease phenotype table; use it to identify candidate-specific features to compare with the patient, not as proof.
Use consensus_count and rank as soft signals, never as an automatic correctness threshold. Outside the PCF top-2 preservation rule above, a Top-5 tool result is not by itself sufficient for correctness=true; assess the candidate-specific phenotype rationale. A single-modality candidate can remain true when it has a concrete patient-specific fit, but modality count alone must not decide correctness.
Interpret each tool according to its modality: image similarity informs facial gestalt, HPO similarity informs the supplied phenotype list, and case/database retrieval informs syndrome-level similarity. Do not penalize a candidate merely because its strongest support comes from one tool. If facial findings are absent from the patient text, treat them as unknown rather than absent; GestaltMatcher image support remains usable even when the text phenotype has no facial description. Only an explicitly reported absent facial feature can be used as a phenotype contradiction.
Return ReflectionFormatV2 for this candidate with English and Japanese fields.
Write every `*_en` field in English only and every `*_ja` field in Japanese only. Do not append a translation in the other language. Keep standard disease names, gene symbols, medical terms, and identifiers in their accepted spelling.
Keep the output concise: patient_summary_en/ja should be one sentence; diagnosis_analysis_en/ja should be at most three sentences; each provenance field should be one concise sentence. Do not repeat the full patient feature list, Evidence excerpts, or the same claim in multiple fields.
Do not drop a candidate solely because literature is insufficient; use `insufficient` or `not_retrieved` when appropriate. `not_retrieved` means no candidate-matched source was obtained in this run, not that no literature exists.
Do not emit Evidence IDs or Evidence assessments; they are attached after Final for the external v2 output. Assess retrieved source text directly, distinguish source claims from clearly labeled model inference, and explain its relevance to the patient's findings.
In the diagnosis analysis, distinguish specific matches, generic matches, explicit contradictions, and unreported features.
Populate literature_basis_en/ja with concise claims from the supplied identity-matched source text. Populate tool_considerations_en/ja with diagnostic-tool signals without treating them as citations. Populate model_inference_en/ja with clearly labeled clinical interpretation, which may use general model knowledge but must not be presented as literature fact. Populate uncertainty_en/ja with retrieval limitations, missing data, and unresolved conflicts. Do not create citation markers; citation Evidence is linked after Final.
Do not create a separate match, impact, or limitation object; state uncertainty in the analysis text.
Do not use a general medical-knowledge statement as if it came from a cited literature source.

PATIENT_FEATURES: {present_hpo or 'not provided'}
PATIENT_ABSENT_FEATURES: {', '.join((state.get('absentHpoDict', {}) or {}).values()) if state.get('use_absentHPO') else 'not provided'}
ONSET: {state.get('onset') or 'Unknown'}
SEX: {state.get('sex') or 'Unknown'}
CANDIDATES:\n{candidate_text}
IDENTITY_MATCHED_EXTERNAL_SOURCES:\n{source_text}"""
    try:
        reflection_llm = llm
        max_tokens = int(os.getenv("REFLECTION_MAX_COMPLETION_TOKENS", "40000"))
        # Use a temporary client only for the v2 Reflection call so the larger
        # budget does not silently change Zero-shot, tentative, or Final calls.
        if isinstance(getattr(llm, "default_max_tokens", None), (int, float)) and hasattr(
            llm, "get_temp_llm_with_max_tokens"
        ):
            reflection_llm = llm.get_temp_llm_with_max_tokens(
                max_tokens,
                timeout_seconds=_reflection_request_timeout_seconds(),
            )
            structured_llm = reflection_llm.with_structured_output(ReflectionOutputV2)
        else:
            structured_llm = reflection_llm.get_structured_llm(ReflectionOutputV2)
        with suppress_known_responses_serializer_warnings():
            result = structured_llm.invoke([HumanMessage(content=prompt)])
        allowed_candidates = {candidate.candidate_id for candidate in candidates}
        fallback_by_candidate = {
            item.candidate_id: item
            for item in fallback().ans
        }
        answers_by_candidate = {}
        for item in getattr(result, "ans", []) or []:
            if item.candidate_id not in allowed_candidates:
                continue
            item.evidence_ids = []
            item.evidence_assessments = []
            answers_by_candidate[item.candidate_id] = item

        # Reflection must cover every merged candidate.  If the model omits a
        # candidate, keep the flow auditable by adding a deterministic
        # insufficient/not_retrieved assessment instead of silently dropping it.
        answers = [
            answers_by_candidate.get(candidate.candidate_id)
            or fallback_by_candidate[candidate.candidate_id]
            for candidate in candidates
        ]
        answers = repair_obvious_language_mixing(
            reflection_llm,
            answers,
            (
                ("patient_summary_en", "patient_summary_ja"),
                ("diagnosis_analysis_en", "diagnosis_analysis_ja"),
                ("literature_basis_en", "literature_basis_ja"),
                ("tool_considerations_en", "tool_considerations_ja"),
                ("model_inference_en", "model_inference_ja"),
                ("uncertainty_en", "uncertainty_ja"),
            ),
        )
        return ReflectionOutputV2(ans=answers), prompt
    except Exception as exc:
        print(f"[ReflectionV2] structured generation failed: {exc}")
        return fallback(), prompt


def create_reflection_v2(state: State) -> tuple[ReflectionOutput, str, list[int]]:
    """Run the 1120 per-candidate Reflection core inside the v2 graph."""
    tentative = state.get("tentativeDiagnosis")
    diagnoses = list(getattr(tentative, "ans", []) or [])
    if not diagnoses:
        return ReflectionOutput(ans=[]), "", []

    raw_workers = os.getenv("REFLECTION_MAX_WORKERS", "2")
    try:
        configured_workers = max(1, int(raw_workers))
    except ValueError:
        configured_workers = 2
    max_workers = min(len(diagnoses), configured_workers)
    print(f"[Reflection1120] candidates={len(diagnoses)} max_workers={max_workers}")

    answers = []
    prompts = []
    input_indices = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_run_1120_reflection_reasoning, state, diagnosis): index
            for index, diagnosis in enumerate(diagnoses)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                answer, prompt = future.result()
                if answer is not None:
                    answers.append(answer)
                    input_indices.append(index)
                if prompt:
                    prompts.append(prompt)
            except Exception as exc:
                diagnosis = diagnoses[index]
                print(
                    f"[Reflection1120] failed disease={getattr(diagnosis, 'disease_name', 'unknown')}: "
                    f"{type(exc).__name__}: {exc}"
                )

    # Match the 1120 node's as_completed accumulation order; Final receives
    # the same answer ordering behavior as the legacy route.
    return ReflectionOutput(ans=answers), "\n\n".join(prompts), input_indices
