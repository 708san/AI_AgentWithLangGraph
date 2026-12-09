import copy
import os
import re

from .state.state_types import (
    State,
    DiagnosisOutput,
    DiagnosisFormatV2,
    DiagnosisOutputV2,
    ReflectionFormatV2,
    ReflectionOutput,
    ReflectionOutputV2,
)
from .tools.pcf_api import callingPCF
from .tools.diagnosis import createDiagnosis
from .tools.diagnosis import createDiagnosisV2
from .tools.ZeroShot import createZeroshot
from .tools.make_HPOdic import make_hpo_dic
from .tools.reflection import create_reflection, create_reflection_v2
from .tools.diseaseSearch import diseaseSearchForDiagnosis
from .tools.diseaseNormalize import diseaseNormalizeForDiagnosis, normalize_pcf_results, normalize_gestalt_results, normalize_zeroshot_results
from .tools.candidate_metadata import canonical_omim_id, names_compatible
from .tools.finalDiagnosis import createFinalDiagnosis
from .tools.gestaltMathcher import call_gestalt_matcher_api
from .tools.HPOwebReserch import search_hpo_terms
from .tools.embeddingSearchWithHPO import embedding_search_with_hpo
from .tools.rankingMerge import merge_ranked_disease_candidates
from .tools.phenobrain_api import call_phenobrain
from .tools.candidate_metadata import enrich_candidates
from .tools.literature_search import search_literature_for_candidates
from .tools.evidence_extraction import extract_evidence_for_candidates
from .tools.evidence_validation import validate_v2_output
from .tools.candidate_identity_search import search_candidate_identity_information
from .utils.reasoning import attach_diagnosis_reasoning, attach_reflection_reasoning
from .utils.language_quality import repair_obvious_language_mixing

from .utils.result_saver import save_result
from .utils.profiler import profile_node

from concurrent.futures import ThreadPoolExecutor, as_completed


# Keep the default conservative for Azure OpenAI RPM/TPM quotas.  Batch
# runners expose this as --reflection-max-workers and set the environment
# before importing the pipeline.
REFLECTION_MAX_WORKERS = int(os.getenv("REFLECTION_MAX_WORKERS", "2"))


def _empty_reflection_output() -> ReflectionOutput:
    return ReflectionOutput(ans=[])

@profile_node
def BeginningOfFlowNode(state: State):
    print("BeginningOfFlowNode called")
    state["depth"] += 1
    print(f"Current depth: {state['depth']}")
    # reset Diagnosis and Reflection when starting a new flow
    
    return {"depth": state["depth"], "tentativeDiagnosis": None, "reflection": None}

@profile_node
@save_result("HPOwebSearchNode")
def HPOwebSearchNode(state: State):
    print("HPOwebSearchNode called")
    try:
        webresources = search_hpo_terms(state)
        state["webresources"] = state.get("webresources", []) + webresources
        return {"webresources": state["webresources"]}
    except Exception as e:
        print(f"Error in HPOwebSearchNode: {e}")
        return {"webresources": state.get("webresources", [])}
    
@profile_node
@save_result("DiseaseSearchWithHPONode")
def DiseaseSearchWithHPONode(state: State):
    """
    Searches for diseases with similar phenotypes based on the patient's HPO list using embedding vector search.
    """
    print("DiseaseSearchWithHPONode called")

    # Following the design principle of passing the state to tool functions.
    # It is expected that the search_phenotypes_by_embedding function will:
    # 1. Extract the hpo_list from the state.
    # 2. Execute the search.
    # 3. Return the results as a List[PhenotypeSearchFormat].
    search_results = embedding_search_with_hpo(state)
    
    if not search_results:
        print("Phenotype search returned no results.")
        return {}
        
    return {"phenotypeSearchResult": search_results}


@profile_node
def PCFnode(state: State):
    print("PCFnode called")
    depth = state.get("depth", 0)
    hpo_list = state["hpoList"]
    if not hpo_list:
        return {"pubCaseFinder": []}
    result = callingPCF(hpo_list, depth)
    return {"pubCaseFinder": result}

@profile_node
@save_result("PhenoBrainNode")
def PhenoBrainNode(state: State):
    print("PhenoBrainNode called")
    if not state.get("use_phenobrain", False):
        return {"phenoBrain": []}
    hpo_list = state.get("hpoList", [])
    if not hpo_list:
        return {"phenoBrain": []}
    results = call_phenobrain(hpo_list)
    for result in results or []:
        result["omim_id"] = canonical_omim_id(result.get("omim_id"))
    return {"phenoBrain": results}

@profile_node
@save_result("NormalizePCFNode")
def NormalizePCFNode(state: State):
    """PCFの結果に含まれる病名をOMIM IDに基づいて正規化する"""
    print("NormalizePCFNode called")
    normalized_results = normalize_pcf_results(state)
    if not normalized_results:
        return {}
    return {"pubCaseFinder": normalized_results}

@profile_node
def GestaltMatcherNode(state: State):
    print("GestaltMatcherNode called")
    image_path = state.get("imagePath", None)
    depth = state.get("depth", 0)
    result_loader = state.get("gestalt_matcher_result_loader")
    if not image_path and not result_loader:
        print("No image path provided.")
        return {"GestaltMatcher": []}
    try:
        gestalt_results = (
            result_loader()
            if result_loader
            else call_gestalt_matcher_api(image_path, depth)
        )
        if isinstance(gestalt_results, dict):
            gestalt_results = (
                gestalt_results.get("GestaltMatcher")
                or gestalt_results.get("results")
                or gestalt_results.get("data")
                or []
            )
        syndrome_list = []
        for rank, res in enumerate(gestalt_results, 1):
            api_rank = res.get("rank")
            raw_distance = res.get("distance")
            if raw_distance is None:
                raw_distance = res.get("gestalt_score")
            syndrome_list.append({
                "subject_id": res.get("subject_id", ""),
                "syndrome_name": res.get("syndrome_name", ""),
                "omim_id": canonical_omim_id(res.get("omim_id")) or "",
                "image_id": res.get("image_id", ""),
                "score": res.get("score"),
                "rank": api_rank if api_rank is not None else rank,
                "rank_source": "api" if api_rank is not None else "agent_enumeration",
                "raw_distance": raw_distance,
            })
        return {"GestaltMatcher": syndrome_list}
    except Exception as e:
        print(f"Error calling GestaltMatcher API: {e}")
        return {"GestaltMatcher": []}
    
@profile_node    
@save_result("NormalizeGestaltMatcherNode")
def NormalizeGestaltMatcherNode(state: State):
    """GestaltMatcherの結果に含まれる病名をOMIM IDに基づいて正規化する"""
    print("NormalizeGestaltMatcherNode called")
    normalized_results = normalize_gestalt_results(state)
    if not normalized_results:
        return {}
    return {"GestaltMatcher": normalized_results}

@profile_node
def createHPODictNode(state: State):
    print("createHPODictNode called")
    hpo_list = state.get("hpoList", [])
    hpo_dict = make_hpo_dic(hpo_list, None)
    return {"hpoDict": hpo_dict}

@profile_node
def createAbsentHPODictNode(state: State):
    print("createAbsentHPODictNode called")
    absent_hpo_list = state.get("absentHpoList", [])
    absent_hpo_dict = make_hpo_dic(absent_hpo_list, None)
    return {"absentHpoDict": absent_hpo_dict}

@profile_node
def createZeroShotNode(state: State):
    """Generate reasoned Zero-shot output while keeping reasons log-only."""
    print("createZeroShotNode called")
    hpo_dict = state.get("hpoDict", {})
    if state.get("zeroShotResult") is not None:
        return {"zeroShotResult": state["zeroShotResult"]}
    if hpo_dict:
        reasoning = {}
        result, prompt = createZeroshot(state, reasoning_sink=reasoning.update)
        if result:
            # Keep an independent pre-normalization snapshot for evaluation.
            # The reasoned LLM payload remains outside the graph State.
            return {
                "result": {
                    "zeroShotResult": result,
                    "zeroShotRaw": copy.deepcopy(result),
                },
                "prompt": prompt,
                "zeroShotReasoning": reasoning,
            }
    return {"zeroShotResult": None}

@profile_node
@save_result("NormalizeZeroShotNode")
def NormalizeZeroShotNode(state: State):
    """ZeroShotの病名を正規化し、全候補を連続rankで保持する"""
    print("NormalizeZeroShotNode called")
    # stateから値を取り出すのではなく、stateをそのまま渡す
    normalized_result = normalize_zeroshot_results(state)
    if not normalized_result:
        return {}
    # 既存のキー 'zeroShotResult' を上書きする
    return {
        "zeroShotResult": normalized_result,
        "zeroShotValidation": state.get("zeroShotValidation", []),
    }

@profile_node
@save_result("mergeCandidateResultsNode")
def mergeCandidateResultsNode(state: State):
    """各ツールの順位付き疾患候補を疾患単位に統合する"""
    print("mergeCandidateResultsNode called")
    merged_candidates = merge_ranked_disease_candidates(state)
    return {"mergedDiseaseCandidates": merged_candidates}

@profile_node
@save_result("createDiagnosisNode")
def createDiagnosisNode(state: State):
    """
    Gathers all preliminary reports and generates a tentative diagnosis by synthesizing them.
    """
    print("createDiagnosisNode called")
    
    # The createDiagnosis function now takes the entire state as input.
    # It will handle extracting all necessary information internally.
    validation = None
    if state.get("evidence_mode") == "v2":
        result, prompt, validation = createDiagnosisV2(state)
    else:
        result, prompt = createDiagnosis(state)
    
    if result:
        return {
            "tentativeDiagnosis": result,
            "tentativeRaw": copy.deepcopy(result),
            "tentativeValidation": validation,
            "prompt": prompt,
        }
    
    return {}


@profile_node
@save_result("diseaseNormalizeNode")
def diseaseNormalizeNode(state: State):
    print("diseaseNormalizeNode called")
    tentativeDiagnosis = state.get("tentativeDiagnosis", None)
    if state.get("evidence_mode") == "v2":
        if tentativeDiagnosis is not None:
            return {
                "tentativeDiagnosis": diseaseNormalizeForDiagnosis(
                    tentativeDiagnosis,
                    deduplicate_omim=True,
                )
            }
        return {"tentativeDiagnosis": None}
    if tentativeDiagnosis is not None:
        normalizedDiagnosis = diseaseNormalizeForDiagnosis(tentativeDiagnosis)
        return {"tentativeDiagnosis": normalizedDiagnosis}
    return {"tentativeDiagnosis": None}

@profile_node
def diseaseSearchNode(state: State):
    print("diseaseSearchNode called")
    
    return diseaseSearchForDiagnosis(state)

@profile_node
@save_result("reflectionNode")
def reflectionNode(state: State):
    print("reflectionNode called")
    if state.get("evidence_mode") == "v2":
        reflection_result, prompt, input_indices = create_reflection_v2(state)
        return {
            "reflection": reflection_result,
            "reflection_input_indices": input_indices,
            "prompt": prompt,
        }

    tentativeDiagnosis = state.get("tentativeDiagnosis")
    hpo_dict = state.get("hpoDict")
    
    if tentativeDiagnosis and hpo_dict and hasattr(tentativeDiagnosis, 'ans'):
        diagnosis_to_judge_lis = tentativeDiagnosis.ans
        if not diagnosis_to_judge_lis:
            return {"reflection": _empty_reflection_output()}

        reflection_result_list = []
        prompts = []
        
        # 並列実行関数
        def process_single_reflection(diagnosis_to_judge):
            try:
                reflection_result, prompt = create_reflection(state, diagnosis_to_judge)
                return reflection_result, prompt
            except Exception as e:
                print(f"[ERROR] Reflection failed for {diagnosis_to_judge.disease_name}: {e}")
                return None, None
        
        max_workers = min(len(diagnosis_to_judge_lis), REFLECTION_MAX_WORKERS)
        print(f"[Reflection] max_workers={max_workers}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_diagnosis = {
                executor.submit(process_single_reflection, diagnosis): diagnosis 
                for diagnosis in diagnosis_to_judge_lis
            }

            for future in as_completed(future_to_diagnosis):
                diagnosis = future_to_diagnosis[future]
                try:
                    reflection_result, prompt = future.result()
                    if reflection_result:
                        reflection_result_list.append(reflection_result)
                        prompts.append(prompt)
                except Exception as e:
                    print(f"[ERROR] Future exception for {diagnosis.disease_name}: {e}")
        
        if not reflection_result_list:
            return {"reflection": _empty_reflection_output()}
        
        reflection_output = ReflectionOutput(ans=reflection_result_list)
        return {"reflection": reflection_output, "prompt": prompts}
    
    return {"reflection": _empty_reflection_output()}


@profile_node
@save_result("finalDiagnosisNode")
def finalDiagnosisNode(state: State):
    print("finalDiagnosisNode called")
    if state.get("evidence_mode") == "v2":
        from .tools.finalDiagnosis import createFinalDiagnosisV2
        final_diagnosis, prompt = createFinalDiagnosisV2(state)
        return {"finalDiagnosis": final_diagnosis, "prompt": prompt}
    finalDiagnosis, prompt = createFinalDiagnosis(state)
    return {"finalDiagnosis": finalDiagnosis, "prompt": prompt}

@profile_node
@save_result("diseaseNormalizeForFinalNode")
def diseaseNormalizeForFinalNode(state: State):
    print("diseaseNormalizeForFinalNode called")
    finalDiagnosis = state.get("finalDiagnosis", None)
    if finalDiagnosis is not None:
        normalizedDiagnosis = diseaseNormalizeForDiagnosis(finalDiagnosis)
        return {"finalDiagnosis": normalizedDiagnosis}
    return {"finalDiagnosis": None}


@profile_node
def candidateMetadataNode(state: State):
    """Enrich the canonical v2 candidate records before diagnosis/search."""
    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    return {"mergedDiseaseCandidates": candidates}


@profile_node
def literatureSearchNode(state: State):
    """Retrieve literature for the legacy-ranked differential.

    The old flow searched the diagnoses produced by the first diagnostic
    synthesis, not every raw tool candidate.  Keep the v2 source/evidence
    format, but restore that important scope boundary so low-ranked noise does
    not consume retrieval and reasoning budget.
    """
    # The legacy flow searched the complete initial differential.  Top-5 is a
    # public Final output limit, not a retrieval boundary.
    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    existing_sources = list(state.get("sources", []) or [])
    is_retry = bool(state.get("reflection"))
    retry_candidate_ids = {
        item.candidate_id
        for item in (getattr(state.get("reflection"), "ans", []) or [])
        if item.literature_status in {"not_retrieved", "insufficient"}
    }
    sources = search_literature_for_candidates(
        candidates,
        hpo_dict=state.get("hpoDict", {}),
        existing_sources=existing_sources,
        retry=is_retry,
        retry_candidate_ids=retry_candidate_ids if is_retry else None,
    )
    result = {"sources": sources}
    if is_retry:
        result["flow_iteration"] = state.get("flow_iteration", 0) + 1
    return result


@profile_node
@save_result("candidateIdentitySearchNode")
def candidateIdentitySearchNode(state: State):
    """Retrieve MedGen/PubMed/GeneReviews records for Tentative candidates."""
    sources, diagnostics = search_candidate_identity_information(state)
    memory = []
    for source in sources:
        memory.append({
            "provider": source.source_name,
            "source": source.source_name,
            "source_type": source.source_type,
            "source_id": source.source_id,
            "title": source.title,
            "url": source.url or "",
            "content": source.raw_content,
            "raw_content": source.raw_content,
            # Keep all candidate links for shared records; candidate IDs in
            # this run use OMIM identifiers where available, as expected by
            # the 1120 Reflection matcher.
            "candidate_ids": list(source.candidate_ids or []),
            "disease_name": source.disease_name or "",
            "OMIM_id": source.OMIM_id,
            "retrieval_status": "retrieved",
            "include_in_llm": bool(source.raw_content.strip()),
            "search_query": source.search_query or "",
        })
    return {
        "sources": sources,
        "memory": memory,
        "retrieval_diagnostics": diagnostics,
    }


@profile_node
def evidenceExtractionNode(state: State):
    """Postprocess 1120 reasoning into the v2 evidence/output contract."""
    final_diagnosis = state.get("finalDiagnosis")
    all_candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])

    def match_candidate(item):
        omim = canonical_omim_id(getattr(item, "OMIM_id", None))
        disease_name = str(
            getattr(item, "disease_name", "")
            or getattr(item, "disease_name_en", "")
            or ""
        )
        disease_name = re.sub(r"\(?\s*OMIM:\s*\d+\s*\)?", " ", disease_name, flags=re.I)
        if omim:
            matched = next(
                (candidate for candidate in all_candidates if canonical_omim_id(candidate.OMIM_id) == omim),
                None,
            )
            if matched is not None:
                return matched
        return next((
            candidate for candidate in all_candidates
            if names_compatible(disease_name, candidate.disease_name, candidate.synonyms or [])
        ), None)

    legacy_final_items = list(getattr(final_diagnosis, "ans", []) or [])
    selected_ids = {
        matched.candidate_id
        for item in legacy_final_items
        if (matched := match_candidate(item)) is not None
    }
    candidates = [
        candidate for candidate in all_candidates if candidate.candidate_id in selected_ids
    ]
    extracted = extract_evidence_for_candidates(
        candidates=candidates,
        sources=state.get("sources", []) or [],
        hpo_dict=state.get("hpoDict", {}),
        absent_hpo_dict=state.get("absentHpoDict", {}) if state.get("use_absentHPO") else {},
        llm=state.get("llm"),
    )
    existing = list(state.get("evidence", []) or [])
    evidence_by_id = {item.evidence_id: item for item in existing}
    evidence_by_id.update({item.evidence_id: item for item in extracted})
    evidence = list(evidence_by_id.values())
    source_by_id = {
        source.source_id: source
        for source in (state.get("sources", []) or [])
    }
    evidence_by_candidate = {}
    for item in evidence:
        source = source_by_id.get(item.source_id)
        if (
            item.support == "supports"
            and source is not None
            and source.citation_allowed
            and source.source_type in {"literature", "database"}
        ):
            evidence_by_candidate.setdefault(item.candidate_id, []).append(item.evidence_id)

    # Citation IDs are attached only after diagnosis ranking. They therefore
    # cannot influence Reflection or Final decisions.
    def output_literature_status(candidate_id):
        if evidence_by_candidate.get(candidate_id):
            return "supported"
        if any(
            candidate_id in (source.candidate_ids or [])
            and source.source_type in {"literature", "database"}
            and bool(source.raw_content.strip())
            for source in source_by_id.values()
        ):
            return "insufficient"
        return "not_retrieved"

    # Convert only after 1120 Tentative, Reflection and Final reasoning have
    # completed. This DTO and citation linking are output projection work.
    final_answers = []
    for old_item in legacy_final_items:
        candidate = match_candidate(old_item)
        if candidate is None:
            continue
        description = str(getattr(old_item, "description", "") or "").strip()
        description = re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", description)
        final_answers.append(DiagnosisFormatV2(
            candidate_id=candidate.candidate_id,
            disease_name_en=candidate.disease_name,
            disease_name_ja=candidate.disease_name,
            OMIM_id=canonical_omim_id(candidate.OMIM_id),
            rank=len(final_answers) + 1,
            description_en=description or "Final diagnosis selected by the 1120 reasoning route.",
            description_ja=description or "Final diagnosis selected by the 1120 reasoning route.",
            evidence_ids=list(dict.fromkeys(evidence_by_candidate.get(candidate.candidate_id, []))),
            literature_status=output_literature_status(candidate.candidate_id),
        ))
    final_v2 = DiagnosisOutputV2(ans=final_answers, evidence=evidence)
    final_v2.ans = repair_obvious_language_mixing(
        state.get("llm"), final_v2.ans, (("description_en", "description_ja"),)
    )

    old_reflection = state.get("reflection")
    reflection_answers = []
    tentative_items = list(getattr(state.get("tentativeDiagnosis"), "ans", []) or [])
    reflection_input_indices = list(state.get("reflection_input_indices", []) or [])
    for reflection_index, old_item in enumerate(getattr(old_reflection, "ans", []) or []):
        input_index = (
            reflection_input_indices[reflection_index]
            if reflection_index < len(reflection_input_indices)
            else reflection_index
        )
        original_tentative = (
            tentative_items[input_index]
            if isinstance(input_index, int) and 0 <= input_index < len(tentative_items)
            else None
        )
        candidate = match_candidate(original_tentative) if original_tentative is not None else None
        candidate = candidate or match_candidate(old_item)
        if candidate is None:
            continue
        literature_assessment = getattr(old_item, "literature_assessment", "unavailable")
        literature_status = {
            "supportive": "supported",
            "contradictory": "contradictory",
            "mismatched": "contradictory",
            "limited": "insufficient",
            "unavailable": "not_retrieved",
        }.get(literature_assessment, "not_retrieved")
        patient_summary = str(getattr(old_item, "PatientSummary", "") or "")
        diagnosis_analysis = str(getattr(old_item, "DiagnosisAnalysis", "") or "")
        reflection_answers.append(ReflectionFormatV2(
            candidate_id=candidate.candidate_id,
            disease_name_en=candidate.disease_name,
            disease_name_ja=candidate.disease_name,
            correctness=bool(getattr(old_item, "Correctness", False)),
            patient_summary_en=re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", patient_summary),
            patient_summary_ja=re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", patient_summary),
            diagnosis_analysis_en=re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", diagnosis_analysis),
            diagnosis_analysis_ja=re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", diagnosis_analysis),
            literature_basis_en="",
            literature_basis_ja="",
            tool_considerations_en="",
            tool_considerations_ja="",
            model_inference_en="",
            model_inference_ja="",
            uncertainty_en="",
            uncertainty_ja="",
            evidence_ids=list(dict.fromkeys(evidence_by_candidate.get(candidate.candidate_id, []))),
            literature_status=literature_status,
            retention_decision=getattr(old_item, "retention_decision", "uncertain"),
            phenotype_fit=getattr(old_item, "phenotype_fit", "unknown"),
            contradiction_status=getattr(old_item, "contradiction_status", "unknown"),
            literature_assessment=literature_assessment,
            decision_basis=getattr(old_item, "decision_basis", ""),
        ))
    reflection_v2 = ReflectionOutputV2(ans=reflection_answers)
    reflection_v2.ans = repair_obvious_language_mixing(
        state.get("llm"), reflection_v2.ans,
        (("patient_summary_en", "patient_summary_ja"),
         ("diagnosis_analysis_en", "diagnosis_analysis_ja")),
    )

    # Tentative also crosses into the public v2 contract only after all 1120
    # reasoning is complete. Its pre-search free-text reference numbers are
    # not v2 Evidence links, so clear them before the serializer adds valid
    # citations from the post-Final Evidence ledger.
    tentative = state.get("tentativeDiagnosis")
    tentative_answers = []
    for old_item in getattr(tentative, "ans", []) or []:
        candidate = match_candidate(old_item)
        if candidate is None:
            continue
        description = str(getattr(old_item, "description", "") or "").strip()
        description = re.sub(r"\[(?:\d+(?:\s*,\s*\d+)*)\]", "", description)
        tentative_answers.append(DiagnosisFormatV2(
            candidate_id=candidate.candidate_id,
            disease_name_en=candidate.disease_name,
            disease_name_ja=candidate.disease_name,
            OMIM_id=canonical_omim_id(candidate.OMIM_id),
            rank=len(tentative_answers) + 1,
            description_en=description,
            description_ja=description,
            evidence_ids=list(dict.fromkeys(evidence_by_candidate.get(candidate.candidate_id, []))),
            literature_status=output_literature_status(candidate.candidate_id),
        ))
    tentative_v2 = DiagnosisOutputV2(ans=tentative_answers, evidence=evidence)
    tentative_v2.ans = repair_obvious_language_mixing(
        state.get("llm"), tentative_v2.ans,
        (("description_en", "description_ja"),),
    )
    return {
        "evidence": evidence,
        "tentativeDiagnosis": tentative_v2,
        "finalDiagnosis": final_v2,
        "reflection": reflection_v2,
    }


@profile_node
def diagnosisOutputValidationNode(state: State):
    final_diagnosis = state.get("finalDiagnosis")
    if not isinstance(final_diagnosis, DiagnosisOutputV2):
        return {"validation_status": "partial", "validation_errors": ["finalDiagnosis is not DiagnosisOutputV2"]}
    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    preexisting_errors = list(getattr(final_diagnosis, "validation_errors", []) or [])
    validated = validate_v2_output(
        final_diagnosis,
        candidates=candidates,
        sources=state.get("sources", []) or [],
        evidence=state.get("evidence", []) or [],
    )
    validated.validation_errors = list(dict.fromkeys(preexisting_errors + validated.validation_errors))
    if validated.validation_errors:
        validated.validation_status = "failed"
    validated = attach_diagnosis_reasoning(
        validated,
        candidates,
        state.get("sources", []) or [],
        state.get("evidence", []) or [],
    )
    return {
        "finalDiagnosis": validated,
        "validation_status": validated.validation_status,
        "validation_errors": validated.validation_errors,
    }


"""
@save_result("reflectionNode")
def reflectionNode(state: State):
    print("reflectionNode called")
    tentativeDiagnosis = state.get("tentativeDiagnosis")
    hpo_dict = state.get("hpoDict")
    if tentativeDiagnosis and hpo_dict:
        diagnosis_to_judge_lis = tentativeDiagnosis.ans
        reflection_result_list = []
        prompts = []
        for diagnosis_to_judge in diagnosis_to_judge_lis:
            reflection_result, prompt = create_reflection(
                state, diagnosis_to_judge
            )
            reflection_result_list.append(reflection_result)
            prompts.append(prompt)
        print(type(reflection_result_list[0]))
        return {"reflection": {"ans": reflection_result_list}, "prompt": prompts}
    return {"reflection": None}
"""
