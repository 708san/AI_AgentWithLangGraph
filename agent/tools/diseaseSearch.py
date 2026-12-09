"""Disease-identity search used by the legacy diagnosis route."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ..state.state_types import State, InformationItem
from .candidate_metadata import canonical_omim_id
from .disease_information_search import search_disease_information_with_diagnostics
from ..llm.llm_wrapper import extract_text_content


def summarize_text(text: str, llm: Any) -> str:
    """Backward-compatible helper retained for older unit-test callers.

    The disease search path no longer calls this helper; retrieved provider
    text is intentionally kept un-generalized.
    """
    message = llm.generate(text)
    return extract_text_content(message).strip()


DISEASE_SEARCH_MAX_WORKERS = max(1, int(os.getenv("DISEASE_SEARCH_MAX_WORKERS", "4")))
DISEASE_SEARCH_PUBMED_MAX_RESULTS = max(
    1, int(os.getenv("DISEASE_SEARCH_PUBMED_MAX_RESULTS", "2"))
)


def _value(item: Any, key: str, default: Any = "") -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _candidate_identity(item: Any) -> tuple[str, str | None]:
    disease_name = str(
        _value(item, "disease_name", "") or _value(item, "disease_name_en", "") or ""
    ).strip()
    omim_id = canonical_omim_id(
        _value(item, "OMIM_id", "") or _value(item, "omim_id", "")
    )
    return disease_name, omim_id


def _annotate_candidate_sources(
    records: list[InformationItem],
    disease_name: str,
    omim_id: str | None,
) -> list[InformationItem]:
    """Attach canonical candidate identity before records enter legacy memory."""
    candidate_id = omim_id or f"DISEASE:{disease_name.upper()}"
    annotated = []
    for index, record in enumerate(records):
        item = dict(record)
        item["candidate_ids"] = [candidate_id]
        item["OMIM_id"] = omim_id
        provider = str(item.get("provider") or "").casefold()
        default_source_type = (
            "database"
            if provider in {"medgen", "genereviews", "orphadata"}
            else "literature"
        )
        item.setdefault("source_type", default_source_type)
        item.setdefault("retrieval_status", "retrieved")
        item.setdefault("content_type", "database_record")
        item.setdefault(
            "source_id",
            f"legacy:{candidate_id}:{item.get('provider', 'provider')}:{index}",
        )
        annotated.append(item)
    return annotated


def diseaseSearchForDiagnosis(state: State) -> dict[str, list[InformationItem]]:
    """Search candidate diseases by disease name and OMIM ID only.

    Wikipedia and patient-HPO-driven disease search are intentionally not used
    here. Results preserve provider wording; no LLM summarization is performed
    at retrieval time. HPO web search remains a separate upstream node for the
    existing legacy flow.
    """
    print(
        "🔬 疾患同一性検索を開始します "
        "（MedGen + identity-only PubMed + GeneReviews；Orphadataは無効）..."
    )
    start_time = time.time()
    tentative = state.get("tentativeDiagnosis")
    answers = getattr(tentative, "ans", None) if tentative is not None else None
    if not answers:
        print("暫定診断がないため、疾患検索をスキップします。")
        return {"memory": list(state.get("memory", []) or [])}

    candidates: list[tuple[str, str | None]] = []
    seen: set[tuple[str, str | None]] = set()
    for item in answers:
        identity = _candidate_identity(item)
        if not identity[0] or identity in seen:
            continue
        seen.add(identity)
        candidates.append(identity)

    workers = min(len(candidates), DISEASE_SEARCH_MAX_WORKERS) if candidates else 1
    print(
        f"  - candidates={len(candidates)} max_workers={workers} "
        f"pubmed_max_results={DISEASE_SEARCH_PUBMED_MAX_RESULTS}"
    )
    results_by_index: list[list[InformationItem]] = [[] for _ in candidates]

    def search_one(index: int, identity: tuple[str, str | None]):
        disease_name, omim_id = identity
        try:
            records, diagnostics = search_disease_information_with_diagnostics(
                disease_name,
                omim_id=omim_id,
                max_pubmed_results=DISEASE_SEARCH_PUBMED_MAX_RESULTS,
            )
            return index, (
                _annotate_candidate_sources(records, disease_name, omim_id)
                + _annotate_candidate_sources(diagnostics, disease_name, omim_id)
            )
        except Exception as exc:
            print(
                f"[DiseaseSearch] failed disease={disease_name!r} "
                f"omim={omim_id!r}: {type(exc).__name__}: {exc}"
            )
            return index, [_annotate_candidate_sources([
                {
                    "provider": "DiseaseSearch",
                    "title": "Disease search status: failed",
                    "content": "",
                    "disease_name": disease_name,
                    "OMIM_id": omim_id,
                    "retrieval_status": "request_failed",
                    "content_type": "retrieval_diagnostic",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "include_in_llm": False,
                }
            ], disease_name, omim_id)[0]]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(search_one, index, identity): index
            for index, identity in enumerate(candidates)
        }
        for future in as_completed(futures):
            index, results = future.result()
            results_by_index[index] = results

    memory = list(state.get("memory", []) or [])
    existing_urls = {
        item.get("url") for item in memory if isinstance(item, dict) and item.get("url")
    }
    added = 0
    for disease_results in results_by_index:
        for item in disease_results:
            url = item.get("url")
            if url and url in existing_urls:
                continue
            memory.append(item)
            if url:
                existing_urls.add(url)
            added += 1

    print(
        f"✅ 疾患同一性検索完了 ({time.time() - start_time:.2f}s, {added}件追加)"
    )
    return {"memory": memory}
