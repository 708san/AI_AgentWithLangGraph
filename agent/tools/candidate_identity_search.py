"""Candidate disease identity retrieval projected into the v2 source ledger."""

from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..state.state_types import SourceRecord
from .candidate_metadata import canonical_omim_id, enrich_candidates, names_compatible
from .disease_information_search import search_disease_information_with_diagnostics


def _content_type(item: dict) -> str:
    raw = str(item.get("content_type") or "").casefold()
    if raw in {"abstract", "full_text", "database_record", "search_snippet", "tool_result"}:
        return raw
    provider = str(item.get("provider") or "").casefold()
    return "abstract" if provider == "pubmed" else "database_record"


def search_candidate_identity_information(state) -> tuple[list[SourceRecord], list[dict]]:
    """Search Tentative diseases by identity and attach records to v2 IDs.

    Retrieval diagnostics are returned separately; only actual provider records
    become SourceRecord objects and are eligible for LLM evidence processing.
    """
    candidates = enrich_candidates(state.get("mergedDiseaseCandidates", []) or [])
    tentative = state.get("tentativeDiagnosis")
    tentative_items = list(getattr(tentative, "ans", []) or [])

    def is_in_tentative_differential(candidate, item) -> bool:
        item_omim = canonical_omim_id(getattr(item, "OMIM_id", None))
        candidate_omim = canonical_omim_id(candidate.OMIM_id)
        if item_omim and candidate_omim:
            return item_omim == candidate_omim
        return names_compatible(
            str(getattr(item, "disease_name", "") or ""),
            candidate.disease_name,
            candidate.synonyms or [],
        )

    # 1120 searched the literal disease name and OMIM emitted by Tentative,
    # deduplicating exact identity pairs. Keep those query terms; only map the
    # resulting records back to canonical v2 candidate IDs for State.
    queries: list[tuple[str, str | None, list]] = []
    query_indexes: dict[tuple[str, str | None], int] = {}
    for item in tentative_items:
        disease_name = str(getattr(item, "disease_name", "") or "").strip()
        omim_id = canonical_omim_id(getattr(item, "OMIM_id", None))
        key = (disease_name, omim_id)
        if not disease_name or key in query_indexes:
            continue
        matched = [candidate for candidate in candidates if is_in_tentative_differential(candidate, item)]
        if not matched:
            continue
        query_indexes[key] = len(queries)
        queries.append((disease_name, omim_id, matched))
    if not queries:
        return list(state.get("sources", []) or []), []

    workers = max(1, int(os.getenv("DISEASE_SEARCH_MAX_WORKERS", "4")))
    results: list[tuple[list[dict], list[dict]] | None] = [None] * len(queries)

    def search_one(index, query):
        disease_name, omim_id, _ = query
        records, diagnostics = search_disease_information_with_diagnostics(
            disease_name,
            omim_id=omim_id,
            max_pubmed_results=max(1, int(os.getenv("DISEASE_SEARCH_PUBMED_MAX_RESULTS", "2"))),
        )
        return index, (records, diagnostics)

    with ThreadPoolExecutor(max_workers=min(workers, len(queries))) as executor:
        future_to_index = {
            executor.submit(search_one, index, query): index
            for index, query in enumerate(queries)
        }
        for future in as_completed(future_to_index):
            try:
                index, result = future.result()
                results[index] = result
            except Exception as exc:
                # Failure is recorded against the exact candidate/provider
                # separately from an empty successful search.
                index = future_to_index[future]
                results[index] = ([], [{
                    "provider": "DiseaseSearch",
                    "status": "request_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }])

    sources = list(state.get("sources", []) or [])
    diagnostics_out: list[dict] = []
    known_source_ids = {source.source_id for source in sources}
    sources_by_url = {source.url: source for source in sources if source.url}
    for (disease_name, omim_id, matched_candidates), result in zip(queries, results):
        candidate = matched_candidates[0]
        if result is None:
            diagnostics_out.append({
                "candidate_id": candidate.candidate_id,
                "provider": "candidate_identity_search",
                "status": "request_failed",
            })
            continue
        records, diagnostics = result
        for status in diagnostics:
            diagnostics_out.append({
                **status,
                "candidate_id": candidate.candidate_id,
                "disease_name": disease_name,
                "OMIM_id": omim_id,
            })
        for index, item in enumerate(records):
            provider = str(item.get("provider") or item.get("source") or "External source")
            title = str(item.get("title") or provider)
            identifier = str(item.get("identifier") or item.get("source_id") or "") or None
            source_key = identifier or f"{provider}|{title}|{index}"
            url = str(item.get("url") or "") or None
            candidate_ids = [possible.candidate_id for possible in matched_candidates]
            # One Orphanet record may map to multiple OMIM candidates. Keep a
            # single source record for the URL, but preserve every candidate
            # association instead of silently dropping later mappings.
            if url and url in sources_by_url:
                existing = sources_by_url[url]
                existing.candidate_ids = list(dict.fromkeys(
                    [*existing.candidate_ids, *candidate_ids]
                ))
                continue
            content = str(item.get("raw_content") or item.get("content") or "")
            if not content.strip():
                continue
            digest = hashlib.sha1(
                f"{','.join(candidate_ids)}|{provider}|{source_key}".encode("utf-8")
            ).hexdigest()[:12]
            source_id = f"SRC-ID-{digest}"
            if source_id in known_source_ids:
                continue
            source_type = str(item.get("source_type") or "database")
            if source_type not in {"literature", "database"}:
                source_type = "database"
            sources.append(SourceRecord(
                source_id=source_id,
                source_type=source_type,
                source_name=provider,
                title=title,
                url=url,
                identifier=identifier,
                pmid=str(item.get("pmid") or "") or None,
                candidate_ids=candidate_ids,
                disease_name=disease_name,
                OMIM_id=omim_id,
                content_type=_content_type(item),
                raw_content=content,
                search_query=str(item.get("search_query") or "") or None,
                citation_allowed=bool(item.get("url") or identifier),
            ))
            known_source_ids.add(source_id)
            if url:
                sources_by_url[url] = sources[-1]
    return sources, diagnostics_out
