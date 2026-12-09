"""Disease-identity information retrieval for Tentative candidates.

This module deliberately does not search by patient HPO terms.  It retrieves
records for a candidate disease using its disease name and/or OMIM identifier,
and keeps the provider's wording rather than asking an LLM to generalize it.
"""

from __future__ import annotations

import re
import json
import os
import time
import xml.etree.ElementTree as ET
import fcntl
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from typing import Any
from urllib.parse import quote

import requests

from .candidate_metadata import canonical_omim_id
from .literature_search import (
    LiteratureProviderUnavailable,
    NCBI_BASE_URL,
    NCBI_BOOKS_OAI_BASE_URL,
    PUBMED_SEARCH_RETMAX,
    REQUEST_TIMEOUT,
    _clean_term,
    _request_json,
    _request_text,
    search_pubmed_articles_by_name,
)
from ..state.state_types import InformationItem


ORPHADATA_BASE_URL = os.environ.get(
    "ORPHADATA_BASE_URL", "https://api.orphadata.com"
).rstrip("/")
# Keep Orphadata opt-in until a deployment has confirmed direct API access.
# The published OpenAPI schema does not declare authentication; an optional
# APIM subscription key is supported for deployments that receive one.
ORPHADATA_ENABLED = str(os.environ.get("ORPHADATA_ENABLED", "0")).lower() not in {
    "0", "false", "no", "off"
}
ORPHADATA_API_KEY = os.environ.get("ORPHADATA_API_KEY", "").strip()
GENEREVIEWS_ENABLED = str(os.environ.get("GENEREVIEWS_ENABLED", "1")).lower() not in {
    "0", "false", "no", "off"
}
GENEREVIEWS_MAX_RESULTS = max(
    1, int(os.environ.get("GENEREVIEWS_MAX_RESULTS", "1"))
)


class GeneReviewsCatalogUnavailable(LiteratureProviderUnavailable):
    """The official GeneReviews catalog could not be enumerated."""
GENEREVIEWS_CATALOG_CACHE = os.environ.get(
    "GENEREVIEWS_CATALOG_CACHE",
    os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "knowledge", "gene_reviews_catalog.json",
    ),
)
GENEREVIEWS_CATALOG_SET = os.environ.get("GENEREVIEWS_CATALOG_SET", "GeneReviews")
_GENEREVIEWS_RUNTIME_CATALOG: list[dict[str, str]] = []
_GENEREVIEWS_RUNTIME_CATALOG_LOADED = False


def _diagnostic_record(
    provider: str,
    disease_name: str,
    omim_id: str | None,
    status: str,
    *,
    query: str = "",
    reason: str = "",
    result_count: int = 0,
    candidate_chapters: list[dict[str, str]] | None = None,
) -> InformationItem:
    """Create an audit-only provider status record.

    These records deliberately have no provider content and are excluded from
    Reflection/Final input.  They are retained in State so an empty provider
    result cannot be confused with a request or parsing failure.
    """
    candidate_id = canonical_omim_id(omim_id) or f"DISEASE:{_clean_term(disease_name).upper()}"
    return {
        "title": f"{provider} search status: {status}",
        "url": "",
        "content": "",
        "disease_name": _clean_term(disease_name),
        "candidate_ids": [candidate_id],
        "OMIM_id": canonical_omim_id(omim_id),
        "provider": provider,
        "source_type": "database" if provider in {"MedGen", "GeneReviews", "Orphadata"} else "literature",
        "content_type": "retrieval_diagnostic",
        "retrieval_status": status,
        "search_query": query,
        "source_id": f"status:{provider}:{candidate_id}:{status}",
        "include_in_llm": False,
        "attempted": True,
        "search_result_count": result_count,
        "failure_reason": reason,
        "candidate_chapters": candidate_chapters or [],
    }


def _medgen_query(disease_name: str, omim_id: str | None) -> str:
    canonical = canonical_omim_id(omim_id)
    if canonical:
        return f"{canonical.removeprefix('OMIM:')}[mim]"
    return f'"{_clean_term(disease_name)}"[exact title]'


def _text(node: ET.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def _repair_provider_text_encoding(value: str) -> str:
    """Repair the common UTF-8-as-Latin-1 artifact seen in Books-OAI text."""
    text = str(value or "")
    direct_replacements = {
        "Â®": "®", "Â©": "©", "Â±": "±", "Â°": "°", "Â·": "·",
        "â€™": "’", "â€œ": "“", "â€�": "”", "â€“": "–", "â€”": "—",
        "â€¦": "…", "Â ": " ",
    }
    for broken, fixed in direct_replacements.items():
        text = text.replace(broken, fixed)
    text = text.replace("\u00a0", " ")
    markers = ("Â", "Ã", "â€", "â€™", "â€œ")
    if not any(marker in text for marker in markers):
        return text
    # Some records contain a mixture of already-correct Unicode and
    # UTF-8-as-Latin-1 fragments.  The ignore-mode conversion repairs the
    # latter without discarding the complete provider record.
    try:
        candidate = text.encode("latin-1", errors="ignore").decode(
            "utf-8", errors="ignore"
        )
        if sum(text.count(marker) for marker in markers) > sum(
            candidate.count(marker) for marker in markers
        ):
            return candidate.replace("\u00a0", " ")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    return repaired


def _medgen_summary_xml(xml: str) -> list[dict[str, str]]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    records = []
    for node in root.findall(".//DocumentSummary"):
        title = _text(node.find("Title"))
        definition = _text(node.find("Definition"))
        concept_id = _text(node.find("ConceptId"))
        uid = node.attrib.get("uid", "")
        # ConceptMeta contains structured external identifiers and links.  We
        # keep its provider wording verbatim rather than flattening it into a
        # broad LLM-generated disease summary.
        concept_meta = _text(node.find("ConceptMeta"))
        records.append({
            "uid": uid,
            "title": title,
            "definition": definition,
            "concept_id": concept_id,
            "concept_meta": concept_meta,
        })
    return records


def search_medgen_record(
    disease_name: str,
    omim_id: str | None = None,
) -> list[InformationItem]:
    """Retrieve one identity-matched MedGen record without LLM summarization."""
    query = _medgen_query(disease_name, omim_id)
    session = requests.Session()
    search_xml = _request_text(
        session,
        f"{NCBI_BASE_URL}/esearch.fcgi",
        {
            "db": "medgen",
            "term": query,
            "retmode": "xml",
            "retmax": 5,
        },
    )
    if not search_xml:
        return []
    try:
        search_root = ET.fromstring(search_xml)
    except ET.ParseError:
        return []
    ids = [
        _text(node)
        for node in search_root.findall(".//IdList/Id")
        if _text(node)
    ]
    if not ids:
        return []

    summary_xml = _request_text(
        session,
        f"{NCBI_BASE_URL}/esummary.fcgi",
        {
            "db": "medgen",
            "id": ",".join(ids),
            "retmode": "xml",
        },
    )
    records = _medgen_summary_xml(summary_xml)
    results: list[InformationItem] = []
    for record in records:
        title = record["title"] or _clean_term(disease_name) or "MedGen record"
        lines = [
            f"Source: MedGen",
            f"Query: {query}",
            f"MedGen UID: {record['uid']}",
            f"MedGen Concept ID: {record['concept_id']}",
            f"Disease title: {title}",
        ]
        if record["definition"]:
            lines.append(f"Definition (provider text): {record['definition']}")
        if record["concept_meta"]:
            lines.append(f"Concept metadata (provider text): {record['concept_meta']}")
        uid = record["uid"]
        results.append({
            "title": title,
            "url": f"https://www.ncbi.nlm.nih.gov/medgen/{uid}" if uid else "https://www.ncbi.nlm.nih.gov/medgen/",
            "content": "\n".join(lines),
            "disease_name": _clean_term(disease_name),
            "provider": "MedGen",
            "source_type": "database",
            "content_type": "database_record",
            "retrieval_status": "retrieved",
            "search_query": query,
        })
    return results


def _provider_json(
    session: requests.Session,
    endpoint: str,
    params: dict[str, Any],
    provider: str,
    *,
    not_found_is_empty: bool = False,
) -> dict[str, Any]:
    """Get a JSON provider response while retaining a useful failure reason."""
    errors: list[str] = []
    payload = _request_json(
        session,
        endpoint,
        params,
        on_error=errors.append,
        not_found_is_empty=not_found_is_empty,
    )
    if errors:
        raise LiteratureProviderUnavailable(f"{provider}: {errors[-1]}")
    return payload


def _provider_json_text(payload: Any) -> str:
    """Keep structured provider data auditable without LLM generalisation."""
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        text = str(payload)
    return text


def _orphadata_items(payload: Any) -> list[dict[str, Any]]:
    """Normalise the documented Orphadata response envelope for display."""
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    data = payload.get("data", payload)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("results", "items", "disorders", "orphacodes"):
            value = data.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                return [value]
    return [data] if isinstance(data, dict) else []


def _normalise_omim_number(value: Any) -> str:
    return re.sub(r"\D", "", str(value or ""))


def _orpha_item_omim_match(item: dict[str, Any], omim_id: str) -> tuple[int, int] | None:
    """Return a validation/specificity score for the requested OMIM mapping."""
    target = _normalise_omim_number(omim_id)
    if not target:
        return None
    refs = item.get("ExternalReference") or item.get("external_reference") or []
    if isinstance(refs, dict):
        refs = [refs]
    best: tuple[int, int] | None = None
    for ref in refs:
        if not isinstance(ref, dict) or str(ref.get("Source") or "").casefold() != "omim":
            continue
        if _normalise_omim_number(ref.get("Reference")) != target:
            continue
        relation = str(ref.get("DisorderMappingRelation") or "").casefold()
        validation = str(ref.get("DisorderMappingValidationStatus") or "").casefold()
        # Exact mappings identify the requested OMIM disease most closely.
        validated = 1 if validation == "validated" else 0
        specificity = 3 if "exact" in relation or relation.startswith("e ") else 2
        score = (validated, specificity)
        if best is None or score > best:
            best = score
    return best


def _select_orphadata_item(
    items: list[dict[str, Any]],
    *,
    omim_id: str | None,
    disease_name: str,
    name_query: bool,
) -> dict[str, Any] | None:
    """Select only a record linked to the queried OMIM or exact disease name."""
    if omim_id:
        scored = [
            (score, item)
            for item in items
            if (score := _orpha_item_omim_match(item, omim_id)) is not None
        ]
        if not scored:
            return None
        return max(scored, key=lambda pair: pair[0])[1]

    if name_query:
        expected = re.sub(r"[^a-z0-9]+", " ", disease_name.casefold()).strip()
        exact_matches = []
        for item in items:
            preferred = str(item.get("Preferred term") or item.get("preferred_term") or item.get("name") or "")
            observed = re.sub(r"[^a-z0-9]+", " ", preferred.casefold()).strip()
            if expected and observed == expected:
                exact_matches.append(item)
        return exact_matches[0] if exact_matches else None
    return items[0] if items else None


def search_orphadata_record(
    disease_name: str,
    omim_id: str | None = None,
) -> list[InformationItem]:
    """Search Orphadata by OMIM first, then exact preferred disease name.

    The API returns Orphanet cross-references and nomenclature metadata.  It
    may require an ``ORPHADATA_API_KEY`` depending on the account/API tier;
    the adapter therefore treats a provider failure as a source-local miss.
    """
    if not ORPHADATA_ENABLED:
        return []
    session = requests.Session()
    if ORPHADATA_API_KEY:
        # The portal has used the APIM subscription-header convention.  Keep
        # the key out of URLs and therefore out of the literature cache key.
        session.headers.update({"Ocp-Apim-Subscription-Key": ORPHADATA_API_KEY})
    canonical = canonical_omim_id(omim_id)
    queries: list[tuple[str, dict[str, Any], str]] = []
    if canonical:
        queries.append((
            f"{ORPHADATA_BASE_URL}/rd-cross-referencing/omims/"
            f"{quote(canonical.removeprefix('OMIM:'), safe='')}",
            {"lang": "en"},
            f"OMIM:{canonical.removeprefix('OMIM:')}",
        ))
    cleaned_name = _clean_term(disease_name)
    if cleaned_name:
        queries.append((
            f"{ORPHADATA_BASE_URL}/rd-cross-referencing/orphacodes/names/"
            f"{quote(cleaned_name, safe='')}",
            {"lang": "en"},
            cleaned_name,
        ))

    results: list[InformationItem] = []
    for endpoint, params, query in queries:
        # Orphadata's OMIM cross-reference endpoint uses HTTP 404 when that
        # OMIM record has no Orphanet mapping. Treat this as a lookup miss and
        # continue to the exact disease-name query; actual transport/server
        # failures still surface as provider-unavailable diagnostics.
        payload = _provider_json(
            session,
            endpoint,
            params,
            "Orphadata",
            not_found_is_empty=True,
        )
        if not payload:
            continue
        items = _orphadata_items(payload)
        if not items:
            continue
        is_name_query = query == cleaned_name
        result = _select_orphadata_item(
            [item for item in items if isinstance(item, dict)],
            omim_id=canonical if not is_name_query else None,
            disease_name=cleaned_name,
            name_query=is_name_query,
        )
        if result is None:
            # A successful response that contains no identity-matched record
            # is not evidence for this candidate. Continue to the secondary
            # name query when available.
            continue
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        record_payload = {
            "data": {
                **({"__licence": data.get("__licence")} if isinstance(data, dict) and data.get("__licence") else {}),
                "results": [result],
            }
        }
        raw = _provider_json_text(record_payload)
        title = str(
            result.get("Preferred term")
            or result.get("preferred_term")
            or result.get("name")
            or f"Orphadata: {cleaned_name or query}"
        )
        orpha_code = str(result.get("ORPHAcode") or result.get("orpha_code") or "").strip()
        orpha_url = str(result.get("OrphanetURL") or result.get("orphanet_url") or "").strip()
        results.append({
            "title": title,
            "url": orpha_url or endpoint,
            "content": f"Source: Orphadata\nQuery: {query}\nProvider JSON:\n{raw}",
            "disease_name": cleaned_name,
            "provider": "Orphadata",
            "source_type": "database",
            "content_type": "database_record",
            "retrieval_status": "retrieved",
            "source_id": f"ORPHA:{orpha_code}" if orpha_code else None,
        })
        # OMIM is the stronger identity anchor; avoid adding the name result
        # when the OMIM result already supplied a record.
        if canonical and not is_name_query:
            break
    return results


def _books_summary_xml(xml: str) -> list[dict[str, str]]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    records: list[dict[str, str]] = []
    for node in root.findall(".//DocumentSummary"):
        record = {
            "id": node.attrib.get("uid", ""),
            "title": _text(node.find("Title")),
            "book_url": _text(node.find("BookUrl")),
            "book_name": _text(node.find("BookName")),
        }
        if record["id"] or record["title"]:
            records.append(record)
    return records


def _books_summary_json(payload: Any) -> list[dict[str, str]]:
    """Normalize the Books ESummary JSON response.

    Bookshelf stores the GeneReviews collection and chapter accession in the
    ``bookinfo``/``bookaccessionid`` fields.  They are not exposed as the
    ``BookName`` element assumed by the older XML parser.
    """
    if not isinstance(payload, dict):
        return []
    result = payload.get("result")
    if not isinstance(result, dict):
        return []
    records: list[dict[str, str]] = []
    for uid in result.get("uids", []):
        item = result.get(str(uid))
        if not isinstance(item, dict):
            continue
        bookinfo = _clean_term(item.get("bookinfo"))
        parent_titles = re.findall(
            r'<Parent[^>]+type="chapter"[^>]*>.*?<Title>(.*?)</Title>',
            bookinfo,
            flags=re.IGNORECASE,
        )
        parent_title = unescape(
            re.sub(r"<[^>]+>", " ", parent_titles[-1])
            if parent_titles else ""
        )
        records.append({
            "id": str(item.get("uid") or uid),
            "title": _clean_term(item.get("title")),
            "book_url": (
                f"https://www.ncbi.nlm.nih.gov/books/{item.get('accessionid')}/"
                if item.get("accessionid") else ""
            ),
            "book_name": bookinfo,
            "parent_title": _clean_term(parent_title),
            "book_accession_id": _clean_term(item.get("bookaccessionid")),
            "chapter_accession_id": _clean_term(item.get("chapteraccessionid")),
            "accession_id": _clean_term(item.get("accessionid")),
            "record_type": _clean_term(item.get("rtype")),
        })
    return records


def _gene_reviews_catalog_from_esearch(session: requests.Session) -> list[dict[str, str]]:
    """Build a chapter catalog from the official GeneReviews Books collection.

    NCBI does not expose GeneReviews as a usable OAI ``set``.  ``NBK1116`` is
    searchable in the Books database, however, and ESummary exposes the
    parent chapter accession for tables/sections.  We enumerate those objects
    and collapse them to one record per chapter.
    """
    search = _request_json(
        session,
        f"{NCBI_BASE_URL}/esearch.fcgi",
        {"db": "books", "term": "NBK1116", "retmode": "json", "retmax": 10000},
    )
    result = search.get("esearchresult") if isinstance(search, dict) else None
    if not isinstance(result, dict):
        return []
    count = int(result.get("count", 0) or 0)
    if count <= 0:
        return []
    ids = [str(value) for value in result.get("idlist", []) if str(value)]
    # ESearch may cap a single response. Fetch remaining pages deterministically.
    for start in range(len(ids), count, 10000):
        page = _request_json(
            session,
            f"{NCBI_BASE_URL}/esearch.fcgi",
            {
                "db": "books", "term": "NBK1116", "retmode": "json",
                "retstart": start, "retmax": 10000,
            },
        )
        page_result = page.get("esearchresult") if isinstance(page, dict) else None
        if not isinstance(page_result, dict):
            break
        ids.extend(str(value) for value in page_result.get("idlist", []) if str(value))
    chapters: dict[str, dict[str, str]] = {}
    for start in range(0, len(ids), 200):
        payload = _request_json(
            session,
            f"{NCBI_BASE_URL}/esummary.fcgi",
            {"db": "books", "id": ",".join(ids[start:start + 200]), "retmode": "json"},
        )
        for row in _books_summary_json(payload):
            if row.get("book_accession_id") != "NBK1116":
                continue
            chapter_id = row.get("chapter_accession_id") or ""
            chapter_title = row.get("parent_title") or ""
            if not chapter_id or not chapter_title:
                continue
            chapters.setdefault(chapter_id, {
                "id": chapter_id,
                "accession_id": chapter_id,
                "title": chapter_title,
                "book_accession_id": "NBK1116",
                "record_type": "chapter",
                "book_url": f"https://www.ncbi.nlm.nih.gov/books/{chapter_id}/",
            })
    return list(chapters.values())


def _gene_reviews_normalize(value: str) -> str:
    value = unescape(str(value or "")).casefold()
    value = re.sub(r"\bomim\s*:?\s*\d+\b", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _gene_reviews_query_terms(disease_name: str) -> list[str]:
    terms = []
    for part in re.split(r"\s*[;|]\s*", _clean_term(disease_name)):
        part = _clean_term(part)
        if part and part not in terms:
            terms.append(part)
    return terms or [_clean_term(disease_name)]


def _read_gene_reviews_catalog() -> list[dict[str, str]]:
    try:
        with open(GENEREVIEWS_CATALOG_CACHE, encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_gene_reviews_catalog(records: list[dict[str, str]]) -> bool:
    if not records:
        return False
    try:
        os.makedirs(os.path.dirname(GENEREVIEWS_CATALOG_CACHE) or ".", exist_ok=True)
        temporary = f"{GENEREVIEWS_CATALOG_CACHE}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, GENEREVIEWS_CATALOG_CACHE)
        return True
    except OSError:
        return False


def _gene_reviews_catalog_lock():
    lock_path = f"{GENEREVIEWS_CATALOG_CACHE}.lock"
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    handle = open(lock_path, "a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def _gene_reviews_catalog_from_oai(xml: str) -> list[dict[str, str]]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    records = []
    for record in root.findall(".//{*}record"):
        metadata = record.find(".//{*}metadata")
        if metadata is None:
            continue
        text = _text(metadata)
        accession = ""
        for tag in ("accessionid", "accession", "bookaccessionid"):
            node = metadata.find(f".//{{*}}{tag}")
            if node is not None and _text(node):
                accession = _text(node)
                if tag in {"accessionid", "accession"}:
                    break
        title_node = metadata.find(".//{*}title")
        title = _text(title_node)
        if not accession:
            match = re.search(r"\bNBK\d+\b", text, re.IGNORECASE)
            accession = match.group(0).upper() if match else ""
        if accession and title:
            records.append({
                "id": accession,
                "accession_id": accession,
                "title": title,
                "book_accession_id": "NBK1116",
                "record_type": "chapter",
                "book_url": f"https://www.ncbi.nlm.nih.gov/books/{accession}/",
            })
    return records


def _gene_reviews_oai_resumption_token(xml: str) -> str:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return ""
    node = root.find(".//{*}resumptionToken")
    return _text(node)


def _fetch_gene_reviews_catalog(session: requests.Session) -> list[dict[str, str]]:
    """Enumerate the current official GeneReviews chapter catalog."""
    records = _gene_reviews_catalog_from_esearch(session)
    if records:
        return records
    for set_name in (GENEREVIEWS_CATALOG_SET, "NBK1116"):
        records = []
        params: dict[str, str] = {
            "verb": "ListRecords",
            "set": set_name,
            "metadataPrefix": "nbk_ftext",
        }
        for _ in range(1000):
            xml = _request_text(session, NCBI_BOOKS_OAI_BASE_URL, params)
            if not xml:
                break
            records.extend(_gene_reviews_catalog_from_oai(xml))
            token = _gene_reviews_oai_resumption_token(xml)
            if not token:
                break
            params = {"verb": "ListRecords", "resumptionToken": token}
        if records:
            unique = {
                row.get("accession_id"): row
                for row in records
                if row.get("accession_id")
            }
            return list(unique.values())
    return []


def refresh_gene_reviews_catalog() -> list[dict[str, str]]:
    """Explicit administrator operation: fetch and atomically replace catalog."""
    global _GENEREVIEWS_RUNTIME_CATALOG, _GENEREVIEWS_RUNTIME_CATALOG_LOADED
    lock = _gene_reviews_catalog_lock()
    try:
        records = _fetch_gene_reviews_catalog(requests.Session())
        if not records:
            raise GeneReviewsCatalogUnavailable(
                "NCBI returned no usable GeneReviews chapter records; existing catalog was kept"
            )
        if not _write_gene_reviews_catalog(records):
            raise GeneReviewsCatalogUnavailable(
                f"Could not write GeneReviews catalog to {GENEREVIEWS_CATALOG_CACHE}"
            )
        _GENEREVIEWS_RUNTIME_CATALOG = records
        _GENEREVIEWS_RUNTIME_CATALOG_LOADED = True
        return records
    finally:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        finally:
            lock.close()


def _load_gene_reviews_catalog(session: requests.Session) -> list[dict[str, str]]:
    """Read the installed catalog only; runtime diagnosis never refreshes it."""
    del session  # Kept in the signature for compatibility with existing callers.
    global _GENEREVIEWS_RUNTIME_CATALOG, _GENEREVIEWS_RUNTIME_CATALOG_LOADED
    if not _GENEREVIEWS_RUNTIME_CATALOG_LOADED:
        _GENEREVIEWS_RUNTIME_CATALOG = _read_gene_reviews_catalog()
        _GENEREVIEWS_RUNTIME_CATALOG_LOADED = True
    return _GENEREVIEWS_RUNTIME_CATALOG


def _match_gene_reviews_catalog(
    catalog: list[dict[str, str]], disease_name: str,
) -> list[dict[str, str]]:
    terms = [_gene_reviews_normalize(value) for value in _gene_reviews_query_terms(disease_name)]
    terms = [value for value in terms if value]
    matches = []
    for row in catalog:
        title = _gene_reviews_normalize(row.get("title", ""))
        if not title:
            continue
        score = 0
        for term in terms:
            if title == term:
                score = max(score, 100)
            elif term in title or title in term:
                score = max(score, 80)
            else:
                overlap = len(set(term.split()) & set(title.split()))
                required = max(1, min(3, len(term.split())))
                if overlap >= required:
                    score = max(score, 50 + overlap)
        if score:
            matched = dict(row)
            matched["match_score"] = str(score)
            matches.append(matched)
    return sorted(matches, key=lambda row: int(row.get("match_score", "0")), reverse=True)


def search_gene_reviews_record(
    disease_name: str,
    omim_id: str | None = None,
) -> list[InformationItem]:
    """Find a candidate-matched GeneReviews chapter through NCBI Bookshelf.

    GeneReviews chapter titles are commonly gene-/phenotype-oriented rather
    than identical to an OMIM disease title.  Search the Books field for the
    GeneReviews collection and the candidate name across indexed fields; do
    not require the full disease name to occur in the chapter title.
    """
    if not GENEREVIEWS_ENABLED or not _clean_term(disease_name):
        return []
    session = requests.Session()
    terms = _gene_reviews_query_terms(disease_name)
    # The disease/phenotype name is retained as the identity anchor.  OMIM
    # itself is not assumed to be indexed in Bookshelf; callers resolve it to
    # the candidate name before this function is called.
    # The Books E-utilities endpoint does not currently return results for
    # ``GeneReviews[book]`` even though the Bookshelf web search documents a
    # GeneReviews book field.  Search the candidate title/fields first, then
    # verify the returned record's collection metadata below.
    queries = [
        f'"{term}"[Title]' for term in terms
    ] + [
        f'"{term}"[All Fields]' for term in terms
    ]
    summaries: list[dict[str, str]] = []
    selected_query = "catalog"
    catalog = _load_gene_reviews_catalog(session)
    if catalog:
        summaries = _match_gene_reviews_catalog(catalog, disease_name)
    else:
        selected_query = ""
        for query in queries:
            search_xml = _request_text(
                session,
                f"{NCBI_BASE_URL}/esearch.fcgi",
                {"db": "books", "term": query, "retmode": "xml", "retmax": 10},
            )
            if not search_xml:
                continue
            root = ET.fromstring(search_xml)
            ids = [_text(node) for node in root.findall(".//IdList/Id") if _text(node)]
            if not ids:
                continue
            summary_payload = _request_json(
                session,
                f"{NCBI_BASE_URL}/esummary.fcgi",
                {"db": "books", "id": ",".join(ids), "retmode": "json"},
            )
            summaries.extend(_books_summary_json(summary_payload))
            selected_query = query
            if any(
                item.get("record_type") == "chapter"
                and item.get("book_accession_id") == "NBK1116"
                for item in summaries
            ):
                break
    if not summaries:
        return []

    # Prefer records explicitly identified as belonging to the GeneReviews
    # collection.  This prevents a broad Bookshelf match from being treated
    # as GeneReviews merely because the disease name appeared in the text.
    name_keys = [
        re.sub(r"[^a-z0-9]+", " ", term.casefold()).strip()
        for term in terms
    ]
    gene_reviews_summaries = [
        summary for summary in summaries
        if summary.get("record_type") == "chapter"
        and (
            summary.get("book_accession_id", "").casefold() == "nbk1116"
            or "genereviews" in summary.get("book_name", "").casefold()
            or "gene reviews" in summary.get("book_name", "").casefold()
        )
        and any(
            key
            and (
                key in re.sub(r"[^a-z0-9]+", " ", summary.get("title", "").casefold())
                or key in re.sub(r"[^a-z0-9]+", " ", summary.get("parent_title", "").casefold())
            )
            for key in name_keys
        )
    ]
    # Never fall back to the unfiltered Books results.  That would turn an
    # unrelated Bookshelf section/table into a GeneReviews record when the
    # candidate name has no matching GeneReviews chapter.
    summaries = gene_reviews_summaries
    if not summaries:
        return []

    results: list[InformationItem] = []
    for summary in summaries[:GENEREVIEWS_MAX_RESULTS]:
        title = summary["title"]
        book_id = summary["id"]
        accession_id = summary.get("accession_id") or ""
        oai_numeric_id = re.sub(r"^NBK", "", accession_id, flags=re.IGNORECASE)
        oai_identifier = (
            f"oai:books.ncbi.nlm.nih.gov:{oai_numeric_id}"
            if oai_numeric_id else ""
        )
        raw_full_text = _request_text(
            session,
            NCBI_BOOKS_OAI_BASE_URL,
            {
                "verb": "GetRecord",
                "identifier": oai_identifier,
                "metadataPrefix": "nbk_ftext",
            },
        ) if oai_identifier else ""
        content = ""
        if raw_full_text:
            try:
                oai_root = ET.fromstring(raw_full_text)
                metadata = oai_root.find(".//{*}metadata")
                if metadata is not None:
                    content = "\n".join(
                        line.strip()
                        for line in metadata.itertext()
                        if line.strip()
                    )
            except ET.ParseError:
                content = ""
        if not content:
            # Do not label a metadata-only response as retrieved full text.
            continue
        content = _repair_provider_text_encoding(content)
        fetch_id = accession_id or book_id
        results.append({
            "title": title or f"GeneReviews: {_clean_term(disease_name)}",
            "url": summary["book_url"] or f"https://www.ncbi.nlm.nih.gov/books/{book_id}/",
            "content": (
                f"Source: GeneReviews (NCBI Bookshelf)\nQuery: {selected_query}\n"
                f"Provider text:\n{content}"
            ),
            # Keep the complete chapter text (not its OAI/XML envelope) in
            # internal State. This is the full provider body after the
            # documented tag/whitespace normalization; prompt limits are
            # applied at the Reflection/Final boundary, not at retrieval.
            "raw_content": content,
            "disease_name": _clean_term(disease_name),
            "provider": "GeneReviews",
            "source_type": "database",
            "content_type": "disease_record",
            "retrieval_status": "retrieved",
            "search_query": selected_query,
            "source_id": f"GeneReviews:{fetch_id}",
        })
    return results


def search_gene_reviews_record_with_status(
    disease_name: str,
    omim_id: str | None = None,
) -> tuple[list[InformationItem], InformationItem]:
    """Retrieve GeneReviews and return a diagnostic status alongside records.

    The public compatibility helper above continues to return only retrieved
    records.  The legacy State path uses this variant so ``no_match`` is not
    indistinguishable from a network failure.
    """
    query = _clean_term(disease_name)
    if not GENEREVIEWS_ENABLED:
        return [], _diagnostic_record("GeneReviews", disease_name, omim_id, "disabled")
    try:
        records = search_gene_reviews_record(disease_name, omim_id)
    except (GeneReviewsCatalogUnavailable, LiteratureProviderUnavailable, requests.RequestException, ET.ParseError) as exc:
        status = "catalog_unavailable" if isinstance(exc, GeneReviewsCatalogUnavailable) else "request_failed"
        return [], _diagnostic_record(
            "GeneReviews", disease_name, omim_id, status,
            query=query, reason=f"{type(exc).__name__}: {exc}",
        )
    if records:
        return records, _diagnostic_record(
            "GeneReviews", disease_name, omim_id, "content_retrieved",
            query=query, result_count=len(records),
        )
    return [], _diagnostic_record(
        "GeneReviews", disease_name, omim_id, "search_no_match", query=query,
    )


def search_disease_information(
    disease_name: str,
    omim_id: str | None = None,
    max_pubmed_results: int = 2,
    include_gene_reviews: bool = True,
    diagnostics: list[InformationItem] | None = None,
) -> list[InformationItem]:
    """Fetch NCBI sources as one branch alongside the non-NCBI Orphadata branch."""

    def search_ncbi_branch():
        ncbi_records: list[InformationItem] = []
        ncbi_diagnostics: list[InformationItem] = []

        try:
            medgen_records = search_medgen_record(disease_name, omim_id)
        except (LiteratureProviderUnavailable, requests.RequestException) as exc:
            print(f"[DiseaseSearch] MedGen unavailable: {type(exc).__name__}")
            medgen_records = []
            ncbi_diagnostics.append(_diagnostic_record(
                "MedGen", disease_name, omim_id, "request_failed",
                reason=f"{type(exc).__name__}: {exc}",
            ))
        else:
            ncbi_diagnostics.append(_diagnostic_record(
                "MedGen", disease_name, omim_id,
                "content_retrieved" if medgen_records else "search_no_match",
                result_count=len(medgen_records),
            ))
        ncbi_records.extend(medgen_records)

        try:
            articles = search_pubmed_articles_by_name(
                disease_name,
                max_pubmed_results,
                omim_id=omim_id,
            )
        except (LiteratureProviderUnavailable, requests.RequestException) as exc:
            print(f"[DiseaseSearch] PubMed unavailable: {type(exc).__name__}")
            articles = []
            ncbi_diagnostics.append(_diagnostic_record(
                "PubMed", disease_name, omim_id, "request_failed",
                reason=f"{type(exc).__name__}: {exc}",
            ))
        else:
            ncbi_diagnostics.append(_diagnostic_record(
                "PubMed", disease_name, omim_id,
                "content_retrieved" if articles else "search_no_match",
                result_count=len(articles),
            ))

        for article in articles:
            pmid = article.get("pmid")
            content = article.get("abstract") or article.get("title") or ""
            if not content:
                continue
            ncbi_records.append({
                "title": article.get("title") or _clean_term(disease_name),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                "content": (
                    f"Source: PubMed\nQuery: {article.get('search_query', '')}\n"
                    f"PMID: {pmid}\nProvider title: {article.get('title', '')}\n"
                    f"Provider abstract: {content}"
                ),
                "disease_name": _clean_term(disease_name),
                "provider": "PubMed",
                "source_type": "literature",
                "content_type": "abstract",
                "retrieval_status": "retrieved",
                "search_query": article.get("search_query", ""),
                "source_id": f"PubMed:{pmid}" if pmid else "",
            })

        if include_gene_reviews:
            gene_records, gene_status = search_gene_reviews_record_with_status(
                disease_name, omim_id
            )
            ncbi_records.extend(gene_records)
            ncbi_diagnostics.append(gene_status)
        return ncbi_records, ncbi_diagnostics

    def search_non_ncbi_branch():
        if not ORPHADATA_ENABLED:
            return [], [_diagnostic_record(
                "Orphadata", disease_name, omim_id, "disabled"
            )]
        try:
            records = search_orphadata_record(disease_name, omim_id)
        except (LiteratureProviderUnavailable, requests.RequestException) as exc:
            print(f"[DiseaseSearch] Orphadata unavailable: {type(exc).__name__}")
            return [], [_diagnostic_record(
                "Orphadata", disease_name, omim_id, "request_failed",
                reason=f"{type(exc).__name__}: {exc}",
            )]
        status = "content_retrieved" if records else "search_no_match"
        return records, [_diagnostic_record(
            "Orphadata", disease_name, omim_id, status,
            result_count=len(records),
        )]

    # Keep NCBI calls serial within their branch. Orphadata runs alongside
    # them under its own process-shared provider limiter.
    with ThreadPoolExecutor(max_workers=2) as executor:
        ncbi_future = executor.submit(search_ncbi_branch)
        orphadata_future = executor.submit(search_non_ncbi_branch)
        ncbi_records, ncbi_diagnostics = ncbi_future.result()
        orphadata_records, orphadata_diagnostics = orphadata_future.result()

    if diagnostics is not None:
        diagnostics.extend(ncbi_diagnostics)
        diagnostics.extend(orphadata_diagnostics)
    # Keep deterministic source order independent of branch completion time.
    return ncbi_records + orphadata_records


def search_disease_information_with_diagnostics(
    disease_name: str,
    omim_id: str | None = None,
    max_pubmed_results: int = 2,
) -> tuple[list[InformationItem], list[InformationItem]]:
    """Retrieve identity records and provider-local audit status records."""
    diagnostics: list[InformationItem] = []
    records = search_disease_information(
        disease_name,
        omim_id,
        max_pubmed_results,
        include_gene_reviews=True,
        diagnostics=diagnostics,
    )
    return records, diagnostics
