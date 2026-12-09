"""Build lightweight, truth-blind evidence dossiers from a saved run.

The dossier is intended for offline review or an AI adjudication prompt. It
contains candidate/tool/literature evidence but does not include the benchmark
answer unless ``--include-truth`` is explicitly supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TOOLS = {
    "PubCaseFinder": "pubCaseFinder",
    "GestaltMatcher": "GestaltMatcher",
    "PhenotypeSearch": "phenotypeSearchResult",
    "ZeroShot": "zeroShotResult",
}


def _load(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _omim(value: Any) -> str:
    value = str(value or "").strip().upper()
    if not value:
        return ""
    return value if value.startswith("OMIM:") else f"OMIM:{value}"


def _item_omim(item: dict[str, Any]) -> str:
    for key in ("omim_id", "OMIM_id", "candidate_id"):
        value = _omim(item.get(key))
        if value:
            return value
    disease_info = item.get("disease_info")
    if isinstance(disease_info, dict):
        return _omim(disease_info.get("OMIM_id") or disease_info.get("omim_id"))
    return ""


def _items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        value = value.get("ans", [])
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _hpo_terms(value: Any) -> list[dict[str, str]]:
    result = []
    for raw in str(value or "").split(";"):
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("HP:") and len(raw) > 10:
            result.append({"id": raw[:10], "label": raw[10:]})
        else:
            result.append({"id": "", "label": raw})
    return result


def _tool_observations(tool_results: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    observations: dict[str, list[dict[str, Any]]] = {}
    candidate_ids: set[str] = set()
    for tool, key in TOOLS.items():
        entries = []
        for fallback_rank, item in enumerate(_items(tool_results.get(key)), start=1):
            candidate_id = _item_omim(item)
            if not candidate_id:
                continue
            candidate_ids.add(candidate_id)
            disease_info = item.get("disease_info") if isinstance(item.get("disease_info"), dict) else {}
            entries.append({
                "omim_id": candidate_id,
                "rank": item.get("rank", fallback_rank),
                "score": item.get("score", item.get("similarity_score")),
                "disease_name": item.get("disease_name")
                or item.get("syndrome_name")
                or disease_info.get("disease_name"),
                "raw_distance": item.get("raw_distance"),
            })
        observations[tool] = entries
    return observations, candidate_ids


def _candidate_details(tool_results: dict[str, Any], candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    details = {}
    for item in _items(tool_results.get("mergedDiseaseCandidates")):
        candidate_id = _item_omim(item)
        if candidate_id in candidate_ids:
            details[candidate_id] = {
                "disease_name": item.get("disease_name"),
                "gene_symbols": item.get("gene_symbols", []),
                "synonyms": item.get("synonyms", [])[:12],
                "phenotype_labels": item.get("phenotype_labels", [])[:20],
                "consensus_count": item.get("consensus_count"),
                "best_rank": item.get("best_rank"),
            }
    return details


def _literature_by_candidate(case_dir: Path) -> dict[str, list[dict[str, Any]]]:
    references = _load(case_dir / "results" / "references.json", [])
    result: dict[str, list[dict[str, Any]]] = {}
    for reference in references if isinstance(references, list) else []:
        compact = {
            "source_name": reference.get("source_name"),
            "title": reference.get("title"),
            "identifier": reference.get("identifier"),
            "publication_year": reference.get("publication_year"),
            "evidence": [],
        }
        candidate_ids: set[str] = set()
        for evidence in reference.get("evidence", []) or []:
            candidate_id = _omim(evidence.get("candidate_id"))
            if not candidate_id:
                continue
            candidate_ids.add(candidate_id)
            compact["evidence"].append({
                "candidate_id": candidate_id,
                "claim": evidence.get("claim_en") or evidence.get("claim_ja"),
                "excerpt": evidence.get("excerpt"),
                "support": evidence.get("support"),
                "confidence": evidence.get("confidence"),
            })
        for candidate_id in candidate_ids:
            result.setdefault(candidate_id, []).append(compact)
    return result


def _reflection_observations(case_dir: Path) -> list[dict[str, Any]]:
    reflection = _load(case_dir / "results" / "reflection.json", {})
    entries = reflection.get("reflection", {}).get("ans", [])
    result = []
    for item in entries if isinstance(entries, list) else []:
        candidate_id = _omim(item.get("candidate_id"))
        if not candidate_id:
            continue
        # Pydantic aliases are serialized as ``Correctness`` in the saved
        # artifact, while the in-memory field is ``correctness``.
        result.append({
            "candidate_id": candidate_id,
            "correctness": item.get("Correctness", item.get("correctness")),
            "literature_status": item.get("literature_status"),
            "diagnosis_analysis": item.get("diagnosis_analysis_en") or item.get("DiagnosisAnalysis"),
            "evidence_ids": item.get("evidence_ids", []),
        })
    return result


def build_dossier(case_dir: Path, include_truth: bool = False) -> dict[str, Any] | None:
    metadata = _load(case_dir / "input" / "metadata_row.json", {})
    relevant = _load(case_dir / "results" / "relevant_results.json", {})
    if not metadata or not relevant:
        return None
    tool_results = relevant.get("tool_results", {})
    observations, candidate_ids = _tool_observations(tool_results)
    details = _candidate_details(tool_results, candidate_ids)
    literature = _literature_by_candidate(case_dir)
    final = _load(case_dir / "results" / "finalDiagnosis.json", {})
    final_items = _items(final.get("finalDiagnosis", {}))
    dossier = {
        "case_key": case_dir.name,
        "patient_id": metadata.get("patient_id"),
        "present_hpo": _hpo_terms(metadata.get("hpo_ids_to_paste")),
        "absent_hpo": _hpo_terms(metadata.get("absent_hpo_ids")),
        "tool_observations": observations,
        "candidate_details": details,
        "literature_by_candidate": literature,
        "reflection_observations": _reflection_observations(case_dir),
        "current_final_diagnosis": [
            {
                "rank": item.get("rank"),
                "omim_id": _item_omim(item),
                "disease_name": item.get("disease_name") or item.get("disease_name_en"),
                "literature_status": item.get("literature_status"),
                "uncertainty": item.get("uncertainty_en"),
            }
            for item in final_items[:5]
        ],
    }
    if include_truth:
        dossier["benchmark_truth"] = {
            "correct_omim": _omim(metadata.get("correct_omim")),
            "correct_disease": metadata.get("correct_disease"),
        }
    return dossier


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-truth", action="store_true")
    args = parser.parse_args()
    dossiers = []
    for case_dir in sorted(path for path in args.run_dir.iterdir() if path.is_dir()):
        dossier = build_dossier(case_dir, include_truth=args.include_truth)
        if dossier:
            dossiers.append(dossier)
    output = args.output or args.run_dir / "case_evidence_dossiers.json"
    payload = {
        "schema_version": 1,
        "truth_blind": not args.include_truth,
        "run_dir": str(args.run_dir),
        "case_count": len(dossiers),
        "dossiers": dossiers,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cases={len(dossiers)}")
    print(f"wrote={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
