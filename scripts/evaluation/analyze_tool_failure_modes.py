"""Audit saved cases to locate tool and pipeline failure stages.

This is an offline diagnostic report. It uses benchmark labels only for
retrospective analysis and never changes runtime ranking behavior.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _omim(value: Any) -> str:
    text = str(value or "").strip().upper()
    if not text:
        return ""
    return text if text.startswith("OMIM:") else f"OMIM:{text}"


def _items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        value = value.get("ans", [])
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _candidate_id(item: dict[str, Any]) -> str:
    for key in ("omim_id", "OMIM_id", "candidate_id"):
        value = _omim(item.get(key))
        if value:
            return value
    disease_info = item.get("disease_info")
    if isinstance(disease_info, dict):
        return _omim(disease_info.get("OMIM_id") or disease_info.get("omim_id"))
    return ""


def _ranks(tool_results: dict[str, Any], key: str) -> dict[str, int]:
    result = {}
    for fallback_rank, item in enumerate(_items(tool_results.get(key)), start=1):
        candidate_id = _candidate_id(item)
        if not candidate_id:
            continue
        try:
            rank = int(item.get("rank", fallback_rank))
        except (TypeError, ValueError):
            rank = fallback_rank
        result.setdefault(candidate_id, rank)
    return result


def _final_ranks(case_dir: Path) -> dict[str, int]:
    final = _load(case_dir / "results" / "finalDiagnosis.json", {})
    result = {}
    for fallback_rank, item in enumerate(_items(final.get("finalDiagnosis", {})), start=1):
        candidate_id = _candidate_id(item)
        if candidate_id:
            result.setdefault(candidate_id, int(item.get("rank", fallback_rank)))
    return result


def _literature_candidates(case_dir: Path) -> set[str]:
    refs = _load(case_dir / "results" / "references.json", [])
    result = set()
    for ref in refs if isinstance(refs, list) else []:
        for evidence in ref.get("evidence", []) or []:
            candidate_id = _omim(evidence.get("candidate_id"))
            if candidate_id:
                result.add(candidate_id)
    return result


def _reflection_counts(case_dir: Path) -> tuple[int, int]:
    payload = _load(case_dir / "results" / "reflection.json", {})
    entries = payload.get("reflection", {}).get("ans", [])
    if not isinstance(entries, list):
        return 0, 0
    true_count = sum(bool(item.get("Correctness", item.get("correctness", False))) for item in entries if isinstance(item, dict))
    return true_count, len(entries)


def _case_audit(case_dir: Path) -> dict[str, Any] | None:
    metadata = _load(case_dir / "input" / "metadata_row.json", {})
    relevant = _load(case_dir / "results" / "relevant_results.json", {})
    truth = _omim(metadata.get("correct_omim"))
    if not truth or not relevant:
        return None
    tools = relevant.get("tool_results", {})
    tool_ranks = {
        "PubCaseFinder": _ranks(tools, "pubCaseFinder"),
        "GestaltMatcher": _ranks(tools, "GestaltMatcher"),
        "PhenotypeSearch": _ranks(tools, "phenotypeSearchResult"),
        "ZeroShot": _ranks(tools, "zeroShotResult"),
    }
    top5_union = {
        candidate_id
        for ranks in tool_ranks.values()
        for candidate_id, rank in ranks.items()
        if rank <= 5
    }
    final_ranks = _final_ranks(case_dir)
    literature_candidates = _literature_candidates(case_dir)
    reflection_true_count, reflection_candidate_count = _reflection_counts(case_dir)
    pcf_rank = tool_ranks["PubCaseFinder"].get(truth)
    final_rank = final_ranks.get(truth)
    truth_tool_ranks = {
        tool: ranks.get(truth)
        for tool, ranks in tool_ranks.items()
    }

    if truth not in top5_union:
        failure_mode = "candidate_generation_gap"
        recommendation = "Improve tool retrieval or retain a broader candidate union; reranking cannot recover a missing candidate."
    elif final_rank is None:
        failure_mode = "final_selection_gap"
        recommendation = "The correct candidate survived tool retrieval but was lost before or during final diagnosis selection."
    elif final_rank != 1:
        failure_mode = "final_ordering_gap"
        recommendation = "The correct candidate was retained but final ranking placed another candidate above it."
    elif pcf_rank != 1:
        failure_mode = "pcf_complement_case"
        recommendation = "A non-PCF tool supplied the correct top candidate; inspect which evidence type was decisive."
    else:
        failure_mode = "pcf_success"
        recommendation = "PCF top-ranked the benchmark candidate; inspect whether other tools or literature add useful robustness."

    if truth not in literature_candidates:
        literature_status = "truth_specific_literature_not_found"
    else:
        literature_status = "truth_specific_literature_found"
    return {
        "case_key": case_dir.name,
        "truth_omim": truth,
        "failure_mode": failure_mode,
        "recommendation": recommendation,
        "tool_ranks": truth_tool_ranks,
        "pcf_rank": pcf_rank,
        "final_rank": final_rank,
        "truth_in_union_top5": truth in top5_union,
        "truth_in_literature_evidence": truth in literature_candidates,
        "literature_status": literature_status,
        "reflection_correctness_true": reflection_true_count,
        "reflection_candidate_count": reflection_candidate_count,
    }


def analyze(run_dir: Path) -> dict[str, Any]:
    cases = []
    for case_dir in sorted(path for path in run_dir.iterdir() if path.is_dir()):
        audit = _case_audit(case_dir)
        if audit:
            cases.append(audit)
    counts = Counter(case["failure_mode"] for case in cases)
    literature_counts = Counter(case["literature_status"] for case in cases)
    return {
        "schema_version": 1,
        "run_dir": str(run_dir),
        "case_count": len(cases),
        "failure_mode_counts": dict(counts),
        "literature_status_counts": dict(literature_counts),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.run_dir)
    output = args.output or args.run_dir / "tool_failure_mode_analysis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "case_count": report["case_count"],
        "failure_mode_counts": report["failure_mode_counts"],
        "literature_status_counts": report["literature_status_counts"],
    }, ensure_ascii=False, indent=2))
    print(f"wrote={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
