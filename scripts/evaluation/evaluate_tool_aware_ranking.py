"""Offline comparison of PCF, current final diagnosis, and tool-aware ranking.

This evaluator only reads saved run artifacts. It never calls external APIs or
the diagnosis runtime, so ranking weights can be changed and compared safely
before changing production behavior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_WEIGHTS = {
    # Initial offline candidate only. These weights are not runtime policy.
    # PCF remains the anchor, while phenotype and model agreement can affect
    # the order without allowing a single tool to dominate absolutely.
    "PubCaseFinder": 0.50,
    "GestaltMatcher": 0.05,
    "PhenotypeSearch": 0.30,
    "ZeroShot": 0.15,
}


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _omim(value: Any) -> str:
    text = str(value or "").strip().upper()
    if not text:
        return ""
    return text if text.startswith("OMIM:") else f"OMIM:{text}"


def _ranked(items: Any, id_keys: tuple[str, ...]) -> dict[str, int]:
    result: dict[str, int] = {}
    if not isinstance(items, list):
        return result
    for fallback_rank, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        candidate_id = ""
        for key in id_keys:
            candidate_id = _omim(item.get(key))
            if candidate_id:
                break
        if not candidate_id and isinstance(item.get("disease_info"), dict):
            for key in id_keys:
                candidate_id = _omim(item["disease_info"].get(key))
                if candidate_id:
                    break
        if not candidate_id:
            continue
        try:
            rank = int(item.get("rank", fallback_rank))
        except (TypeError, ValueError):
            rank = fallback_rank
        result.setdefault(candidate_id, rank)
    return result


def _tool_ranks(tool_results: dict[str, Any]) -> dict[str, dict[str, int]]:
    zero_shot = tool_results.get("zeroShotResult", {})
    zero_shot_items = zero_shot.get("ans", []) if isinstance(zero_shot, dict) else []
    return {
        "PubCaseFinder": _ranked(
            tool_results.get("pubCaseFinder"), ("omim_id", "OMIM_id")
        ),
        "GestaltMatcher": _ranked(
            tool_results.get("GestaltMatcher"), ("omim_id", "OMIM_id")
        ),
        "PhenotypeSearch": _ranked(
            tool_results.get("phenotypeSearchResult"), ("OMIM_id", "omim_id")
        ),
        "ZeroShot": _ranked(zero_shot_items, ("OMIM_id", "omim_id")),
    }


def _current_final_rank(result_dir: Path) -> dict[str, int]:
    payload = _load_json(result_dir / "finalDiagnosis.json", {})
    items = payload.get("finalDiagnosis", {}).get("ans", [])
    return _ranked(items, ("OMIM_id", "omim_id", "candidate_id"))


def _score_candidates(ranks: dict[str, dict[str, int]], weights: dict[str, float]) -> list[dict[str, Any]]:
    candidate_ids = set().union(*(values.keys() for values in ranks.values()))
    scored = []
    for candidate_id in candidate_ids:
        contributions = {
            tool: weights.get(tool, 0.0) / rank
            for tool, tool_ranks in ranks.items()
            if (rank := tool_ranks.get(candidate_id)) is not None
        }
        score = sum(contributions.values())
        scored.append({
            "omim_id": candidate_id,
            "score": round(score, 8),
            "tool_ranks": {
                tool: tool_ranks[candidate_id]
                for tool, tool_ranks in ranks.items()
                if candidate_id in tool_ranks
            },
            "contributions": contributions,
        })
    return sorted(
        scored,
        key=lambda item: (-item["score"], min(item["tool_ranks"].values()), item["omim_id"]),
    )


def _top_ids(ranked: dict[str, int] | list[dict[str, Any]], limit: int) -> list[str]:
    if isinstance(ranked, dict):
        return [candidate for candidate, _ in sorted(ranked.items(), key=lambda item: (item[1], item[0]))[:limit]]
    return [item["omim_id"] for item in ranked[:limit]]


def _case_record(case_dir: Path, weights: dict[str, float]) -> dict[str, Any] | None:
    metadata = _load_json(case_dir / "input" / "metadata_row.json", {})
    relevant = _load_json(case_dir / "results" / "relevant_results.json", {})
    truth = _omim(metadata.get("correct_omim"))
    if not truth or not relevant:
        return None
    tool_results = relevant.get("tool_results", {})
    ranks = _tool_ranks(tool_results)
    aggregate = _score_candidates(ranks, weights)
    final_rank = _current_final_rank(case_dir / "results")
    return {
        "case_key": case_dir.name,
        "patient_id": metadata.get("patient_id"),
        "truth_omim": truth,
        "pcf": _top_ids(ranks["PubCaseFinder"], 5),
        "current_final": _top_ids(final_rank, 5),
        "tool_aware": _top_ids(aggregate, 5),
        "tool_aware_details": aggregate[:5],
        "tool_ranks": ranks,
    }


def _metrics(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    result = {f"top{k}": 0 for k in (1, 3, 5)}
    missing = 0
    for record in records:
        truth = record["truth_omim"]
        values = record.get(field, [])
        if not values:
            missing += 1
        for k in (1, 3, 5):
            result[f"top{k}"] += int(truth in values[:k])
    total = len(records)
    result["cases"] = total
    result["missing_prediction"] = missing
    for k in (1, 3, 5):
        result[f"top{k}_rate"] = round(result[f"top{k}"] / total, 4) if total else 0.0
    return result


def evaluate(run_dir: Path, weights: dict[str, float]) -> dict[str, Any]:
    records = []
    for case_dir in sorted(path for path in run_dir.iterdir() if path.is_dir()):
        record = _case_record(case_dir, weights)
        if record:
            records.append(record)
    return {
        "schema_version": 1,
        "run_dir": str(run_dir),
        "weights": weights,
        "cases_loaded": len(records),
        "metrics": {
            "pcf": _metrics(records, "pcf"),
            "current_final": _metrics(records, "current_final"),
            "tool_aware": _metrics(records, "tool_aware"),
        },
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.run_dir, DEFAULT_WEIGHTS)
    output = args.output or args.run_dir / "offline_tool_aware_ranking.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"wrote={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
