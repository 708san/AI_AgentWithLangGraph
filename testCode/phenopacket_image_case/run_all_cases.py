"""Run every unique patient in the image-backed Phenopacket metadata.

This is a separate batch path from ``run_one_case.py``.  The one-case path
keeps its timestamped directories; this path stores one stable directory per
patient under ``runs/all_test/patient_<id>/`` and runs cases concurrently up to
``--max-parallel-cases``.

Usage::

    .venv/bin/python testCode/phenopacket_image_case/run_all_cases.py \
      --pubmed-max-workers 2 \
      --evidence-max-workers 3

Completed cases are skipped when their input fingerprint and execution
configuration match the existing ``run_config.json`` and the output contract
passed. Failed or incomplete cases have prior generated artifacts cleared
before retrying in the same patient folder. An interrupted batch can be
started again with the same command; completed patients are skipped. Each
case receives individual ``node_results/<patient_id>/<node>.json`` snapshots,
tool result files, ``external_response.json``, ``node_status.json``, and
runtime logs. Large cumulative State snapshots are disabled for this batch
runner to keep the output directory bounded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_old_phenopacket_patient import (  # noqa: E402
    _metadata_id,
    _sha256,
    find_image,
    row_to_phenopacket,
)
from testCode.phenopacket_image_case.run_one_case import (  # noqa: E402
    DEFAULT_IMAGE_DIR,
    DEFAULT_METADATA,
    DEFAULT_OUTPUT_ROOT,
    EVIDENCE_MODE,
    DEFAULT_MODEL_NAME,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_ZERO_SHOT_MODEL_NAME,
    DEFAULT_ZERO_SHOT_REASONING_EFFORT,
    _git_snapshot,
    _positive_int,
)
DEFAULT_ALL_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "all_test"
RUN_ONE = Path(__file__).with_name("run_one_case.py")
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CASES: set[str] = set()
_ACTIVE_PROCESSES: dict[str, subprocess.Popen] = {}
_STOP_REQUESTED = threading.Event()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _load_rows(metadata_path: Path) -> tuple[list[str], dict[str, list[dict[str, str]]]]:
    by_patient: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"Metadata TSV has no header: {metadata_path}")
        for raw_row in reader:
            row = {key: value or "" for key, value in raw_row.items()}
            patient_id = _metadata_id(row)
            if not patient_id:
                continue
            if patient_id not in by_patient:
                order.append(patient_id)
            by_patient.setdefault(patient_id, []).append(row)
    return order, by_patient


def _safe_case_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown"))
    return component.strip("._") or "unknown"


def _output_root_with_suffix(output_root: Path, suffix: str | None) -> Path:
    """Append a safe experiment suffix to the selected run directory name."""
    if not suffix:
        return output_root
    normalized = _safe_case_component(suffix)
    if normalized != suffix or normalized in {"unknown", ".", ".."}:
        raise ValueError(
            "--output-suffix must contain only letters, numbers, '.', '_' or '-'."
        )
    return output_root.parent / f"{output_root.name}_{normalized}"


def _row_image_token(row: dict[str, str], occurrence: int) -> str:
    """Use the image identity to distinguish duplicate patient rows."""
    image_id = (row.get("image_id") or row.get("imageId") or "").strip()
    filename = (row.get("image_filename") or row.get("filename") or "").strip()
    return _safe_case_component(image_id or Path(filename).stem or f"row_{occurrence}")


def _row_image_id(row: dict[str, str]) -> str | None:
    value = (row.get("image_id") or row.get("imageId") or "").strip()
    return value or None


def _entry_identity(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_key": entry["case_key"],
        "patient_id": entry["patient_id"],
        "image_id": _row_image_id(entry["row"]),
        "phenopacket_id": row_to_phenopacket(entry["row"]).get("id"),
        "metadata_occurrence": entry["metadata_occurrence"],
    }


def _case_entries(
    patient_order: list[str],
    rows_by_patient: dict[str, list[dict[str, str]]],
    case_key_mode: str = "auto",
) -> list[dict[str, Any]]:
    """Expand metadata rows into independently runnable image-backed cases."""
    entries: list[dict[str, Any]] = []
    for patient_id in patient_order:
        rows = rows_by_patient[patient_id]
        used_keys: set[str] = set()
        for occurrence, row in enumerate(rows):
            image_token = _row_image_token(row, occurrence)
            if case_key_mode == "patient-image":
                case_key = f"patient_{_safe_case_component(patient_id)}__image_{image_token}"
                if case_key in used_keys:
                    case_key = f"{case_key}__row_{occurrence}"
            elif len(rows) == 1:
                case_key = f"patient_{_safe_case_component(patient_id)}"
            else:
                case_key = f"patient_{_safe_case_component(patient_id)}__image_{image_token}"
                if case_key in used_keys:
                    case_key = f"{case_key}__row_{occurrence}"
            used_keys.add(case_key)
            entries.append({
                "case_key": case_key,
                "patient_id": str(patient_id),
                "metadata_occurrence": occurrence,
                "row": row,
            })
    return entries


def _expected_config(
    *,
    case_key: str,
    patient_id: str,
    metadata_occurrence: int,
    metadata_path: Path,
    image_dir: Path,
    row: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    image_path = find_image(row, str(image_dir))
    phenopacket_id = row_to_phenopacket(row).get("id")
    return {
        "runner": f"phenopacket_image_case_{args.evidence_mode}",
        "case_key": case_key,
        "patient_id": str(patient_id),
        "image_id": _row_image_id(row),
        "phenopacket_id": phenopacket_id,
        "metadata_source": str(metadata_path),
        "metadata_sha256": _sha256(metadata_path),
        "image_dir": str(image_dir),
        "image_sha256": _sha256(image_path),
        "metadata_occurrence": metadata_occurrence,
        "model": args.model,
        "zero_shot_model": args.zero_shot_model,
        "reasoning_effort": args.reasoning_effort,
        "zero_shot_reasoning_effort": args.zero_shot_reasoning_effort,
        "default_max_completion_tokens": 40000,
        "max_flow_iterations": args.max_flow_iterations,
        "gene_reviews_enabled": args.gene_reviews_enabled,
        "gene_reviews_max_results": args.gene_reviews_max_results,
        "use_phenobrain": args.use_phenobrain,
        "use_absent_hpo": args.use_absent_hpo,
        "pubmed_max_workers": args.pubmed_max_workers,
        "pubmed_search_retmax_per_query": os.getenv("PUBMED_SEARCH_RETMAX_PER_QUERY", "5"),
        "evidence_max_workers": args.evidence_max_workers,
        "reflection_max_workers": args.reflection_max_workers,
        "literature_primary_provider": os.getenv("LITERATURE_PRIMARY_PROVIDER", "pubmed"),
        "literature_cache_enabled": os.getenv("LITERATURE_CACHE_ENABLED", "0"),
        "hpo_web_cache_enabled": os.getenv("HPO_WEB_CACHE_ENABLED", "0"),
        "pcf_cache_enabled": os.getenv("PCF_CACHE_ENABLED", "0"),
        "literature_request_retries": os.getenv("LITERATURE_REQUEST_RETRIES", "1"),
        "literature_fetch_pmc_full_text": os.getenv("LITERATURE_FETCH_PMC_FULL_TEXT", "1"),
        "pcf_cache_dir": os.getenv("PCF_CACHE_DIR") if os.getenv("PCF_CACHE_ENABLED", "0") == "1" else None,
        "pcf_cache_only": os.getenv("PCF_CACHE_ONLY", "0") == "1",
        "gestalt_matcher_cache_dir": getattr(args, "gestalt_matcher_cache_dir", None),
        "gestalt_matcher_cache_only": bool(getattr(args, "gestalt_matcher_cache_dir", None)),
        "evidence_mode": args.evidence_mode,
        "cache_mode": args.cache_mode,
        "literature_cache_dir": os.getenv("LITERATURE_CACHE_DIR")
        if os.getenv("LITERATURE_CACHE_ENABLED", "0") == "1" else None,
        "hpo_web_cache_dir": os.getenv("HPO_WEB_CACHE_DIR")
        if os.getenv("HPO_WEB_CACHE_ENABLED", "0") == "1" else None,
        "cache_policy": _cache_policy_metadata(),
    }


def _case_is_complete(case_dir: Path, expected_config: dict[str, Any]) -> bool:
    config = _read_json(case_dir / "run_config.json")
    summary = _read_json(case_dir / "execution_summary.json")
    contract = _read_json(case_dir / "results" / "output_contract.json")
    phase_results = _read_json(case_dir / "results" / "phase_results.json")
    return bool(
        config == expected_config
        and summary
        and summary.get("status") == "completed"
        and contract
        and contract.get("passed") is True
        # Runs created before the phase manifest was introduced remain
        # resumable/skip-able; the next --force run upgrades their artifacts.
        and (phase_results is None or phase_results.get("status") == "completed")
        and (case_dir / "results" / "public_response.json").is_file()
        and (case_dir / "results" / "finalDiagnosis.json").is_file()
    )


def _cache_policy_metadata() -> dict[str, Any]:
    from scripts.experiments.image_case_cache_policy import (
        cache_policy_metadata,
    )
    return cache_policy_metadata()


def _case_is_managed(case_dir: Path, patient_id: str) -> bool:
    config = _read_json(case_dir / "run_config.json")
    summary = _read_json(case_dir / "execution_summary.json")
    return bool(
        (config and config.get("runner") in {"phenopacket_image_case_legacy", "phenopacket_image_case_v2"}
         and str(config.get("patient_id")) == str(patient_id))
        or (summary and str(summary.get("patient_id")) == str(patient_id))
    )


def _prepare_case_for_run(
    case_dir: Path,
    *,
    output_root: Path,
    patient_id: str,
    expected_config: dict[str, Any],
    case_key: str | None = None,
) -> None:
    """Clear this runner's known artifacts before starting a fresh attempt.

    Refuse to clean an unrecognized non-empty directory. This guards against a
    typo in ``--output-root`` or a user-created ``patient_<id>`` directory.
    """
    resolved_root = output_root.resolve()
    resolved_case = case_dir.resolve()
    expected_name = case_key or f"patient_{patient_id}"
    if resolved_case.parent != resolved_root or case_dir.name != expected_name:
        raise ValueError(f"Refusing to reset case directory outside output root: {case_dir}")

    if case_dir.exists():
        if not case_dir.is_dir() or case_dir.is_symlink():
            raise ValueError(f"Case output path is not a regular directory: {case_dir}")
        if any(case_dir.iterdir()) and not _case_is_managed(case_dir, patient_id):
            raise ValueError(
                f"Refusing to reset unrecognized non-empty case directory: {case_dir}"
            )

        for name in ("input", "logs", "results", "node_results"):
            artifact_dir = case_dir / name
            if artifact_dir.is_symlink():
                raise ValueError(f"Refusing to reset symlinked artifact directory: {artifact_dir}")
            if artifact_dir.is_dir():
                shutil.rmtree(artifact_dir)
            elif artifact_dir.exists():
                raise ValueError(f"Expected an artifact directory at: {artifact_dir}")

        for name in (
            "run_info.json",
            "run_config.json",
            "execution_summary.json",
            "launcher.log",
        ):
            artifact_file = case_dir / name
            if artifact_file.is_symlink():
                raise ValueError(f"Refusing to reset symlinked artifact file: {artifact_file}")
            if artifact_file.is_file():
                artifact_file.unlink()
            elif artifact_file.exists():
                raise ValueError(f"Expected a regular artifact file at: {artifact_file}")

    case_dir.mkdir(parents=True, exist_ok=True)
    _write_json(case_dir / "run_config.json", expected_config)
    _write_json(
        case_dir / "execution_summary.json",
        {
            "status": "running",
            "patient_id": str(patient_id),
            "run_dir": str(case_dir),
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run image-backed Phenopacket cases with stable output folders."
    )
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--image-dir", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--output-root", default=str(DEFAULT_ALL_OUTPUT_ROOT))
    parser.add_argument(
        "--case-key-mode", choices=("auto", "patient-image"), default="auto",
        help="Use a separate output folder for every patient_id + image_id pair.",
    )
    parser.add_argument(
        "--pcf-cache-dir", default=None,
        help="Require a validated PCF cache for every selected input and run cache-only.",
    )
    parser.add_argument(
        "--gestalt-matcher-cache-dir", default=None,
        help="Require a validated image_id-keyed GM cache for every selected input and run cache-only.",
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Append a safe experiment suffix, e.g. --output-suffix gpt54_p4 "
        "creates runs/all_test_gpt54_p4/.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--zero-shot-model", default=DEFAULT_ZERO_SHOT_MODEL_NAME)
    parser.add_argument(
        "--evidence-mode",
        choices=("legacy", "v2"),
        default=EVIDENCE_MODE,
        help="Diagnosis flow to execute; legacy preserves the old diagnosis sequence.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=DEFAULT_REASONING_EFFORT,
    )
    parser.add_argument(
        "--zero-shot-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=DEFAULT_ZERO_SHOT_REASONING_EFFORT,
    )
    parser.add_argument("--max-flow-iterations", type=int, default=0)
    parser.add_argument(
        "--cache-mode", choices=("experiment", "pcf-only", "disabled"), default="disabled",
        help=("Cache policy: experiment enables literature/HPO/PCF, pcf-only enables PCF, "
              "disabled turns off request-result caches (default). GM cache is selected separately."),
    )
    parser.add_argument(
        "--gene-reviews",
        dest="gene_reviews_enabled",
        action="store_true",
        default=True,
        help="Retrieve candidate-matched GeneReviews chapters from NCBI Bookshelf (default).",
    )
    parser.add_argument(
        "--no-gene-reviews",
        dest="gene_reviews_enabled",
        action="store_false",
        help="Disable GeneReviews retrieval for this run.",
    )
    parser.add_argument(
        "--gene-reviews-max-results",
        type=_positive_int,
        default=1,
        help="Maximum GeneReviews chapters retained per candidate. Defaults to 1.",
    )
    parser.add_argument("--use-phenobrain", action="store_true")
    parser.add_argument("--use-absent-hpo", action="store_true")
    parser.add_argument(
        "--pubmed-max-workers",
        type=_positive_int,
        default=2,
        help="Maximum concurrent candidate literature searches per patient. Defaults to 2.",
    )
    parser.add_argument(
        "--evidence-max-workers",
        type=_positive_int,
        default=3,
        help="Maximum concurrent candidate Evidence extractions per patient. Defaults to 3.",
    )
    parser.add_argument(
        "--reflection-max-workers",
        type=_positive_int,
        default=2,
        help="Maximum concurrent per-candidate Reflection calls per patient. Defaults to 2.",
    )
    parser.add_argument(
        "--max-parallel-cases",
        type=_positive_int,
        default=10,
        help="Maximum cases running at the same time. Defaults to 10.",
    )
    parser.add_argument(
        "--patient-id",
        dest="patient_ids",
        action="append",
        help="Run only this patient ID; may be supplied more than once.",
    )
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all selected old-case rows/images and call no external APIs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even when the stable patient folder already has a completed result.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Skip matching completed folders and continue after Ctrl-C (default).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore existing completed folders and rebuild every selected case.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed patient instead of continuing.",
    )
    return parser


def _run_one_case(
    *,
    patient_id: str,
    case_dir: Path,
    args: argparse.Namespace,
    case_key: str | None = None,
    metadata_occurrence: int = 0,
) -> int:
    case_key = case_key or f"patient_{patient_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    launcher_log = case_dir / "launcher.log"
    command = [
        sys.executable,
        str(RUN_ONE),
        "--patient-id",
        str(patient_id),
        "--metadata",
        args.metadata,
        "--image-dir",
        args.image_dir,
        "--output-root",
        args.output_root,
        "--run-dir",
        str(case_dir),
        "--metadata-occurrence",
        str(metadata_occurrence),
        "--case-key",
        case_key,
        "--model",
        args.model,
        "--zero-shot-model",
        args.zero_shot_model,
        "--evidence-mode",
        args.evidence_mode,
        "--reasoning-effort",
        getattr(args, "reasoning_effort", DEFAULT_REASONING_EFFORT),
        "--zero-shot-reasoning-effort",
        getattr(
            args,
            "zero_shot_reasoning_effort",
            DEFAULT_ZERO_SHOT_REASONING_EFFORT,
        ),
        "--max-flow-iterations",
        str(args.max_flow_iterations),
        "--cache-mode",
        args.cache_mode,
        "--gene-reviews-max-results",
        str(args.gene_reviews_max_results),
        "--pubmed-max-workers",
        str(args.pubmed_max_workers),
        "--evidence-max-workers",
        str(args.evidence_max_workers),
        "--reflection-max-workers",
        str(args.reflection_max_workers),
    ]
    command.append("--gene-reviews" if args.gene_reviews_enabled else "--no-gene-reviews")
    if args.gestalt_matcher_cache_dir:
        command.extend(["--gestalt-matcher-cache-dir", args.gestalt_matcher_cache_dir])
    if args.use_phenobrain:
        command.append("--use-phenobrain")
    if args.use_absent_hpo:
        command.append("--use-absent-hpo")

    with launcher_log.open("w", encoding="utf-8") as handle:
        with _ACTIVE_LOCK:
            if _STOP_REQUESTED.is_set():
                raise InterruptedError("Batch shutdown requested before case launch")
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            _ACTIVE_PROCESSES[case_key] = process
        try:
            return process.wait()
        except KeyboardInterrupt:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE_PROCESSES.pop(case_key, None)


def _run_case_entry(
    entry: dict[str, Any],
    *,
    args: argparse.Namespace,
    metadata_path: Path,
    image_dir: Path,
    output_root: Path,
) -> dict[str, Any]:
    patient_id = entry["patient_id"]
    case_key = entry["case_key"]
    case_dir = output_root / case_key
    row = entry["row"]
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    print(
        f"[{started_at}] START patient={patient_id} case={case_key}",
        flush=True,
    )
    with _ACTIVE_LOCK:
        _ACTIVE_CASES.add(case_key)
    try:
        expected_config = _expected_config(
            case_key=case_key,
            patient_id=patient_id,
            metadata_occurrence=entry["metadata_occurrence"],
            metadata_path=metadata_path,
            image_dir=image_dir,
            row=row,
            args=args,
        )
        if args.resume and not args.force and _case_is_complete(case_dir, expected_config):
            print(
                f"[{datetime.now(timezone.utc).isoformat()}] SKIP patient={patient_id} "
                f"case={case_key} reason=completed",
                flush=True,
            )
            return {
                **_entry_identity(entry),
                "status": "skipped",
                "reason": "matching_completed_result_exists",
                "run_dir": str(case_dir),
                "duration_seconds": 0.0,
            }

        _prepare_case_for_run(
            case_dir,
            output_root=output_root,
            patient_id=patient_id,
            expected_config=expected_config,
            case_key=case_key,
        )
        return_code = _run_one_case(
            patient_id=patient_id,
            case_key=case_key,
            metadata_occurrence=entry["metadata_occurrence"],
            case_dir=case_dir,
            args=args,
        )
        summary = _read_json(case_dir / "execution_summary.json") or {}
        status = "completed" if return_code == 0 and summary.get("status") == "completed" else "failed"
        print(
            f"[{datetime.now(timezone.utc).isoformat()}] END patient={patient_id} "
            f"case={case_key} status={status} "
            f"duration={time.monotonic() - started:.1f}s",
            flush=True,
        )
        return {
            **_entry_identity(entry),
            "status": status,
            "return_code": return_code,
            "run_dir": str(case_dir),
            "duration_seconds": round(time.monotonic() - started, 3),
            "error": summary.get("error") if status == "failed" else None,
        }
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_CASES.discard(case_key)


def _terminate_active_processes(timeout_seconds: float = 10.0) -> set[str]:
    """Stop child runners on Ctrl-C and return their case keys."""
    with _ACTIVE_LOCK:
        active = dict(_ACTIVE_PROCESSES)
    for process in active.values():
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout_seconds
    for process in active.values():
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    return set(active)


def _validate_pcf_cache(case_entries: list[dict[str, Any]], cache_dir: Path) -> int:
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"PCF cache directory not found: {cache_dir}")
    profiles: set[str] = set()
    errors: list[str] = []
    for entry in case_entries:
        phenopacket = row_to_phenopacket(entry["row"])
        hpo_ids = sorted({
            match.group(0)
            for feature in phenopacket.get("phenotypicFeatures", [])
            if not feature.get("excluded", False)
            for match in [re.search(
                r"HP:\d+", str(feature.get("type", {}).get("id", "")).upper()
            )]
            if match
        })
        digest = hashlib.sha256(",".join(hpo_ids).encode("utf-8")).hexdigest()
        profiles.add(digest)
        path = cache_dir / f"{digest}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = payload.get("result")
            ranks = [item.get("rank") for item in result] if isinstance(result, list) else []
            if (payload.get("status") != "ok" or payload.get("hpo_ids") != hpo_ids
                    or ranks != [1, 2, 3, 4, 5]
                    or any(not item.get("omim_id") for item in result)):
                raise ValueError("invalid status, HPO IDs, ranks, or OMIM identifiers")
        except (OSError, json.JSONDecodeError, ValueError, AttributeError, TypeError) as exc:
            errors.append(f"{entry['case_key']}: {path} ({exc})")
    if errors:
        raise ValueError(
            f"PCF cache validation failed for {len(errors)} case(s):\n"
            + "\n".join(errors[:20])
        )
    print(
        f"Validated PCF cache for cases={len(case_entries)} unique_profiles={len(profiles)} "
        f"cache_dir={cache_dir}", flush=True,
    )
    return len(profiles)


def _validate_gestalt_matcher_cache(
    case_entries: list[dict[str, Any]], cache_dir: Path,
) -> int:
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"GestaltMatcher cache directory not found: {cache_dir}")
    seen: set[str] = set()
    errors: list[str] = []
    for entry in case_entries:
        image_id = _row_image_id(entry["row"])
        if not image_id:
            errors.append(f"{entry['case_key']}: metadata has no image_id")
            continue
        if image_id in seen:
            errors.append(f"{entry['case_key']}: duplicate selected image_id={image_id}")
            continue
        seen.add(image_id)
        path = cache_dir / f"{image_id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = payload.get("result")
            ranking = result.get("ranking") if isinstance(result, dict) else None
            if str(payload.get("image_id")) != image_id:
                raise ValueError("cache image_id does not match metadata")
            if str(payload.get("patient_id")) != str(entry["patient_id"]):
                raise ValueError("cache patient_id does not match metadata")
            cached_row = payload.get("tsv_row")
            if not isinstance(cached_row, dict):
                raise ValueError("cache has no source metadata row")
            for field in ("image_id", "patient_id", "disease_id", "gene", "phenopacket_id"):
                expected = (entry["row"].get(field) or "").strip()
                cached = str(cached_row.get(field) or "").strip()
                if expected and cached != expected:
                    raise ValueError(f"cache tsv_row.{field} does not match selected metadata")
            if not isinstance(result, dict) or result.get("status") != "ok":
                raise ValueError("result status is not ok")
            if not isinstance(ranking, list) or not ranking:
                raise ValueError("ranking is empty or malformed")
            ranks = [item.get("rank") for item in ranking if isinstance(item, dict)]
            if len(ranks) != len(ranking) or ranks != list(range(1, len(ranking) + 1)):
                raise ValueError("ranking rows or rank sequence are malformed")
            if any(not str(item.get("syndrome_name") or "").strip() for item in ranking):
                raise ValueError("ranking contains an empty syndrome_name")
        except (OSError, json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
            errors.append(f"{entry['case_key']}: {path} ({exc})")
    if errors:
        raise ValueError(
            f"GestaltMatcher cache validation failed for {len(errors)} case(s):\n"
            + "\n".join(errors[:20])
        )
    print(
        f"Validated GestaltMatcher cache for cases={len(case_entries)} "
        f"unique_image_ids={len(seen)} cache_dir={cache_dir}", flush=True,
    )
    return len(seen)


def main() -> int:
    args = _build_parser().parse_args()
    from scripts.experiments.image_case_cache_policy import (
        configure_cache_policy,
    )
    configure_cache_policy(args.cache_mode)
    if args.cache_mode == "disabled" and (args.pcf_cache_dir or args.gestalt_matcher_cache_dir):
        raise ValueError("Cache directories cannot be supplied with --cache-mode disabled.")
    metadata_path = Path(args.metadata).expanduser().resolve()
    image_dir = Path(args.image_dir).expanduser().resolve()
    output_root = _output_root_with_suffix(
        Path(args.output_root).expanduser().resolve(),
        args.output_suffix,
    )
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata TSV not found: {metadata_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    patient_order, rows_by_patient = _load_rows(metadata_path)
    if args.patient_ids:
        requested = set(str(value) for value in args.patient_ids)
        patient_order = [patient_id for patient_id in patient_order if patient_id in requested]
    case_entries = _case_entries(patient_order, rows_by_patient, args.case_key_mode)
    if args.limit is not None:
        case_entries = case_entries[: args.limit]
    if not case_entries:
        raise ValueError("No patient IDs matched the requested metadata/filter.")
    case_keys = [entry["case_key"] for entry in case_entries]
    if len(case_keys) != len(set(case_keys)):
        raise ValueError("Metadata rows produced duplicate output case keys.")
    if args.case_key_mode == "patient-image":
        missing_image_ids = [entry["case_key"] for entry in case_entries if not _row_image_id(entry["row"])]
        if missing_image_ids:
            raise ValueError(
                "patient-image mode requires image_id on every row; missing for: "
                + ", ".join(missing_image_ids[:20])
            )

    cache_dir = Path(args.pcf_cache_dir).expanduser().resolve() if args.pcf_cache_dir else None
    if cache_dir is not None:
        _validate_pcf_cache(case_entries, cache_dir)
        os.environ["PCF_CACHE_DIR"] = str(cache_dir)
        os.environ["PCF_CACHE_ONLY"] = "1"
        os.environ["PCF_CACHE_ENABLED"] = "1"

    gestalt_matcher_cache_dir = (
        Path(args.gestalt_matcher_cache_dir).expanduser().resolve()
        if args.gestalt_matcher_cache_dir else None
    )
    if gestalt_matcher_cache_dir is not None:
        _validate_gestalt_matcher_cache(case_entries, gestalt_matcher_cache_dir)
        args.gestalt_matcher_cache_dir = str(gestalt_matcher_cache_dir)

    if args.dry_run:
        for entry in case_entries:
            find_image(entry["row"], str(image_dir))
        print(
            f"Validated {len(case_entries)} cases, metadata={metadata_path}, "
            f"image_dir={image_dir}; no APIs called."
        )
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_root / "case_manifest.json",
        {
            "schema_version": 2,
            "aggregation_keys": {
                "case": ["patient_id", "image_id"],
                "unique_patient": ["patient_id"],
            },
            "case_key_mode": args.case_key_mode,
            "case_count": len(case_entries),
            "unique_patient_count": len({entry["patient_id"] for entry in case_entries}),
            "cache_policy": _cache_policy_metadata(),
            "pcf_cache_dir": str(cache_dir) if cache_dir else None,
            "gestalt_matcher_cache_dir": (
                str(gestalt_matcher_cache_dir) if gestalt_matcher_cache_dir else None
            ),
            "cases": [
                {
                    **_entry_identity(entry),
                    "image_filename": entry["row"].get("image_filename") or entry["row"].get("filename"),
                    "image_sha256": _sha256(find_image(entry["row"], str(image_dir))),
                }
                for entry in case_entries
            ],
        },
    )
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    print(
        f"[{started_at}] BATCH START cases={len(case_entries)} "
        f"max_parallel_cases={args.max_parallel_cases} output_root={output_root}",
        flush=True,
    )
    records: list[dict[str, Any]] = []
    interrupted = False
    next_index = 0
    active_futures = {}
    stop_scheduling = False
    executor = ThreadPoolExecutor(max_workers=args.max_parallel_cases)

    def submit_case(entry):
        future = executor.submit(
            _run_case_entry,
            entry,
            args=args,
            metadata_path=metadata_path,
            image_dir=image_dir,
            output_root=output_root,
        )
        active_futures[future] = entry

    try:
        while next_index < len(case_entries) and len(active_futures) < args.max_parallel_cases:
            submit_case(case_entries[next_index])
            next_index += 1

        while active_futures:
            done, _ = wait(active_futures, return_when=FIRST_COMPLETED)
            for future in done:
                entry = active_futures.pop(future)
                case_dir = output_root / entry["case_key"]
                try:
                    record = future.result()
                except Exception as exc:
                    error = {
                        "status": "failed",
                        **_entry_identity(entry),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    safe_case_path = (
                        not case_dir.is_symlink()
                        and case_dir.resolve().parent == output_root
                        and case_dir.name == entry["case_key"]
                    )
                    if safe_case_path and (
                        not case_dir.exists()
                        or not any(case_dir.iterdir())
                        or _case_is_managed(case_dir, entry["patient_id"])
                    ):
                        case_dir.mkdir(parents=True, exist_ok=True)
                        _write_json(case_dir / "execution_summary.json", error)
                    record = {
                        **_entry_identity(entry),
                        "status": "failed",
                        "run_dir": str(case_dir),
                        "duration_seconds": None,
                        "error": str(exc),
                    }

                records.append(record)
                print(
                    f"[{len(records)}/{len(case_entries)}] "
                    f"patient={record['patient_id']} case={record['case_key']} "
                    f"{record['status']}"
                )
                if record["status"] == "failed" and args.stop_on_error:
                    stop_scheduling = True

                if not stop_scheduling and next_index < len(case_entries):
                    submit_case(case_entries[next_index])
                    next_index += 1

            _write_json(
                output_root / "summary.json",
                {
                    "status": "running",
                    "started_at": started_at,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "metadata": str(metadata_path),
                    "image_dir": str(image_dir),
                    "model_config": {
                        "model": args.model,
                        "reasoning_effort": args.reasoning_effort,
                        "zero_shot_model": args.zero_shot_model,
                        "zero_shot_reasoning_effort": args.zero_shot_reasoning_effort,
                        "default_max_completion_tokens": 40000,
                    },
                    "evidence_mode": args.evidence_mode,
                    "case_key_mode": args.case_key_mode,
                    "aggregation_keys": {
                        "case": ["patient_id", "image_id"],
                        "unique_patient": ["patient_id"],
                    },
                    "pcf_cache_dir": str(cache_dir) if cache_dir else None,
                    "gestalt_matcher_cache_dir": (
                        str(gestalt_matcher_cache_dir) if gestalt_matcher_cache_dir else None
                    ),
                    "output_version": (
                        "legacy-diagnosis/new-external-v1"
                        if args.evidence_mode == "legacy" else "v2"
                    ),
                    "patient_count": len({entry["patient_id"] for entry in case_entries}),
                    "case_count": len(case_entries),
                    "max_parallel_cases": args.max_parallel_cases,
                    "processed_count": len(records),
                    "records": records,
                },
            )
    except KeyboardInterrupt:
        interrupted = True
        with _ACTIVE_LOCK:
            _STOP_REQUESTED.set()
            active_case_keys = set(_ACTIVE_CASES)
        process_case_keys = _terminate_active_processes()
        active_case_keys.update(process_case_keys)
        for future in active_futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)

        existing_keys = {record["case_key"] for record in records}
        for entry in case_entries:
            case_key = entry["case_key"]
            if case_key in existing_keys:
                continue
            case_dir = output_root / case_key
            if case_key in active_case_keys:
                interrupted_at = datetime.now(timezone.utc).isoformat()
                _write_json(case_dir / "execution_summary.json", {
                    "status": "interrupted",
                    **_entry_identity(entry),
                    "run_dir": str(case_dir),
                    "interrupted_at": interrupted_at,
                })
                phase_path = case_dir / "results" / "phase_results.json"
                phase_results = _read_json(phase_path) or {}
                phase_results.update({
                    "status": "interrupted",
                    "interrupted_at": interrupted_at,
                })
                if phase_results:
                    _write_json(phase_path, phase_results)
                records.append({
                    **_entry_identity(entry),
                    "status": "interrupted",
                    "run_dir": str(case_dir),
                    "duration_seconds": None,
                })
            else:
                expected_config = _expected_config(
                    case_key=case_key,
                    patient_id=entry["patient_id"],
                    metadata_occurrence=entry["metadata_occurrence"],
                    metadata_path=metadata_path,
                    image_dir=image_dir,
                    row=entry["row"],
                    args=args,
                )
                is_complete = _case_is_complete(case_dir, expected_config)
                records.append({
                    **_entry_identity(entry),
                    "status": "completed" if is_complete else "pending",
                    "run_dir": str(case_dir),
                    "duration_seconds": 0.0 if is_complete else None,
                })
        print("Interrupted; active case processes stopped. Rerun with --resume to continue.")
    else:
        executor.shutdown(wait=True)

    failed = sum(record["status"] == "failed" for record in records)
    final_summary = {
        "status": (
            "interrupted" if interrupted
            else "completed" if failed == 0 and len(records) == len(case_entries)
            else "failed"
        ),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.monotonic() - started, 3),
        "metadata": str(metadata_path),
        "image_dir": str(image_dir),
        "model_config": {
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "zero_shot_model": args.zero_shot_model,
            "zero_shot_reasoning_effort": args.zero_shot_reasoning_effort,
            "default_max_completion_tokens": 40000,
        },
        "evidence_mode": args.evidence_mode,
        "cache_mode": args.cache_mode,
        "literature_cache_dir": os.getenv("LITERATURE_CACHE_DIR")
        if os.getenv("LITERATURE_CACHE_ENABLED", "0") == "1" else None,
        "hpo_web_cache_dir": os.getenv("HPO_WEB_CACHE_DIR")
        if os.getenv("HPO_WEB_CACHE_ENABLED", "0") == "1" else None,
        "cache_policy": _cache_policy_metadata(),
        "case_key_mode": args.case_key_mode,
        "aggregation_keys": {
            "case": ["patient_id", "image_id"],
            "unique_patient": ["patient_id"],
        },
        "pcf_cache_dir": os.getenv("PCF_CACHE_DIR")
        if os.getenv("PCF_CACHE_ENABLED", "0") == "1" else None,
        "gestalt_matcher_cache_dir": (
            str(gestalt_matcher_cache_dir) if gestalt_matcher_cache_dir else None
        ),
        "output_version": (
            "legacy-diagnosis/new-external-v1"
            if args.evidence_mode == "legacy" else "v2"
        ),
        "output_root": str(output_root),
        "patient_count": len({entry["patient_id"] for entry in case_entries}),
        "case_count": len(case_entries),
        "max_parallel_cases": args.max_parallel_cases,
        "processed_count": sum(record["status"] != "pending" for record in records),
        "completed_count": sum(record["status"] == "completed" for record in records),
        "skipped_count": sum(record["status"] == "skipped" for record in records),
        "failed_count": failed,
        "interrupted_count": sum(record["status"] == "interrupted" for record in records),
        "pending_count": sum(record["status"] == "pending" for record in records),
        "records": records,
        "command": [str(value) for value in sys.argv],
        "git": _git_snapshot(),
    }
    _write_json(output_root / "summary.json", final_summary)
    print(
        f"[{final_summary['finished_at']}] BATCH END status={final_summary['status']} "
        f"completed={final_summary['completed_count']} skipped={final_summary['skipped_count']} "
        f"failed={final_summary['failed_count']} interrupted={final_summary['interrupted_count']}",
        flush=True,
    )
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))
    if interrupted:
        return 130
    return 1 if failed or len(records) != len(case_entries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
