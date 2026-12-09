"""Prefetch and validate PubCaseFinder Top-5 cache for image-case metadata.

This script prepares the same HPO-set keyed cache consumed by
``agent.tools.pcf_api.callingPCF``. It processes unique present-HPO profiles
serially, skips already valid cache entries, and can resume after interruption.
It makes no requests in ``--dry-run`` mode.

Example (new 462-row benchmark)::

    .venv/bin/python scripts/prefetch_pcf_cache.py \
      --metadata Data/NewData/phenopacket_v1.0.27_New/phenopacket_test_metadata_v0.1.27_GM_v1.1.5_with_phenopacket_data.tsv \
      --cache-dir /opt/services/case/work/yoshikuwa/cache_zebraseek/pcf
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools.pcf_api import (  # noqa: E402
    PCF_ENDPOINT,
    _cache_path,
    _normalise_hpo_ids,
    _read_cache,
    _result_rows,
    _write_cache,
)
from agent.tools.provider_rate_limiter import request_slot  # noqa: E402
from scripts.run_old_phenopacket_patient import row_to_phenopacket  # noqa: E402


DEFAULT_METADATA = (
    PROJECT_ROOT
    / "Data/NewData/phenopacket_v1.0.27_New/"
      "phenopacket_test_metadata_v0.1.27_GM_v1.1.5_with_phenopacket_data.tsv"
)
DEFAULT_CACHE_DIR = Path(
    os.getenv(
        "PCF_CACHE_DIR",
        str(Path(os.getenv(
            "AI_AGENT_EXPERIMENT_CACHE_ROOT",
            "/opt/services/case/work/yoshikuwa/cache_zebraseek",
        )) / "pcf"),
    )
).expanduser()
_PRINT_LOCK = threading.Lock()


def _valid_top5(result: Any) -> bool:
    return (
        isinstance(result, list)
        and len(result) == 5
        and [item.get("rank") for item in result if isinstance(item, dict)]
        == [1, 2, 3, 4, 5]
        and all(
            isinstance(item, dict) and str(item.get("omim_id") or "").strip()
            for item in result
        )
    )


def _cached_top5(hpo_ids: list[str]) -> bool:
    result = _read_cache(hpo_ids)
    return _valid_top5(result)


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        value = response.headers.get("Retry-After", "").strip()
        if value:
            try:
                return max(0.0, min(300.0, float(value)))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(value)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    return max(
                        0.0,
                        min(300.0, (retry_at - datetime.now(timezone.utc)).total_seconds()),
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
    return min(120.0, 10.0 * (2**attempt))


def _fetch_top5(hpo_ids: list[str], *, max_retries: int) -> list[dict[str, Any]]:
    params = {
        "target": "omim",
        "format": "json",
        "hpo_id": ",".join(hpo_ids),
    }
    last_error: Exception | None = None
    for attempt in range(max_retries):
        response: requests.Response | None = None
        try:
            # Cross-process pacing/concurrency lease; this prefetcher itself is
            # deliberately serial so it does not create a burst of PCF traffic.
            with request_slot("PCF", timeout_seconds=600):
                response = requests.get(PCF_ENDPOINT, params=params, timeout=120)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            result = _result_rows(response.json())
            if not _valid_top5(result):
                raise ValueError(
                    f"PCF returned {len(result)} rows; expected five ranked OMIM results"
                )
            return result
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 >= max_retries:
                break
            delay = _retry_delay(response, attempt)
            print(
                f"    attempt {attempt + 1}/{max_retries} failed: {exc}; "
                f"retrying in {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"PCF failed after {max_retries} attempts: {last_error}")


def _fetch_and_save(
    index: int,
    total: int,
    hpo_ids: list[str],
    *,
    max_retries: int,
) -> tuple[int, str | None]:
    cache_file = _cache_path(hpo_ids)
    try:
        # Another prefetch process may have populated the same profile after
        # the initial cache scan; avoid making a duplicate request.
        if _cached_top5(hpo_ids):
            message = f"[{index}/{total}] cache hit {cache_file.stem[:12]}"
            with _PRINT_LOCK:
                print(message, flush=True)
            return index, None
        with _PRINT_LOCK:
            print(
                f"[{index}/{total}] fetching HPO_count={len(hpo_ids)} "
                f"cache_key={cache_file.stem[:12]}",
                flush=True,
            )
        result = _fetch_top5(hpo_ids, max_retries=max_retries)
        _write_cache(hpo_ids, result, request_status=200)
        if not _cached_top5(hpo_ids):
            raise RuntimeError(f"cache validation failed after write: {cache_file}")
        with _PRINT_LOCK:
            print(f"    saved validated Top-5: {cache_file}", flush=True)
        return index, None
    except Exception as exc:
        with _PRINT_LOCK:
            print(f"[{index}/{total}] FAILED: {exc}", flush=True)
        return index, str(exc)


def _load_profiles(metadata_path: Path) -> tuple[int, int, list[list[str]]]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"Metadata TSV has no header: {metadata_path}")
        rows = list(reader)

    unique: dict[str, list[str]] = {}
    empty_rows = 0
    for row_number, raw in enumerate(rows, 2):
        row = {key: value or "" for key, value in raw.items() if key}
        phenopacket = row_to_phenopacket(row)
        hpo_ids = _normalise_hpo_ids(
            feature.get("type", {}).get("id")
            for feature in phenopacket.get("phenotypicFeatures", [])
            if not feature.get("excluded", False)
        )
        if not hpo_ids:
            empty_rows += 1
            print(f"warning: metadata row {row_number} has no present HPO IDs", flush=True)
            continue
        digest = _cache_path(hpo_ids).stem
        unique[digest] = hpo_ids
    profiles = [unique[key] for key in sorted(unique)]
    return len(rows), empty_rows, profiles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Maximum parallel PCF profile requests (default: 3).",
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=0.2,
        help="Shared request-start rate across workers (default: 0.2, one every 5 seconds).",
    )
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show unique-profile and cache coverage counts without making requests.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.requests_per_second <= 0:
        parser.error("--requests-per-second must be positive")
    if args.max_retries < 1:
        parser.error("--max-retries must be at least 1")
    if not args.metadata.is_file():
        parser.error(f"metadata file not found: {args.metadata}")

    args.cache_dir = args.cache_dir.expanduser().resolve()
    os.environ["PCF_CACHE_DIR"] = str(args.cache_dir)
    # provider_rate_limiter reads these values when it reserves each request.
    # Use one shared process-safe pacing policy for all worker threads.
    os.environ["PCF_MAX_REQUESTS_PER_SECOND"] = str(args.requests_per_second)
    os.environ["PCF_MAX_CONCURRENT_REQUESTS"] = str(args.workers)
    if not args.dry_run:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(args.cache_dir, os.W_OK):
            parser.error(f"cache directory is not writable: {args.cache_dir}")

    row_count, empty_rows, profiles = _load_profiles(args.metadata)
    cached = sum(_cached_top5(hpo_ids) for hpo_ids in profiles)
    pending = [hpo_ids for hpo_ids in profiles if not _cached_top5(hpo_ids)]
    print(
        f"metadata_rows={row_count} unique_present_hpo_profiles={len(profiles)} "
        f"empty_hpo_rows={empty_rows} valid_top5_cache={cached} pending={len(pending)}\n"
        f"workers={args.workers} max_requests_per_second={args.requests_per_second:g}\n"
        f"metadata={args.metadata}\ncache_dir={args.cache_dir}",
        flush=True,
    )
    if args.dry_run:
        return 0

    failures: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                _fetch_and_save,
                index,
                len(pending),
                hpo_ids,
                max_retries=args.max_retries,
            )
            for index, hpo_ids in enumerate(pending, 1)
        ]
        for future in as_completed(futures):
            index, error = future.result()
            if error:
                failures.append((index, error))

    final_cached = sum(_cached_top5(hpo_ids) for hpo_ids in profiles)
    print(
        f"\nfinished valid_top5_cache={final_cached}/{len(profiles)} "
        f"failed_profiles={len(failures)}",
        flush=True,
    )
    if failures:
        for index, error in failures:
            print(f"failed_profile[{index}]: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
