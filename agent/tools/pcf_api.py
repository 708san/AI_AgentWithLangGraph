"""PubCaseFinder API access with an opt-in local cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import requests


PCF_ENDPOINT = "https://pubcasefinder.dbcls.jp/api/pcf_get_ranked_list"
_REQUEST_LOCK = Lock()
_LAST_REQUEST_AT = 0.0


def _truthy(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() not in {"", "0", "false", "no", "off"}


def _normalise_hpo_ids(hpo_list) -> list[str]:
    values = []
    for value in hpo_list or []:
        match = re.search(r"HP:\d+", str(value).upper())
        if match:
            values.append(match.group(0))
    return sorted(set(values))


def _cache_path(hpo_ids: list[str]) -> Path:
    cache_dir = Path(os.getenv("PCF_CACHE_DIR", "local_artifacts/cache/pcf"))
    digest = hashlib.sha256(",".join(hpo_ids).encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _read_cache(hpo_ids: list[str]):
    path = _cache_path(hpo_ids)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if payload.get("status") != "ok" or payload.get("hpo_ids") != hpo_ids:
        return None
    result = payload.get("result")
    return result if isinstance(result, list) else None


def _write_cache(hpo_ids: list[str], result: list[dict], *, request_status: int | None) -> None:
    path = _cache_path(hpo_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ok",
        "hpo_ids": hpo_ids,
        "result": result,
        "http_status": request_status,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }
    fd, temporary_name = tempfile.mkstemp(prefix=f"{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _wait_before_request() -> None:
    global _LAST_REQUEST_AT
    interval = max(0.0, float(os.getenv("PCF_REQUEST_INTERVAL_SECONDS", "0")))
    with _REQUEST_LOCK:
        now = time.monotonic()
        wait = interval - (now - _LAST_REQUEST_AT)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_AT = time.monotonic()


def _result_rows(data) -> list[dict]:
    return [
        {
            "omim_disease_name_en": item.get("omim_disease_name_en", ""),
            "description": item.get("description", ""),
            "score": item.get("score", None),
            "omim_id": item.get("id", ""),
            "rank": rank,
        }
        for rank, item in enumerate(data[:5], 1)
    ]


def fetch_pcf_uncached(hpo_list, *, max_retries: int = 3) -> list[dict]:
    """Fetch PCF directly, without reading or writing the local cache."""
    hpo_ids = _normalise_hpo_ids(hpo_list)
    if not hpo_ids:
        return []
    params = {"target": "omim", "format": "json", "hpo_id": ",".join(hpo_ids)}
    for attempt in range(max_retries):
        try:
            _wait_before_request()
            response = requests.get(PCF_ENDPOINT, params=params, timeout=120)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_time = float(retry_after) if retry_after else min(120, 10 * (2 ** attempt))
                print(f"[PCF] 429; retrying after {wait_time:g}s")
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                    continue
            response.raise_for_status()
            return _result_rows(response.json())
        except Exception as exc:
            print(f"[PhenotypeAnalyzer] PubCaseFinder API失敗 (試行 {attempt + 1}/{max_retries}): {exc}")
            if attempt < max_retries - 1:
                time.sleep(min(120, 10 * (2 ** attempt)))
            else:
                print("  最大リトライ回数に達しました。空のリストを返します。")
    return []


def callingPCF(hpo_list, depth, max_retries=3):
    """Return PCF results, optionally from the opt-in local cache."""
    del depth
    hpo_ids = _normalise_hpo_ids(hpo_list)
    cache_enabled = _truthy("PCF_CACHE_ENABLED") or _truthy("PCF_CACHE_ONLY")
    if cache_enabled:
        cached = _read_cache(hpo_ids)
        if cached is not None:
            print(f"[PCF] cache hit ({len(hpo_ids)} HPOs)")
            return cached
        if _truthy("PCF_CACHE_ONLY"):
            print(f"[PCF] cache miss in cache-only mode ({len(hpo_ids)} HPOs)")
            return []

    result = fetch_pcf_uncached(hpo_ids, max_retries=max_retries)
    if cache_enabled and result:
        _write_cache(hpo_ids, result, request_status=200)
    return result
