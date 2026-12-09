"""Process-shared provider request pacing and concurrency leases.

The lock is held only while reserving/updating a short state record. Network
I/O and waiting happen outside the file lock, so a slow provider cannot
deadlock other workers. Expiring leases recover from worker termination.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from dotenv import load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")

_DEFAULT_DIR = Path(os.getenv("AI_AGENT_RATE_LIMIT_DIR", "/tmp/ai_agent_with_langgraph_rate_limits"))


def _config(provider: str) -> tuple[float, int]:
    key = provider.upper().replace("-", "_")
    # Orphadata does not publish a numeric request quota. Start conservatively
    # and allow deployments to tune this through ORPHADATA_MAX_REQUESTS_PER_SECOND
    # and ORPHADATA_MAX_CONCURRENT_REQUESTS after observing provider behavior.
    defaults = {
        "NCBI": (3.0, 3),
        "EUROPE_PMC": (2.0, 2),
        "HPO": (1.0, 1),
        "ORPHADATA": (1.0, 1),
    }
    default_rps, default_concurrency = defaults.get(provider.upper(), (1.0, 1))
    rps = max(0.1, float(os.getenv(f"{key}_MAX_REQUESTS_PER_SECOND", str(default_rps))))
    concurrency = max(1, int(os.getenv(f"{key}_MAX_CONCURRENT_REQUESTS", str(default_concurrency))))
    return rps, concurrency


def _paths(provider: str) -> tuple[Path, Path]:
    safe = provider.lower().replace("/", "_")
    return _DEFAULT_DIR / f"{safe}.lock", _DEFAULT_DIR / f"{safe}.json"


@contextmanager
def request_slot(provider: str, timeout_seconds: float = 300.0):
    """Reserve one provider request slot and release it reliably."""
    rps, max_concurrent = _config(provider)
    interval = 1.0 / rps
    lock_path, state_path = _paths(provider)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lease_id = uuid.uuid4().hex
    deadline = time.time() + max(1.0, timeout_seconds)
    reserved = False
    try:
        while True:
            now = time.time()
            if now >= deadline:
                raise TimeoutError(f"provider rate-limit reservation timed out: {provider}")
            with lock_path.open("a+", encoding="utf-8") as handle:
                locked = False
                try:
                    while not locked:
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            locked = True
                        except BlockingIOError:
                            if time.time() >= deadline:
                                raise TimeoutError(f"provider lock timed out: {provider}")
                            time.sleep(0.05)
                    try:
                        state = json.loads(state_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        state = {"next_allowed_at": 0.0, "leases": {}}
                    leases = state.get("leases", {})
                    leases = {
                        key: value for key, value in leases.items()
                        if float(value or 0) > now
                    }
                    next_allowed = float(state.get("next_allowed_at", 0.0) or 0.0)
                    if len(leases) < max_concurrent and now >= next_allowed:
                        leases[lease_id] = now + max(60.0, timeout_seconds + 30.0)
                        state = {
                            "next_allowed_at": now + interval,
                            "leases": leases,
                        }
                        temporary = state_path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(state), encoding="utf-8")
                        temporary.replace(state_path)
                        reserved = True
                        wait = 0.0
                    else:
                        wait = max(0.05, min(1.0, max(next_allowed - now, 0.0)))
                        if len(leases) >= max_concurrent:
                            wait = min(wait, 0.25)
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    if locked:
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
            if reserved:
                break
            time.sleep(wait)
        yield
    finally:
        if reserved:
            try:
                with lock_path.open("a+", encoding="utf-8") as handle:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    try:
                        try:
                            state = json.loads(state_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            state = {"next_allowed_at": 0.0, "leases": {}}
                        state["leases"] = {
                            key: value
                            for key, value in (state.get("leases", {}) or {}).items()
                            if key != lease_id and float(value or 0) > time.time()
                        }
                        temporary = state_path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(state), encoding="utf-8")
                        temporary.replace(state_path)
                    finally:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (OSError, TimeoutError):
                # Lease expiry is the recovery path if a worker dies while
                # releasing its state.
                pass
