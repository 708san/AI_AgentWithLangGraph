import os
import json
import fcntl  # 追加: 排他制御用
import re
from functools import wraps
from pydantic import BaseModel
import copy
from typing import Any
from datetime import datetime, timezone
from hashlib import sha256
from agent.utils.response_serializer import (
    serialize_external_compatibility,
    serialize_node_result,
    serialize_public_state,
)

def _convert_pydantic_objects(obj):
    """
    データ構造（辞書やリスト）を再帰的にスキャンし、
    Pydanticオブジェクトを辞書に変換する。
    """
    if isinstance(obj, dict):
        return {k: _convert_pydantic_objects(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_pydantic_objects(elem) for elem in obj]
    elif isinstance(obj, BaseModel):
        return obj.model_dump()
    else:
        return obj


def _safe_path_component(value: Any) -> str:
    """Return a filesystem-safe component for per-node audit artifacts."""
    component = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown"))
    return component.strip("._") or "unknown"


def _env_flag(name: str, default: bool = True) -> bool:
    """Read a boolean persistence switch without changing normal defaults."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _prompt_manifest_record(node_name: str, result_data: Any) -> dict[str, Any] | None:
    """Return compact prompt metadata without storing prompt text by default."""
    prompt = result_data.get("prompt") if isinstance(result_data, dict) else None
    if not isinstance(prompt, str) or not prompt:
        return None
    record = {
        "node": node_name,
        "sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "chars": len(prompt),
        "stored": _env_flag("AGENT_SAVE_PROMPT_TEXT", False),
    }
    if record["stored"]:
        record["text"] = prompt
    return record


def _update_prompt_manifest(result_dir: str, record: dict[str, Any]) -> None:
    path = os.path.join(result_dir, "prompt_manifest.json")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        payload = {"schema_version": 1, "prompts": []}
    prompts = [item for item in payload.get("prompts", []) if item.get("node") != record["node"]]
    prompts.append(record)
    payload["prompts"] = prompts
    _write_json(path, payload)


def _record_node_status(
    node_name: str,
    status: str,
    *,
    error: Exception | None = None,
    retry_count: int = 0,
) -> None:
    """Persist node lifecycle state without interfering with graph execution."""
    result_dir = os.environ.get("AGENT_RESULT_DIR")
    if not result_dir:
        return
    try:
        os.makedirs(result_dir, exist_ok=True)
        status_path = os.path.join(result_dir, "node_status.json")
        lock_path = f"{status_path}.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX)
            try:
                if os.path.exists(status_path):
                    try:
                        with open(status_path, encoding="utf-8") as status_handle:
                            payload = json.load(status_handle)
                    except (OSError, json.JSONDecodeError):
                        payload = {}
                else:
                    payload = {}
                nodes = payload.setdefault("nodes", {})
                entry = nodes.setdefault(node_name, {"node": node_name})
                now = datetime.now(timezone.utc).isoformat()
                if status == "started":
                    entry.update({
                        "status": "running",
                        "started_at": now,
                        "finished_at": None,
                        "retry_count": retry_count,
                        "error_type": None,
                        "error_message": None,
                    })
                else:
                    entry.update({
                        "status": status,
                        "finished_at": now,
                        "retry_count": retry_count,
                    })
                    if error is not None:
                        entry.update({
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                        })
                payload["updated_at"] = now
                _write_json(status_path, payload)
            finally:
                fcntl.flock(lock_handle, fcntl.LOCK_UN)
    except Exception as exc:
        # Lifecycle bookkeeping must never turn a successful graph node into
        # a failed node. The main artifacts remain authoritative.
        print(f"[WARNING] Could not record status for node '{node_name}': {exc}")


def _build_phase_results(
    *,
    patient_id: Any,
    state: dict[str, Any],
    data_for_saving: dict[str, Any],
    public_state: dict[str, Any],
    status: str = "in_progress",
) -> dict[str, Any]:
    """Build a compact, human/machine-readable view of every flow phase.

    ``public_response.json`` is intentionally a frontend projection and hides
    raw intermediate fields.  This separate artifact is for evaluation and
    debugging, so it keeps the raw/normalized zero-shot and tentative stages,
    each tool result, evidence, reflection, and final diagnosis together.
    It is refreshed after every node, which makes partial runs inspectable.
    """
    node_results = data_for_saving.get("node_results", {})
    if not isinstance(node_results, dict):
        node_results = {}

    accumulated = dict(state)
    accumulated.update({
        key: value
        for key, value in data_for_saving.items()
        if key not in {"node_results", "llm", "zero_shot_llm", "gestalt_matcher_result_loader"}
    })

    def pick(*keys: str) -> dict[str, Any]:
        return {key: accumulated.get(key) for key in keys}

    return _convert_pydantic_objects({
        "schema_version": 1,
        "status": status,
        "patient_id": str(patient_id),
        "evidence_mode": accumulated.get("evidence_mode"),
        "completed_nodes": list(node_results.keys()),
        "nodes": node_results,
        "tool_results": pick(
            "pubCaseFinder",
            "PhenoBrain",
            "phenoBrain",
            "GestaltMatcher",
            "hpoDict",
            "absentHpoDict",
            "zeroShotRaw",
            "zeroShotResult",
            "zeroShotValidation",
            "webresources",
            "phenotypeSearchResult",
            "mergedDiseaseCandidates",
        ),
        "diagnosis_results": pick(
            "tentativeRaw",
            "tentativeDiagnosis",
            "tentativeValidation",
            "reflection",
            "finalDiagnosis",
        ),
        "evidence_results": pick(
            "sources",
            "evidence",
            "references",
            "validation_status",
            "validation_errors",
            "flow_iteration",
        ),
        "public_response": public_state,
    })


def _write_phase_artifacts(
    *,
    result_dir: str,
    node_result_dir: str,
    patient_id: Any,
    node_name: str,
    node_snapshot: dict[str, Any],
    phase_results: dict[str, Any],
    write_phase_results: bool = True,
) -> None:
    """Write atomic per-node artifacts and optionally cumulative phase state."""
    patient_component = _safe_path_component(patient_id)
    node_component = _safe_path_component(node_name)
    per_node_dir = os.path.join(node_result_dir, patient_component)
    os.makedirs(per_node_dir, exist_ok=True)
    _write_json(
        os.path.join(per_node_dir, f"{node_component}.json"),
        node_snapshot,
    )
    if write_phase_results:
        _write_json(os.path.join(result_dir, "phase_results.json"), phase_results)

def save_node_result(node_name: str, result_data: Any, state: dict[str, Any]) -> None:
    """Persist node output and refresh accumulated, externally consumable JSONs."""
    if not result_data or not isinstance(result_data, dict):
        return
    try:
        patient_id = state.get("patient_id", "unknown")
        res_dir = os.environ.get("AGENT_RESULT_DIR", "res")
        node_result_dir = os.environ.get("AGENT_NODE_RESULT_DIR", res_dir)
        save_cumulative_state = _env_flag("AGENT_SAVE_CUMULATIVE_STATE")
        save_phase_results = _env_flag("AGENT_SAVE_PHASE_RESULTS")
        save_node_snapshots = _env_flag("AGENT_SAVE_NODE_SNAPSHOTS")
        os.makedirs(res_dir, exist_ok=True)
        os.makedirs(node_result_dir, exist_ok=True)
        out_path = os.path.join(
            node_result_dir,
            f"{_safe_path_component(patient_id)}.json",
        )

        # The cumulative state is useful for debugging but can be several MB
        # per case and is redundant with the per-node snapshots and canonical
        # result artifacts. Use a small lock file when it is disabled so
        # parallel node writes still serialize their artifact updates.
        lock_path = out_path if save_cumulative_state else os.path.join(node_result_dir, ".save.lock")
        if save_cumulative_state and not os.path.exists(out_path):
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({}, f)

        open_mode = "r+" if save_cumulative_state else "a+"
        with open(lock_path, open_mode, encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                content = f.read() if save_cumulative_state else ""
                if content.strip():
                    try:
                        data_for_saving = json.loads(content)
                    except json.JSONDecodeError:
                        print(f"[WARNING] JSON decode error in {out_path}. Overwriting.")
                        data_for_saving = {}
                else:
                    data_for_saving = {}

                # Rebuild the latest accumulated view from prior node outputs
                # and this node's update. Graph nodes may run in parallel, so
                # the lock protects both this merge and all emitted snapshots.
                state_update = result_data.get("result") if isinstance(result_data.get("result"), dict) else result_data
                data_for_saving.update(state_update)
                node_results = data_for_saving.setdefault("node_results", {})
                if not isinstance(node_results, dict):
                    node_results = {}
                    data_for_saving["node_results"] = node_results
                if save_node_snapshots:
                    node_results[node_name] = serialize_node_result(node_name, result_data, state)

                # The graph input carries patient data and settings that are
                # not necessarily returned by any one node. Use it as the
                # baseline, then let the persisted cumulative node results win.
                accumulated_state = {
                    key: value for key, value in state.items()
                    if key not in {"node_results", "llm", "zero_shot_llm", "gestalt_matcher_result_loader"}
                }
                accumulated_state.update({
                    key: value for key, value in data_for_saving.items()
                    if key not in {"node_results", "llm", "zero_shot_llm", "gestalt_matcher_result_loader"}
                })
                if state.get("evidence_mode"):
                    accumulated_state["evidence_mode"] = state["evidence_mode"]
                public_state = serialize_public_state(accumulated_state)
                external_outputs = serialize_external_compatibility(accumulated_state)
                node_snapshot = node_results.get(node_name)
                phase_results = _build_phase_results(
                    patient_id=patient_id,
                    state=state,
                    data_for_saving=data_for_saving,
                    public_state=public_state,
                )

                if save_cumulative_state:
                    serializable_data = _convert_pydantic_objects(data_for_saving)
                    f.seek(0)
                    f.truncate()
                    json.dump(serializable_data, f, ensure_ascii=False, indent=2)
                    f.flush()

                # The decorator-driven runner always leaves the established
                # node-wrapped files and the canonical traceable response in
                # AGENT_RESULT_DIR, updating them as each node completes.
                _write_json(os.path.join(res_dir, "public_response.json"), public_state)
                for artifact_name, artifact in external_outputs.items():
                    if artifact_name == "external_response":
                        filename = "external_response.json"
                    else:
                        filename = f"{artifact_name}.json"
                    _write_json(os.path.join(res_dir, filename), artifact)
                prompt_record = _prompt_manifest_record(node_name, result_data)
                if prompt_record is not None:
                    _update_prompt_manifest(res_dir, prompt_record)
                if save_node_snapshots:
                    _write_phase_artifacts(
                        result_dir=res_dir,
                        node_result_dir=node_result_dir,
                        patient_id=patient_id,
                        node_name=node_name,
                        node_snapshot=node_snapshot,
                        phase_results=phase_results,
                        write_phase_results=save_phase_results,
                    )
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    except Exception as e:
        print(f"[ERROR in result_saver for node '{node_name}']: {e}")


def _write_json(path: str, value: Any) -> None:
    """Atomically replace one generated JSON snapshot."""
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(_convert_pydantic_objects(value), handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def save_result(node_name):
    def decorator(func):
        @wraps(func)
        def wrapper(state):
            _record_node_status(node_name, "started")
            try:
                result_data = func(state)
            except Exception as exc:
                _record_node_status(node_name, "failed", error=exc)
                raise
            _record_node_status(node_name, "completed")
            save_node_result(node_name, result_data, state)
            return result_data
        wrapper._saves_result = True
        return wrapper
    return decorator
