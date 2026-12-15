"""Record/replay of model calls ("cassettes"), keyed by a hash of the full request."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.llm import ModelClient, ModelRequest, ModelResponse


class CassetteMissingError(RuntimeError):
    """Replay mode found no cassette for a request. Never silently fall back to a model."""


def cassette_key(request: ModelRequest) -> str:
    """Hash of everything that can change the model's output.

    Includes model, prompt version, the full system prompt and user turn (so a prompt
    or KB edit invalidates old recordings), output schema, effort, max_tokens, trial.
    """
    material = {
        "purpose": request.purpose,
        "model": request.model,
        "prompt_version": request.metadata.get("prompt_version"),
        "trial": request.metadata.get("trial", 0),
        "system": request.system,
        "user": request.user,
        "schema": request.output_schema,
        "effort": request.effort,
        "max_tokens": request.max_tokens,
    }
    blob = json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:32]


class CassetteStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, request: ModelRequest) -> Path:
        return self.root / request.purpose / f"{cassette_key(request)}.json"

    def has_any(self) -> bool:
        return self.root.exists() and any(self.root.rglob("*.json"))

    def load(self, request: ModelRequest) -> tuple[ModelResponse, str] | None:
        path = self.path_for(request)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        response = ModelResponse.from_dict(data["response"])
        return response, str(data["recorded_from"])

    def save(self, request: ModelRequest, response: ModelResponse, recorded_from: str) -> Path:
        path = self.path_for(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "key": cassette_key(request),
            "recorded_from": recorded_from,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request": {
                "purpose": request.purpose,
                "model": request.model,
                "prompt_version": request.metadata.get("prompt_version"),
                "trial": request.metadata.get("trial", 0),
                "effort": request.effort,
                "system_sha256": hashlib.sha256(request.system.encode()).hexdigest(),
                "user": request.user,
            },
            "response": response.to_dict(),
        }
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


class RecordingClient:
    """Calls the wrapped client and saves every response as a cassette."""

    def __init__(self, inner: ModelClient, store: CassetteStore) -> None:
        self.inner = inner
        self.store = store
        self.label = f"record ({inner.label})"

    def complete(self, request: ModelRequest) -> ModelResponse:
        response = self.inner.complete(request)
        self.store.save(request, response, recorded_from=response.source)
        return response


class ReplayClient:
    """Serves responses from cassettes only; a missing cassette is a hard error."""

    def __init__(self, store: CassetteStore) -> None:
        self.store = store
        self.label = "replay (cassettes)"

    def complete(self, request: ModelRequest) -> ModelResponse:
        loaded = self.store.load(request)
        if loaded is None:
            raise CassetteMissingError(
                f"no cassette for {request.purpose} call "
                f"(prompt {request.metadata.get('prompt_version')}, "
                f"trial {request.metadata.get('trial', 0)}) at {self.store.path_for(request)}. "
                "Re-record with `make record` or run with --mode mock."
            )
        response, recorded_from = loaded
        response.source = f"cassette:{recorded_from}"
        return response
