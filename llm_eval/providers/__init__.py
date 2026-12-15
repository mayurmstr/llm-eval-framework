"""Execution modes: live, record, replay, mock (and auto = replay if cassettes exist, else mock)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.llm import AnthropicClient, ModelClient
from llm_eval.providers.cassette import CassetteStore, RecordingClient, ReplayClient
from llm_eval.providers.mock import MockClient

MODES = ("live", "record", "replay", "mock", "auto")


@dataclass
class Clients:
    mode: str  # resolved mode (never "auto")
    app: ModelClient
    judge: ModelClient


def resolve_mode(mode: str, cassette_dir: Path) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if mode == "auto":
        return "replay" if CassetteStore(cassette_dir).has_any() else "mock"
    return mode


def build_clients(mode: str, cassette_dir: Path, enable_fallbacks: bool = True) -> Clients:
    resolved = resolve_mode(mode, cassette_dir)
    client: ModelClient
    if resolved == "mock":
        client = MockClient()
    elif resolved == "replay":
        client = ReplayClient(CassetteStore(cassette_dir))
    elif resolved == "live":
        client = AnthropicClient(enable_fallbacks=enable_fallbacks)
    else:  # record
        client = RecordingClient(
            AnthropicClient(enable_fallbacks=enable_fallbacks), CassetteStore(cassette_dir)
        )
    # One client serves both roles; requests carry their purpose (answer vs judge).
    return Clients(mode=resolved, app=client, judge=client)
