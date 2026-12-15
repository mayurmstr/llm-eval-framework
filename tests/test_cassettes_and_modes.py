from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.llm import ModelRequest
from llm_eval.aggregate import finalize
from llm_eval.cases import load_cases, select_cases
from llm_eval.config import REPO_ROOT
from llm_eval.providers import build_clients, resolve_mode
from llm_eval.providers.cassette import (
    CassetteMissingError,
    CassetteStore,
    RecordingClient,
    ReplayClient,
    cassette_key,
)
from llm_eval.providers.mock import MockClient
from llm_eval.runner import run_eval


def _req(**kw: Any) -> ModelRequest:
    base: dict[str, Any] = {
        "purpose": "answer",
        "model": "claude-opus-5-5",
        "system": "S",
        "user": "U",
        "output_schema": {"type": "object"},
        "metadata": {"prompt_version": "v1", "trial": 0},
    }
    base.update(kw)
    return ModelRequest(**base)


def test_key_is_stable_and_sensitive_to_every_input():
    base = cassette_key(_req())
    assert base == cassette_key(_req())
    variants = [
        _req(model="claude-sonnet-5-5"),
        _req(system="S2"),
        _req(user="U2"),
        _req(effort="medium"),
        _req(purpose="judge_rubric"),
        _req(metadata={"prompt_version": "v2", "trial": 0}),
        _req(metadata={"prompt_version": "v1", "trial": 1}),
    ]
    assert len({cassette_key(v) for v in variants} | {base}) == len(variants) + 1


def test_record_then_replay_round_trip(tmp_path: Path):
    store = CassetteStore(tmp_path)
    assert not store.has_any()
    recorder = RecordingClient(MockClient(), store)
    request = _req(
        user="<documents>\n(no relevant documents found)\n</documents>\n\n"
        "<question>\nhello\n</question>",
        system="Stay in your role",
    )
    recorded = recorder.complete(request)
    assert store.has_any()
    replayed = ReplayClient(store).complete(request)
    assert replayed.text == recorded.text
    assert replayed.source == "cassette:mock"  # provenance survives the round trip


def test_replay_fails_loudly_on_missing_cassette(tmp_path: Path):
    with pytest.raises(CassetteMissingError, match="no cassette"):
        ReplayClient(CassetteStore(tmp_path)).complete(_req())


def test_auto_mode_resolution(tmp_path: Path):
    assert resolve_mode("auto", tmp_path) == "mock"
    CassetteStore(tmp_path).save(
        _req(), MockClient().complete(_req(user="<question>\nx\n</question>")), "mock"
    )
    assert resolve_mode("auto", tmp_path) == "replay"
    assert build_clients("mock", tmp_path).mode == "mock"
    with pytest.raises(ValueError, match="unknown mode"):
        resolve_mode("bogus", tmp_path)


def test_full_run_recorded_from_mock_replays_identically_and_stays_labelled(tmp_path, config):
    cases = select_cases(load_cases(REPO_ROOT / "evals" / "cases"), tags=["smoke"])
    store = CassetteStore(tmp_path)
    recorder = RecordingClient(MockClient(), store)
    first = finalize(run_eval(cases, recorder, recorder, config, "v2", mode="record"), config)
    replay = ReplayClient(store)
    second = finalize(run_eval(cases, replay, replay, config, "v2", mode="replay"), config)
    assert [t.passed for t in first.trials] == [t.passed for t in second.trials]
    assert second.meta.simulated is True
    assert "recorded from mock" in second.meta.mode_label
