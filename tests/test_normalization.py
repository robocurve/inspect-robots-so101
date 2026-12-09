"""Tests for the checkpoint normalization check (files only, no model, no network)."""

from __future__ import annotations

import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from inspect_robots.compat import CompatibilityReport, CompatIssue

from inspect_robots_so101 import normalization as norm
from inspect_robots_so101 import preflight


def _st(keys: list[str]) -> bytes:
    """A safetensors buffer holding one float32 per key (only the header is ever read)."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    for i, k in enumerate(keys):
        header[k] = {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * len(keys))


def _pipeline(step: str, entry: str, mode: str, state_file: str | None) -> bytes:
    s: dict[str, Any] = {"registry_name": step, "config": {"norm_map": {entry: mode}}}
    if state_file is not None:
        s["state_file"] = state_file
    return json.dumps({"steps": [{"registry_name": "device_processor"}, s]}).encode()


def _ckpt(**over: bytes | None) -> dict[str, bytes | None]:
    files: dict[str, bytes | None] = {
        "policy_postprocessor.json": _pipeline(
            "unnormalizer_processor", "ACTION", "MEAN_STD", "post.safetensors"
        ),
        "post.safetensors": _st(["action.mean", "action.std"]),
        "policy_preprocessor.json": _pipeline(
            "normalizer_processor", "STATE", "MEAN_STD", "pre.safetensors"
        ),
        "pre.safetensors": _st(["observation.state.mean", "observation.state.std"]),
    }
    files.update(over)
    return files


def _codes(files: dict[str, bytes | None]) -> list[str]:
    issues = norm.check_normalization("x", read=lambda n: files.get(n))
    return [i.code for i in issues]


# -- safetensors header -------------------------------------------------------------


def test_safetensors_keys_reads_names_and_skips_metadata() -> None:
    assert norm.safetensors_keys(_st(["a.mean", "a.std"])) == {"a.mean", "a.std"}


@pytest.mark.parametrize(
    ("buf", "match"),
    [
        (b"\0" * 4, "not a safetensors"),
        (struct.pack("<Q", norm.MAX_HEADER_BYTES + 1), "over the limit"),
        (struct.pack("<Q", 0), "not a safetensors"),
        (struct.pack("<Q", 50) + b"{}", "not a safetensors"),
        (struct.pack("<Q", 2) + b"[]", "not an object"),
    ],
)
def test_safetensors_keys_refuses_malformed_headers(buf: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        norm.safetensors_keys(buf)


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("stats/post.safetensors", None),
        ("a\\b.safetensors", "backslash"),
        ("/etc/x.safetensors", "absolute"),
        ("C:/x.safetensors", "absolute"),
        ("../x.safetensors", ".."),
    ],
)
def test_state_file_problem(name: str, problem: str | None) -> None:
    got = norm.state_file_problem(name)
    assert (got is None) if problem is None else (got is not None and problem in got)


# -- the check ----------------------------------------------------------------------


def test_consistent_checkpoint_has_no_issues() -> None:
    assert _codes(_ckpt()) == []


def test_prefixed_stats_are_never_applied() -> None:
    # The lerobot/smolvla_base shape: statistics exist, but under multi-embodiment keys.
    files = _ckpt(
        **{"post.safetensors": _st(["so100.buffer.action.mean", "so100.buffer.action.std"])}
    )
    issues = norm.check_normalization("x", read=lambda n: files.get(n))
    assert [i.code for i in issues] == ["normalization_stats_unused"]
    assert issues[0].severity == "error"
    assert "so100.buffer.action" in issues[0].message


def test_missing_feature_without_a_near_key() -> None:
    files = _ckpt(**{"pre.safetensors": _st(["action.mean", "action.std"])})
    issues = norm.check_normalization("x", read=lambda n: files.get(n))
    assert [i.code for i in issues] == ["normalization_stats_unused"]
    assert "they are under" not in issues[0].message


def test_no_state_file_named() -> None:
    files = _ckpt(
        **{
            "policy_postprocessor.json": _pipeline(
                "unnormalizer_processor", "ACTION", "MIN_MAX", None
            )
        }
    )
    assert _codes(files) == ["normalization_stats_missing"]


def test_state_file_named_but_absent() -> None:
    assert _codes(_ckpt(**{"post.safetensors": None})) == ["normalization_stats_missing"]


def test_state_file_outside_the_checkpoint_is_not_read() -> None:
    asked: list[str] = []
    files = _ckpt(
        **{
            "policy_postprocessor.json": _pipeline(
                "unnormalizer_processor", "ACTION", "MEAN_STD", "../../post.safetensors"
            )
        }
    )

    def read(n: str) -> bytes | None:
        asked.append(n)
        return files.get(n)

    issues = norm.check_normalization("x", read=read)
    assert [i.code for i in issues] == ["normalization_state_file_outside"]
    assert "../../post.safetensors" not in asked


@pytest.mark.parametrize("mode", ["IDENTITY", None])
def test_no_normalization_declared_is_not_an_issue(mode: str | None) -> None:
    step: dict[str, Any] = {"registry_name": "unnormalizer_processor", "config": {"norm_map": {}}}
    if mode:
        step["config"]["norm_map"]["ACTION"] = mode
    files = _ckpt(**{"policy_postprocessor.json": json.dumps({"steps": [step]}).encode()})
    assert _codes(files) == []


def test_missing_processor_file_is_a_warning() -> None:
    issues = norm.check_normalization(
        "x", read=lambda n: _ckpt(**{"policy_postprocessor.json": None}).get(n)
    )
    assert [(i.severity, i.code) for i in issues] == [("warning", "normalization_unchecked")]


@pytest.mark.parametrize(
    ("steps", "words"),
    [
        ([{"registry_name": "molmoact2_masked_unnormalizer"}], "does not model"),
        ([{"registry_name": "device_processor"}, "junk"], "has no unnormalizer_processor"),
        ("not-a-list", "has no unnormalizer_processor"),
    ],
)
def test_step_this_check_cannot_read_is_a_warning(steps: object, words: str) -> None:
    files = _ckpt(**{"policy_postprocessor.json": json.dumps({"steps": steps}).encode()})
    issues = norm.check_normalization("x", read=lambda n: files.get(n))
    assert [i.code for i in issues] == ["normalization_unchecked"]
    assert words in issues[0].message


def test_unreadable_file_is_a_warning_never_a_pass() -> None:
    files = _ckpt(**{"post.safetensors": b"garbage"})
    issues = norm.check_normalization("x", read=lambda n: files.get(n))
    assert [i.code for i in issues] == ["normalization_unchecked"]
    assert "could not be read" in issues[0].message


# -- readers ------------------------------------------------------------------------


def test_reader_for_a_directory_reads_local_files(tmp_path: Path) -> None:
    for name, data in _ckpt().items():
        assert data is not None
        (tmp_path / name).write_bytes(data)
    assert norm.check_normalization(str(tmp_path)) == []
    assert norm.reader_for(str(tmp_path))("absent.json") is None


def test_reader_for_a_hub_id_uses_hf_hub_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class EntryNotFoundError(Exception):
        pass

    (tmp_path / "config.json").write_bytes(b"{}")
    calls: list[tuple[str, str]] = []

    def hf_hub_download(repo_id: str, filename: str) -> str:
        calls.append((repo_id, filename))
        if filename != "config.json":
            raise EntryNotFoundError(filename)
        return str(tmp_path / filename)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download  # type: ignore[attr-defined]
    errors = types.ModuleType("huggingface_hub.errors")
    errors.EntryNotFoundError = EntryNotFoundError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)

    read = norm.reader_for("lerobot/not-a-local-dir")
    assert read("config.json") == b"{}"
    assert read("missing.json") is None
    assert calls == [
        ("lerobot/not-a-local-dir", "config.json"),
        ("lerobot/not-a-local-dir", "missing.json"),
    ]


# -- preflight wiring ---------------------------------------------------------------


def test_run_preflight_appends_checkpoint_issues() -> None:
    seen: list[str] = []

    def fake(path: str) -> list[CompatIssue]:
        seen.append(path)
        return [CompatIssue("error", "normalization_stats_unused", "m")]

    report = preflight.run_preflight(checkpoint="me/policy", normalization=fake)
    assert seen == ["me/policy"]
    assert [i.code for i in report.errors] == ["normalization_stats_unused"]


def test_run_preflight_without_checkpoint_reads_no_files() -> None:
    def boom(path: str) -> list[CompatIssue]:  # pragma: no cover - must not run
        raise AssertionError(path)

    assert preflight.run_preflight(normalization=boom).ok is True


def test_main_passes_checkpoint_through() -> None:
    got: dict[str, Any] = {}

    def run(task: str | None, **kw: Any) -> CompatibilityReport:
        got.update(kw, task=task)
        return CompatibilityReport()

    assert preflight.main(["--checkpoint", "me/policy"], run=run) == 0
    assert got == {"checkpoint": "me/policy", "task": None}


def test_hub_id_without_huggingface_hub_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    issues = norm.check_normalization("lerobot/not-a-local-dir")
    assert [i.code for i in issues] == ["normalization_unchecked"] * 2
    assert "huggingface_hub" in issues[0].message
