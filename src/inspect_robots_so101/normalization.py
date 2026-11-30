"""Checkpoint normalization check: will the postprocessor really unnormalize the actions?

A LeRobot policy outputs normalized actions; the postprocessor's ``unnormalizer_processor``
turns them into joint commands with statistics read from its ``state_file``. LeRobot looks
each statistic up by splitting the key at its last dot (``action.mean`` -> feature
``action``) and, when the feature has no entry, returns the tensor **unchanged, with no
error** (``NormalizerProcessorStep._apply_transform``; huggingface/lerobot#4415). So a
checkpoint whose statistics are missing, or stored under keys the runtime never reads
(``so100.buffer.action.mean``, as in ``lerobot/smolvla_base``), sends the policy's
normalized output to the motors as if it were degrees. The same holds for the state on
the way in.

``compat.check_compatibility`` cannot see this: it compares declared ``.info``, and the
statistics live in files. This module reads only those files (the two processor JSONs and
the safetensors header each points at). It loads no model, imports no torch, and reads
no tensor data: presence of the keys is the whole question.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

from inspect_robots.compat import CompatIssue

from inspect_robots_so101.policy import OBS_STATE

ReadFn = Callable[[str], bytes | None]
"""Return a checkpoint file's bytes, or ``None`` when the checkpoint has no such file."""

MAX_HEADER_BYTES = 100_000_000
"""The safetensors library refuses a larger header; so do we, before decoding it."""

_SIDES = (
    # (file side, LeRobot step, norm_map entry, direction)
    ("post", "unnormalizer_processor", "ACTION", "unnormalizes"),
    ("pre", "normalizer_processor", "STATE", "normalizes"),
)


def safetensors_keys(buf: bytes) -> set[str]:
    """Return the tensor names in a safetensors buffer, reading only its header."""
    if len(buf) < 8:
        raise ValueError("not a safetensors file")
    (n,) = struct.unpack("<Q", buf[:8])
    if n > MAX_HEADER_BYTES:
        raise ValueError(f"safetensors header of {n} bytes is over the limit")
    if n == 0 or 8 + n > len(buf):
        raise ValueError("not a safetensors file")
    header = json.loads(buf[8 : 8 + n])
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    return {k for k in header if k != "__metadata__"}


def state_file_problem(name: str) -> str | None:
    """Say why a ``state_file`` could load from outside the checkpoint, or ``None``.

    LeRobot loads ``base_path / state_file`` when that path exists, so an absolute path
    or a ``..`` segment reads statistics from wherever it points on this machine.
    """
    if "\\" in name:
        return "contains a backslash"
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return "is an absolute path"
    if ".." in name.split("/"):
        return 'climbs out of the checkpoint with ".."'
    return None


def local_reader(root: Path) -> ReadFn:
    """Read files from a local ``pretrained_model`` directory."""

    def read(name: str) -> bytes | None:
        p = root / name
        return p.read_bytes() if p.is_file() else None

    return read


def hub_reader(repo_id: str) -> ReadFn:
    """Read files from a Hugging Face Hub repo (``huggingface_hub`` ships with lerobot)."""

    def read(name: str) -> bytes | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            return Path(hf_hub_download(repo_id, name)).read_bytes()
        except EntryNotFoundError:
            return None

    return read


def reader_for(pretrained_path: str) -> ReadFn:
    """Pick the local or Hub reader the way LeRobot does: an existing directory wins."""
    root = Path(pretrained_path)
    return local_reader(root) if root.is_dir() else hub_reader(pretrained_path)


def _unchecked(side: str, why: str) -> CompatIssue:
    return CompatIssue(
        "warning",
        "normalization_unchecked",
        f"policy_{side}processor.json: {why}; normalization was not checked.",
    )


def _check_side(
    read: ReadFn, side: str, step_name: str, entry: str, verb: str, feature: str
) -> list[CompatIssue]:
    raw = read(f"policy_{side}processor.json")
    if raw is None:
        return [_unchecked(side, "not in the checkpoint (legacy format?)")]
    steps = json.loads(raw).get("steps")
    named: list[dict[str, Any]] = [
        s for s in (steps if isinstance(steps, list) else []) if isinstance(s, dict)
    ]
    step = next((s for s in named if s.get("registry_name") == step_name), None)
    if step is None:
        names = [str(s.get("registry_name")) for s in named]
        custom = [n for n in names if "normaliz" in n]
        why = (
            f"uses {', '.join(custom)}, which this check does not model"
            if custom
            else f"has no {step_name} step"
        )
        return [_unchecked(side, why)]
    mode = ((step.get("config") or {}).get("norm_map") or {}).get(entry)
    if not mode or mode == "IDENTITY":
        return []
    state_file = step.get("state_file")
    if not isinstance(state_file, str) or not state_file:
        return [
            CompatIssue(
                "error",
                "normalization_stats_missing",
                f"The {side}processor {verb} {entry} with {mode} but names no statistics "
                f"file; LeRobot passes {feature!r} through unchanged.",
            )
        ]
    problem = state_file_problem(state_file)
    if problem:
        return [
            CompatIssue(
                "error",
                "normalization_state_file_outside",
                f"The {side}processor's state_file {state_file!r} {problem}; LeRobot would "
                "load statistics from outside the checkpoint.",
            )
        ]
    buf = read(state_file)
    if buf is None:
        return [
            CompatIssue(
                "error",
                "normalization_stats_missing",
                f"The {side}processor reads {state_file}, which is not in the checkpoint.",
            )
        ]
    features = {k.rsplit(".", 1)[0] for k in safetensors_keys(buf)}
    if feature in features:
        return []
    near = sorted(f for f in features if f.endswith("." + feature))
    where = f" (they are under {', '.join(near)})" if near else ""
    return [
        CompatIssue(
            "error",
            "normalization_stats_unused",
            f"The {side}processor {verb} {feature!r} with {mode}, but {state_file} has no "
            f"{feature!r} statistics{where}. LeRobot passes the tensor through unchanged "
            "with no error, so the arm would be driven by normalized values.",
        )
    ]


def check_normalization(pretrained_path: str, *, read: ReadFn | None = None) -> list[CompatIssue]:
    """Return issues for a checkpoint whose normalization would silently not apply.

    Errors: statistics the runtime never reads, a statistics file that is named but
    absent or not named at all, or a ``state_file`` that points outside the checkpoint.
    A file that cannot be read or a policy-specific normalizer is a warning
    (``normalization_unchecked``), never a silent pass.
    """
    rd = read if read is not None else reader_for(pretrained_path)
    issues: list[CompatIssue] = []
    for side, step_name, entry, verb in _SIDES:
        # The adapter always hands LeRobot its state as ``observation.state`` (policy.OBS_STATE).
        feature = "action" if entry == "ACTION" else OBS_STATE
        try:
            issues += _check_side(rd, side, step_name, entry, verb, feature)
        except ImportError:
            issues.append(_unchecked(side, "a Hub id needs huggingface_hub (the lerobot extra)"))
        except Exception as exc:  # unreadable or malformed files: say so, never pass
            issues.append(_unchecked(side, f"could not be read ({exc})"))
    return issues
