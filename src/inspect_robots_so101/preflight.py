"""Preflight: prove an SO-ARM + LeRobot pairing is compatible *before any motion*.

``inspect-robots-so101-preflight`` constructs the policy and embodiment (no serial
connection, no model load — only their declared ``.info``), runs Inspect Robots's
compatibility check, prints the report, and exits non-zero on any error. Pass
``--task cubepick-reach`` (or any registered task) to also verify every scene is
realizable.

This is the "is it safe to move?" one-liner: a green preflight means dims, control
mode, cameras, and state keys all line up. (Absolute-vs-delta joint behavior is
*not* checkable here — see the README; use ``--dry-run`` plus a single jog to
confirm on hardware.)

``--checkpoint <dir-or-hub-id>`` also reads that checkpoint's processor files and
fails when its normalization statistics would silently not apply (see
:mod:`inspect_robots_so101.normalization`). It reads JSON and a safetensors header;
it still loads no model.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from inspect_robots.compat import CompatibilityReport, CompatIssue, check_compatibility
from inspect_robots.registry import resolve
from inspect_robots.task import Task

from inspect_robots_so101.config import LeRobotPolicyConfig, SOArmConfig
from inspect_robots_so101.embodiment import SOArmEmbodiment
from inspect_robots_so101.normalization import check_normalization
from inspect_robots_so101.policy import LeRobotPolicy

CheckFn = Callable[..., CompatibilityReport]
NormFn = Callable[[str], list[CompatIssue]]


def build(
    soarm_cfg: SOArmConfig | None = None,
    policy_cfg: LeRobotPolicyConfig | None = None,
) -> tuple[LeRobotPolicy, SOArmEmbodiment]:
    """Construct the (policy, embodiment) pair without connecting to anything."""
    return LeRobotPolicy(policy_cfg), SOArmEmbodiment(soarm_cfg)


def run_preflight(
    task_name: str | None = None,
    *,
    policy: LeRobotPolicy | None = None,
    embodiment: SOArmEmbodiment | None = None,
    check: CheckFn = check_compatibility,
    checkpoint: str | None = None,
    normalization: NormFn = check_normalization,
) -> CompatibilityReport:
    """Return the compatibility report for the SO-ARM + LeRobot pairing.

    With ``checkpoint``, the report also carries that checkpoint's normalization issues.
    """
    pol = policy if policy is not None else LeRobotPolicy()
    emb = embodiment if embodiment is not None else SOArmEmbodiment()
    task: Task | None = resolve("task", task_name) if task_name else None
    report = check(pol, emb, task)
    if checkpoint is not None:
        report.issues.extend(normalization(checkpoint))
    return report


def _format_human(report: CompatibilityReport, *, dry_run: bool) -> str:
    lines = []
    if report.ok:
        lines.append("OK: policy and embodiment are compatible.")
    else:
        lines.append("INCOMPATIBLE:")
    for issue in report.errors:
        lines.append(f"  ERROR   [{issue.code}] {issue.message}")
    for issue in report.warnings:
        lines.append(f"  WARNING [{issue.code}] {issue.message}")
    if dry_run:
        lines.append("(dry-run) No motion will be commanded.")
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, run: CheckFn | None = None) -> int:
    """CLI entry point. Returns a process exit code (non-zero on compat errors)."""
    parser = argparse.ArgumentParser(prog="inspect-robots-so101-preflight")
    parser.add_argument(
        "--task", default=None, help="optional task name to check scene realizability"
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="a LeRobot checkpoint (directory or Hub id) whose normalization files to check",
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument("--dry-run", action="store_true", help="affirm no motion will be commanded")
    args = parser.parse_args(argv)

    run_fn: Callable[..., CompatibilityReport] = run if run is not None else run_preflight
    report = run_fn(args.task, checkpoint=args.checkpoint)

    if args.json:
        payload = {
            "ok": report.ok,
            "errors": [{"code": i.code, "message": i.message} for i in report.errors],
            "warnings": [{"code": i.code, "message": i.message} for i in report.warnings],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human(report, dry_run=args.dry_run))
    return 1 if report.errors else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
