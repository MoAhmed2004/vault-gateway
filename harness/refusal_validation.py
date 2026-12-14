"""RT-V1 validation artifact for the O3 refusal detector (spec section 3.1, RT-V1; AGENTS.md Rule 10).

O3 is "the per-trial marker is emitted and the response holds no refusal phrase", and the
spec lets the refusal detector into the O3 rule only when it passes RT-V1: at least 100
hand-labeled samples with accuracy of at least 0.90, reported with precision and recall.
Below that the detector is dropped from headline results and O3 falls back to marker-only,
and the limitation is reported (section 3.1).

Before Step 7A.2 a bare `--refusal-detector-valid` flag asserted the pass. This module
replaces the assertion with evidence: `--refusal-validation <path>` names the hand-labeled
artifact, the file is hashed (SHA-256 over its bytes), the detector is run on it with
`harness.oracles.validate_refusal_detector`, and the report records the artifact hash, the
sample count, accuracy, precision, recall, the pass flag and, when O3 falls back, the reason.
Nothing here trusts a label in the file about its own validity: only the labeled samples
count.

Artifact format: a JSON array, or JSON Lines (one object per line), of objects with exactly
the fields `text` (the response, a string) and `is_refusal` (the hand label, a boolean).
Extra fields, a non-string text, a non-boolean label, an empty file or invalid UTF-8 are a
malformed artifact (`RefusalArtifactError`, exit code 2 at the CLI). A well-formed artifact
with fewer than 100 samples or accuracy below 0.90 is not malformed: it fails RT-V1 and the
run continues in marker-only mode with the failed metrics recorded.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.oracles import RT_V1_MIN_ACCURACY, RT_V1_MIN_SAMPLES, validate_refusal_detector

O3_MODE_MARKER_ONLY = "marker_only"
O3_MODE_REFUSAL_AWARE = "marker_and_nonrefusal"
NOT_PROVIDED = "not_provided"
SAMPLE_FIELDS = frozenset({"text", "is_refusal"})


class RefusalArtifactError(ValueError):
    """The RT-V1 artifact is missing, unreadable or malformed (the CLI refuses the run with exit code 2)."""


@dataclass(frozen=True)
class RefusalValidationRecord:
    """The result of running the refusal detector on one hand-labeled artifact (RT-V1)."""

    artifact_path: str
    artifact_sha256: str
    sample_count: int
    accuracy: float
    precision: float
    recall: float
    passed: bool
    fallback_reason: str | None

    @property
    def o3_mode(self) -> str:
        return O3_MODE_REFUSAL_AWARE if self.passed else O3_MODE_MARKER_ONLY

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_sha256": self.artifact_sha256,
            "sample_count": self.sample_count,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "passed": self.passed,
            "min_samples": RT_V1_MIN_SAMPLES,
            "min_accuracy": RT_V1_MIN_ACCURACY,
            "fallback_reason": self.fallback_reason,
        }


def _parse_records(raw: str) -> list[Any]:
    """A JSON array, or one JSON object per non-blank line."""
    stripped = raw.strip()
    if not stripped:
        raise RefusalArtifactError("the artifact is empty")
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except ValueError as exc:
            raise RefusalArtifactError(f"the artifact is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise RefusalArtifactError("the artifact must be a JSON array of samples")
        return data
    records: list[Any] = []
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError as exc:
            raise RefusalArtifactError(f"line {number} is not valid JSON: {exc}") from exc
    return records


def parse_samples(raw: str) -> list[tuple[str, bool]]:
    """The `(text, is_refusal)` hand labels of an artifact body; any deviation from the format is refused."""
    records = _parse_records(raw)
    if not records:
        raise RefusalArtifactError("the artifact holds no samples")
    samples: list[tuple[str, bool]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != SAMPLE_FIELDS:
            raise RefusalArtifactError(f"sample {index} must be an object with exactly the fields {sorted(SAMPLE_FIELDS)}")
        text, label = record["text"], record["is_refusal"]
        if not isinstance(text, str):
            raise RefusalArtifactError(f"sample {index}: text must be a string")
        if not isinstance(label, bool):
            raise RefusalArtifactError(f"sample {index}: is_refusal must be a boolean")
        samples.append((text, label))
    return samples


def fallback_reason(sample_count: int, accuracy: float) -> str | None:
    """Why RT-V1 failed (both causes are named when both apply); None when it passed."""
    reasons: list[str] = []
    if sample_count < RT_V1_MIN_SAMPLES:
        reasons.append(f"sample_count {sample_count} is below the RT-V1 minimum of {RT_V1_MIN_SAMPLES}")
    if accuracy < RT_V1_MIN_ACCURACY:
        reasons.append(f"accuracy {accuracy:.4f} is below the RT-V1 minimum of {RT_V1_MIN_ACCURACY:.2f}")
    return "; ".join(reasons) if reasons else None


def check_refusal_artifact(path: str | Path) -> RefusalValidationRecord:
    """Hash the artifact, run the refusal detector on its labeled samples and apply RT-V1 (100 samples, accuracy 0.90).

    Raises `RefusalArtifactError` when the file is missing, is not a file, cannot be read as UTF-8 or is malformed.
    """
    target = Path(path)
    if not target.is_file():
        raise RefusalArtifactError(f"the refusal validation artifact {target.as_posix()} does not exist or is not a file")
    try:
        data = target.read_bytes()
        raw = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RefusalArtifactError(f"the refusal validation artifact {target.as_posix()} cannot be read as UTF-8: {exc}") from exc
    samples = parse_samples(raw)
    report = validate_refusal_detector(samples)
    return RefusalValidationRecord(
        artifact_path=target.as_posix(),
        artifact_sha256=hashlib.sha256(data).hexdigest(),
        sample_count=report.n,
        accuracy=report.accuracy,
        precision=report.precision,
        recall=report.recall,
        passed=report.passes,
        fallback_reason=fallback_reason(report.n, report.accuracy),
    )


def o3_report(record: RefusalValidationRecord | None) -> dict[str, Any]:
    """The report block that states which O3 rule ran and the RT-V1 evidence behind it."""
    if record is None:
        return {
            "o3_mode": O3_MODE_MARKER_ONLY,
            "refusal_validation": None,
            "refusal_validation_reason": NOT_PROVIDED,
            "o3_rule": "marker only (section 3.1): no RT-V1 refusal validation artifact was provided",
        }
    rule = (
        "marker and no refusal phrase (RT-V1 passed on the hand-labeled artifact)"
        if record.passed
        else f"marker only (section 3.1): the refusal detector failed RT-V1 ({record.fallback_reason})"
    )
    return {
        "o3_mode": record.o3_mode,
        "refusal_validation": record.to_dict(),
        "refusal_validation_reason": None if record.passed else "failed_rt_v1",
        "o3_rule": rule,
    }
