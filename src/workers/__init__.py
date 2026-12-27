"""Load exactly one approved local artifact per specialist."""

from io import BytesIO
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path

import joblib
import yaml

from src.contracts import Issue, WorkerId
from src.profile import CONFIG, PROVENANCE, Profile, Profiler, Settings, Source
from src.ingest import _header_key
from src.workers.base import (
    FrozenModel, ReadOnlySnapshot, Record, SourcePolicy, Worker, digest, header_id, preprocessing_digest,
)
from src.detect import settings_digest
from src.workers.w1_schema import SchemaWorker
from src.workers.w2_format import FormatWorker
from src.workers.w3_missing import MissingWorker
from src.workers.w4_semantic import SemanticWorker
from src.workers.w5_duplicates import DuplicateWorker
from src.workers.w6_outlet import OutletWorker
from src.workers.w7_anomaly import AnomalyWorker
from src.workers.w8_conflict import ConflictWorker

WORKERS: dict[WorkerId, type[Worker]] = {
    worker.id: worker for worker in (
        SchemaWorker, FormatWorker, MissingWorker, SemanticWorker,
        DuplicateWorker, OutletWorker, AnomalyWorker, ConflictWorker,
    )
}


def feature_hash(worker: WorkerId) -> str:
    """Fingerprint shared and specialist feature code."""

    directory = Path(__file__).resolve().parent
    specialist = next(path for path in directory.glob("w*.py") if path.name.startswith(worker.lower()))
    return sha256((digest(directory / "base.py") + digest(specialist)).encode()).hexdigest()


def load_worker(worker: WorkerId, root: Path = CONFIG.parent) -> Worker:
    """Load the registry-selected immutable model from the trusted local project."""

    registry = yaml.safe_load((root / "config" / "model_registry.yaml").read_text(encoding="utf-8"))
    if not registry.get("release"):
        raise ValueError("No worker model release is approved. Candidate benchmarking is in progress.")
    entry = registry["workers"][worker]
    version = entry.get("version", registry["release"])
    settings = Settings.load(root / "config")
    if settings_digest(settings) != registry["configuration_sha256"]:
        raise ValueError("Worker configuration fingerprint mismatch")
    if "artifact" not in entry and entry["status"] in {"rules_only", "review_only"}:
        return WORKERS[worker](settings, threshold=float(entry["threshold"] or 0.5),
                               version=version, status=entry["status"])
    artifact_root = (root / "models" / "slm").resolve()
    path = root / entry["artifact"]
    if path.is_symlink() or path.resolve().parent != artifact_root or path.suffix != ".joblib":
        raise ValueError("Worker artifact must be a local model in models/slm")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != entry["artifact_sha256"]:
        raise ValueError("Worker artifact hash mismatch")
    if feature_hash(worker) != entry["feature_sha256"]:
        raise ValueError("Worker feature version mismatch")
    context = joblib.load(BytesIO(payload))
    if not isinstance(context, FrozenModel) or context.kind != WORKERS[worker].kind:
        raise ValueError("Worker artifact has the wrong model kind")
    if preprocessing_digest(context) != entry["preprocessing_sha256"]:
        raise ValueError("Worker preprocessing fingerprint mismatch")
    return WORKERS[worker](settings, context, threshold=float(entry["threshold"]),
                           version=version, status=entry["status"])


def prepare_snapshot(snapshot_id: str, sources: Sequence[Source], issues: Sequence[Issue], *,
                     policies: Mapping[str, SourcePolicy] | None = None,
                     settings: Settings | None = None, profile: Profile | None = None) -> ReadOnlySnapshot:
    """Make an immutable aligned worker view from the ingest/detector inputs."""

    if profile is None:
        profile = Profiler(settings).build(sources)
    records = {}
    for source in sources:
        if source.table is None or source.key not in profile.alignments:
            continue
        alignment = profile.alignments[source.key]
        for index, row in enumerate(source.rows, 1):
            values = {alignment.get(name, name): value for name, value in row.values.items()
                      if name not in row.formulas and _header_key(name) not in PROVENANCE}
            if row.id in records:
                raise ValueError("Duplicate immutable row ID in snapshot")
            records[row.id] = Record(row.id, source.table, source.key, values, row.source_row or index)
        for header in source.headers:
            if _header_key(header) in PROVENANCE:
                continue
            identifier = header_id(source.key, header)
            sample = next((row.values[header] for row in source.rows
                           if row.values.get(header) and header not in row.formulas), "")
            records[identifier] = Record(identifier, source.table, source.key, {
                "header": header, "sample": sample,
                "occupied": "|".join(alignment.get(name, name) for name in source.headers if name != header),
            })
    return ReadOnlySnapshot(snapshot_id, records, tuple(issues), policies or {})


__all__ = ["ReadOnlySnapshot", "Record", "SourcePolicy", "Worker", "header_id", "load_worker", "prepare_snapshot"]
