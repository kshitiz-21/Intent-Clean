"""Frozen logistic detection, hybrid Issue batches, and local inference."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np

from src.contracts import Issue
from src.profile import FEATURES, Candidate, Profiler, Settings, read_sources

Mode = Literal["rules", "ml", "hybrid"]


def settings_digest(settings: Settings) -> str:
    """Fingerprint the rule, schema, and alias definitions used by a model."""

    payload = json.dumps([settings.schema, settings.aliases, settings.rules], sort_keys=True)
    return sha256(payload.encode()).hexdigest()


def write_document(path: Path, value: object) -> None:
    """Atomically publish a local JSON document."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class LogisticCode:
    """One one-vs-rest classifier on a shared feature vector."""

    intercept: float
    weights: list[float]
    threshold: float


@dataclass(frozen=True, slots=True)
class Detector:
    """A portable CPU-only detector artifact."""

    seed: int
    config_digest: str
    models: dict[str, LogisticCode]
    rules_only: dict[str, str]
    training: dict[str, object]

    def save(self, path: Path) -> None:
        """Save coefficients as data rather than executable serialization."""

        write_document(path, {"version": 1, "features": FEATURES, **asdict(self)})

    @classmethod
    def load(cls, path: Path, settings: Settings) -> "Detector":
        """Load a version-matched local detector artifact."""

        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1 or tuple(payload["features"]) != FEATURES:
            raise ValueError("Detector artifact feature schema does not match this release")
        if payload["config_digest"] != settings_digest(settings):
            raise ValueError("Detector artifact was trained with a different detection configuration")
        models = {code: LogisticCode(**record) for code, record in payload["models"].items()}
        for code, model in models.items():
            if (code not in settings.rules["issue_codes"] or len(model.weights) != len(FEATURES)
                or not 0 <= model.threshold <= 1
                or not np.isfinite([model.intercept, *model.weights]).all()):
                raise ValueError(f"Invalid detector coefficients for {code}")
        return cls(payload["seed"], payload["config_digest"], models, payload["rules_only"], payload["training"])

    def probabilities(self, candidates: Sequence[Candidate]) -> dict[int, float]:
        """Return probabilities only where a code has a trained classifier."""

        by_code: dict[str, list[int]] = defaultdict(list)
        for index, item in enumerate(candidates):
            if item.code in self.models:
                by_code[item.code].append(index)
        scores = {}
        for code, indices in by_code.items():
            model = self.models[code]
            matrix = np.asarray([candidates[index].features for index in indices], dtype=np.float64)
            logits = np.clip(matrix @ model.weights + model.intercept, -700, 700)
            scores.update(zip(indices, (float(value) for value in 1 / (1 + np.exp(-logits))), strict=True))
        return scores


@dataclass(frozen=True, slots=True)
class Finding:
    """A rule or model hit at one benchmark coordinate."""

    candidate: Candidate
    rule_hit: bool
    ml_hit: bool
    probability: float | None


def findings(candidates: Sequence[Candidate], detector: Detector | None, mode: Mode) -> list[Finding]:
    """Apply rules, learned thresholds, or their union."""

    if mode != "rules" and detector is None:
        raise ValueError("A detector artifact is required for ML and hybrid modes")
    scores = detector.probabilities(candidates) if mode != "rules" and detector else {}
    found = []
    for index, item in enumerate(candidates):
        rule_hit = mode != "ml" and bool(item.rule_ids)
        probability = scores.get(index)
        ml_hit = (detector is not None and probability is not None
                  and probability >= detector.models[item.code].threshold)
        if rule_hit or ml_hit:
            found.append(Finding(item, rule_hit, ml_hit, probability))
    return found


def make_issues(snapshot: str, matches: Sequence[Finding], settings: Settings) -> list[Issue]:
    """Batch by source, table, code and field while retaining per-site evidence."""

    batches: dict[tuple[str, str, str, str], dict[tuple[str, ...], list[Finding]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for match in matches:
        item = match.candidate
        batches[item.source, item.table, item.code, item.column][item.key].append(match)
    issues = []
    for (source, table, code, column), by_key in sorted(batches.items()):
        rule_ids: set[str] = set()
        row_ids: set[str] = set()
        events = []
        score = 0.0
        for _, hits in sorted(by_key.items()):
            item = hits[0].candidate
            row_ids.update(item.row_ids)
            site_rules = {rule for hit in hits if hit.rule_hit for rule in hit.candidate.rule_ids}
            rule_ids.update(site_rules)
            probabilities = [hit.probability for hit in hits if hit.probability is not None]
            probability = max(probabilities) if probabilities else None
            score = max(score, 1.0 if site_rules else probability or 0.0)
            event = {
                "row_ids": item.row_ids,
                "rule_ids": sorted(site_rules),
                "ml_score": probability,
                "ml_hit": any(hit.ml_hit for hit in hits),
                "feature_summary": dict(zip(FEATURES, item.features, strict=True)),
                "details": item.evidence,
            }
            events.append(event)
        key = json.dumps([snapshot, source, table, code, column])
        issues.append(Issue(
            id=sha256(key.encode()).hexdigest(), snapshot=snapshot, code=code, table=table,
            row_ids=sorted(row_ids), column=column, score=score,
            evidence={"rule_ids": sorted(rule_ids), "family": settings.rules["issue_codes"][code],
                      "severity": "review", "source": source, "observations": events},
        ))
    return issues


def main() -> None:
    """Detect issues on local CSV or XLSX files and write Phase 1 contracts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=("rules", "ml", "hybrid"), default="hybrid")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settlement-grain", choices=("payout", "line"))
    args = parser.parse_args()
    unique = list(dict.fromkeys(item.resolve() for item in args.inputs))
    protected = {*unique}
    if args.model:
        protected.add(args.model.resolve())
    if args.output.resolve() in protected:
        parser.error("The JSON output must be separate from the source files and model artifact")
    settings = Settings.load()
    try:
        detector = Detector.load(args.model, settings) if args.model else None
        sources = [source for path in unique for source in read_sources(path, settlement_grain=args.settlement_grain)]
        snapshot = sha256(json.dumps(sorted((source.key, source.digest) for source in sources)).encode()).hexdigest()
        profile = Profiler(settings).build(sources)
        issues = make_issues(snapshot, findings(profile.candidates, detector, args.mode), settings)
        write_document(args.output, [issue.model_dump(mode="json") for issue in issues])
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(issues)} issue batches to {args.output}")


if __name__ == "__main__":
    main()
