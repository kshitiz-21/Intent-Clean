"""Report Phase 2 validation metrics on synthetic and UCI data separately."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from src.detect import Detector, Mode, findings, write_document
from src.profile import FEATURES, Profiler, Settings
from training.corrupt import RATES
from training.detector import DEFAULT_MODEL, DEFAULT_SYNTHETIC, DEFAULT_UCI, fit
from training.features import Event, Examples, synthetic_examples, uci_examples

MODES: tuple[Mode, ...] = ("rules", "ml", "hybrid")


def _rates(tp: int, fp: int, fn: int, *, applicable: bool) -> dict[str, int | float | None]:
    return {
        "precision": (tp / (tp + fp) if tp + fp else 0.0) if applicable else None,
        "recall": tp / (tp + fn) if applicable and tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if applicable and tp + fn else None,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "support": tp + fn,
    }


def score(batch: Examples, mode: Mode, detector: Detector, settings: Settings) -> dict[str, object]:
    """Score verified events and report known legitimate flags separately."""

    start = perf_counter()
    with threadpool_limits(limits=1):
        matched = findings(batch.candidates, detector, mode)
        predicted = {(item.candidate.code, item.candidate.key) for item in matched}
    inference_seconds = perf_counter() - start
    by_code = settings.rules["issue_codes"]
    unscored = Counter(code for code, _ in predicted if code not in batch.eligible_codes)
    genuine_flags = len(predicted & batch.genuine_flags)
    observed = {point for point in predicted - batch.genuine_flags if point[0] in batch.eligible_codes}
    true = batch.positives - batch.genuine_flags
    if any(code not in batch.eligible_codes or code not in by_code for code, _ in true):
        raise ValueError("Validation truth contains an issue code outside its declared scope")
    tp = Counter(code for code, _ in observed & true)
    fp = Counter(code for code, _ in observed - true)
    fn = Counter(code for code, _ in true - observed)
    metrics = {
        code: _rates(tp[code], fp[code], fn[code], applicable=code in batch.eligible_codes)
        for code in by_code
    }
    for code, metric in metrics.items():
        metric["macro_exclusion"] = (
            None if metric["support"] else
            "no verified positives" if code in batch.eligible_codes else "outside verified scope"
        )
    families = {}
    for family in sorted(set(by_code.values())):
        codes = [code for code, member in by_code.items() if member == family and code in batch.eligible_codes]
        families[family] = _rates(sum(tp[code] for code in codes), sum(fp[code] for code in codes),
                                  sum(fn[code] for code in codes), applicable=bool(codes))
    supported = [record["f1"] for record in metrics.values() if record["support"]]
    supported_families = [record["f1"] for record in families.values() if record["support"]]
    return {
        "macro_f1": sum(supported) / len(supported) if supported else None,
        "macro_codes": len(supported),
        "fixed_taxonomy_zero_fill_f1": sum(supported) / len(by_code),
        "family_macro_f1": sum(supported_families) / len(supported_families) if supported_families else None,
        "false_positives": sum(fp.values()),
        "positive_support": len(true),
        "input_rows": batch.input_rows,
        "known_legitimate_spikes": len(batch.genuine_flags),
        "legitimate_spikes_flagged": genuine_flags,
        "unscored_findings": dict(unscored),
        "profile_seconds": batch.profile_seconds,
        "inference_seconds": inference_seconds,
        "runtime_seconds": batch.profile_seconds + inference_seconds,
        "per_code": metrics,
        "per_family": families,
    }


AUDIT_MASK = frozenset({"rule_hit", "signal_1", "signal_2", "signal_3", "signal_4"})


def mask_rule_features(batch: Examples) -> Examples:
    """Remove direct rule indicators and check-specific decision signals."""
    candidates = [replace(item, features=tuple(0.0 if name in AUDIT_MASK else value
                                               for name, value in zip(FEATURES, item.features, strict=True)))
                  for item in batch.candidates]
    return replace(batch, candidates=candidates)


def validate(synthetic: Path, uci: Path, detector: Detector, settings: Settings,
             ablation: Detector | None = None) -> dict[str, object]:
    """Evaluate both validation partitions without refitting or selecting thresholds."""

    profiler = Profiler(settings)
    scenarios = []
    for rate in RATES:
        for name, batch in (
            ("synthetic", synthetic_examples(synthetic, "validation", rate, profiler)),
            ("uci_controlled", uci_examples(uci, "validation", rate, detector.seed, profiler)),
        ):
            scenario = {"dataset": name, "rate_percent": rate,
                        "modes": {mode: score(batch, mode, detector, settings) for mode in MODES}}
            if ablation is not None:
                scenario["ml_without_rule_signals"] = score(mask_rule_features(batch), "ml", ablation, settings)
            scenarios.append(scenario)
    return {
        "partition": "validation",
        "seed": detector.seed,
        "macro_f1_support": "Mean over issue codes with verified positives in the scenario",
        "uci_scope": "Controlled name variants and verified same-place controls only",
        "rules_only": detector.rules_only,
        "learned_thresholds": {code: model.threshold for code, model in detector.models.items()},
        "scenarios": scenarios,
    }


def main() -> None:
    """Run the frozen detector on the explicitly allowed validation partitions."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--uci", type=Path, default=DEFAULT_UCI)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("experiments/phase2-validation.json"))
    parser.add_argument("--audit", action="store_true", help="Refit a grouped training-only rule-feature ablation")
    args = parser.parse_args()
    settings = Settings.load()
    if args.output.resolve() == args.model.resolve():
        parser.error("The report output must be separate from the model artifact")
    try:
        detector = Detector.load(args.model, settings)
        ablation = None
        if args.audit:
            profiler = Profiler(settings)
            batches = []
            for rate in RATES:
                batches.append(mask_rule_features(synthetic_examples(args.synthetic, "train", rate, profiler)))
                batches.append(mask_rule_features(uci_examples(args.uci, "train", rate, detector.seed, profiler)))
            ablation = fit(batches, detector.seed, settings)
        report = validate(args.synthetic, args.uci, detector, settings, ablation)
        write_document(args.output, report)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for record in report["scenarios"]:
        summary = " ".join(f"{mode}={result['macro_f1']:.3f}" for mode, result in record["modes"].items())
        print(f"{record['dataset']} {record['rate_percent']}% {summary}")


if __name__ == "__main__":
    main()
