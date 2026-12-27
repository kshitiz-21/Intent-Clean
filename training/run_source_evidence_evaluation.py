"""Run the frozen pipeline with the documented synthetic producer contracts."""

import argparse
from pathlib import Path

from src.loop import pipeline
from src.workers import WORKERS, SourcePolicy, load_worker
from training.final_evaluation import RATES, ROOT, evaluate, load_json

import json


def declared_policies(paths: list[Path]) -> dict[str, SourcePolicy]:
    """Declare source contracts from the generator and training protocol, without gold labels."""

    policies = {}
    for path in paths:
        role = path.parent.name.split("-", 2)[2]
        if path.name == "orders.csv":
            policies[str(path.resolve())] = SourcePolicy(
                currency="INR", date_order="dmy",
                mappings=(("Total_Sales", "gross_amount"),) if role == "orders" else (),
                authoritative_fields=("status",) if role == "orders" else (),
            )
        elif path.name == "order_items.csv" and role == "orders":
            # The synthetic generator emits every item and defines gross as their line sum.
            policies[str(path.resolve())] = SourcePolicy(currency="INR", authoritative_fields=("line_total",))
    return policies


def run(partition: str, root: Path, rates: list[str]) -> None:
    """Separate source-only pipeline execution from scoring on known labels."""

    if partition not in {"validation", "test"}:
        raise ValueError("Use validation or test only")
    root.mkdir(parents=True, exist_ok=True)
    workers = {worker: load_worker(worker) for worker in WORKERS}
    for rate in rates:
        source = ROOT / "scenarios" / f"{rate}pct" / partition / "data"
        inputs = sorted(source.glob("*/*.csv"))
        output = root / f"synthetic-{rate}"
        policies = declared_policies(inputs)
        result = pipeline(inputs, output, settlement_grain="payout", workers=workers, policies=policies)
        print(partition, rate, result.after.quality.status, result.after.quality.hard_failures,
              len(result.after.quality.remaining_issues), flush=True)
        scored = evaluate(rate, output, partition=partition)
        report = load_json(output / "report.json")
        scored["unresolved_order_versions"] = len({item["evidence"]["order_key"]
            for item in report["7_review_queue"]["open"] if item["reason"] == "unresolved_order_versions"})
        with (output / "source-evidence-metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(scored, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("validation", "test"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--rates", nargs="+", choices=RATES, default=list(RATES))
    args = parser.parse_args()
    run(args.partition, args.run_root, args.rates)
