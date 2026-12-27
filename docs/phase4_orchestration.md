# Phase 4 orchestration

The Phase 4 runner stages candidates and records an audit ledger locally.
It uses the existing rules versions of the workers while model promotion
is pending. Staging is a proposal workflow. A later phase owns independent
verification and publication of a master dataset.

## Router and DAG

Exact issue codes use the configured worker taxonomy. Separate issues on
the same row can produce separate assignments. W1 batches headers by
source. Unknown issues enter review unless a trusted caller supplies an
explicit worker allowlist and an optional learned router produces an
adequately confident prediction. The classifier combines TF-IDF issue
descriptions with detector feature summaries, uses multiclass logistic
regression, and checks scores without inflating them by renormalizing
over a smaller allowlist. Routing an ambiguous description alone does not
give a worker permission to invent a correction.

The scheduler orders work as W1 → W2 → W4 → W5/W6 → W8 → W3/W7.
It rejects unknown dependencies, self-dependencies, cycles and
dependencies that reverse worker stages. The runner executes one wave at
a time. After staging a change it rebuilds the profiling view and issues
against the new candidate hash. Downstream comparisons can use approved
typed shadows while the original observed text stays in the candidate.

The [routing metrics](../experiments/phase4-router.json) use 45
hand-authored fitting descriptions, 18 calibration descriptions, and 18
other ambiguous validation descriptions. The constrained learned router
got 18/18 right on that set, including two review decisions. The
taxonomy-only baseline sent all 18 to review and got the two review
cases right. Both methods routed eight of eight exact-code controls.
The small, intentionally descriptive set measures development behavior.
No real-world routing accuracy has been established.

## Ambiguous POS routing evaluation

The existing logistic router and its original 0.169450 threshold were
evaluated without refitting or retuning. Both modes used the same case
inputs and worker scopes. The benchmark has 29 source-backed cases built
from the local synthetic Harbor & Hearth POS data and the six-row fixture,
plus 23 separately authored POS challenges. The source-backed examples
deliberately describe observations without their exact issue codes to
exercise the fallback. They do not measure how often actual exports
produce unclassified issues. The benchmark scores routing decisions only.
It does not execute worker proposals.

| Ambiguous cases | Mode | Review | Correct worker | Wrong worker |
|---|---|---:|---:|---:|
| All 52 | Rules only | 52 (100.0%) | 0 | 0 |
| All 52 | Constrained logistic | 33 (63.5%) | 16 | 3 (5.8%) |
| Source-backed 29 | Rules only | 29 (100.0%) | 0 | 0 |
| Source-backed 29 | Constrained logistic | 26 (89.7%) | 2 | 1 (3.4%) |
| Authored 23 | Rules only | 23 (100.0%) | 0 | 0 |
| Authored 23 | Constrained logistic | 7 (30.4%) | 14 | 2 (8.7%) |

A worker assignment where the expected outcome is manual review counts
as a wrong-worker assignment. The logistic router sent the fixture's
`INR 600` amount to W7 instead of W2, an approved status spelling variant
to W8 instead of W4, and a receipt-number collision with no trusted shared
namespace to W5 instead of review. Both modes correctly routed all 16
exact-code controls.

The enablement criterion was fewer reviews without additional wrong
assignments, with exact-code parity. The classifier failed that criterion
and stays disabled by default. The pipeline still uses the taxonomy and
sends unclassified cases to review. The source-backed examples share two
synthetic sources and some description templates. They provide evidence
against enabling this artifact and do not establish accuracy on live POS
exports. [Per-case outcomes and input fingerprints](../experiments/phase4-router-pos.json)

```sh
python -m training.router_pos_benchmark --report /tmp/intentclean-router-pos-recheck.json
```

## Candidate and patch ledger

The SQLite writer stages each wave and its audit entries in one
transaction. It checks the candidate hash, current old value, field,
worker action, and allowed coordinates. It guards protected fields,
typed conversions, and identity links. A conflicting target routes the
eligible proposals to review. Duplicate links remain soft annotations
and preserve the source rows. An exact retry returns the stored receipt
and leaves the ledger count unchanged.

The ledger records the worker, model version, evidence, expected old
value, observed before value, proposal, actual after value, and
disposition for every patch. Proposed equals applied plus review plus
rejected. An issue with no worker proposal is listed separately in
orchestration output. It is not counted as a patch.

## Reproduce on the six-row fixture

```sh
python -m training.router --model data/phase4/router-model.json --report experiments/phase4-router.json
python -m src.orchestrate tests/fixtures/pos_mg_road.csv --output data/phase4/pos-demo
python -m pytest -q
```

The router artifact is optional and experimental. Pass `--router-model`
with a validated artifact when integrating the router through a trusted
caller. The normal fixture run uses exact routing and the rules workers.
Use `--job-id` for separate inputs sharing an output database.

The fixture stages two header mappings, the P1006 `gross_amount_typed`
shadow of `600`, and P1002's status correction. The raw amount remains
`INR 600`. P1001 and P1004 stay distinct. The ambiguous dates and
unconfirmed `Total_Sales` header mapping remain open, and the ledger
reconciles as 4 proposed = 4 applied + 0 review + 0 rejected.

The output directory contains `candidate.sqlite`, `candidate.json`,
`audit.json` and `orchestration.json`. These are local development
artifacts under the ignored `data/` directory. This Phase 4 run preceded the worker release. Mendeley stays reserved
for final testing.
