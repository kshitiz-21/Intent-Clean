# IntentClean
## CPU-based dataset cleaner using a Specialized Learning Module (SLM)

**B.M.S. College of Engineering, Department of Machine Learning (B.E. AI & ML)**
**Mini Project Work (24AM5PWMPW) | Semester 5 'B' | Team 10 | A.Y. 2026-27 | Review 1: 28-11-2026**

| Team member | USN |
|---|---|
| Fazal Mohammad Ali | 1BF24AI062 |
| Hardik Mangal | 1BF24AI069 |
| Kshitiz Gupta | 1BF24AI093 |

**Faculty in-charge:** Dr. Sandeep Varma N, Associate Professor

This is a cleaner-only design aligned with the HLD-LLD v8 deck. It is a proposed implementation and experimental protocol, not evidence of completed training. Thresholds and dataset sizes are targets, not measured results.

## 1. Abstract and problem statement

Data cleaning means finding and correcting errors, duplicates and inconsistencies so that data is accurate, consistent and ready for use. Restaurant data from POS systems, delivery platforms and spreadsheets often has inconsistent formats, duplicate orders, ambiguous outlet identities and conflicting financial values. Merging these sources without verification can double-count sales, merge distinct outlets and distort revenue.

IntentClean accepts multiple CSV/XLSX files. A hybrid profiler detects issues, an AI orchestrator routes them to eight specialist workers, a single writer integrates their proposed patches, and an independent verifier decides whether to commit, roll back and retry, or send to human review. The outputs are verified master tables, a validation report and an audit trail.

The workers together form the **SLM (Specialized Learning Module)**: our own small task-specific models, trained and benchmarked offline and run on an ordinary CPU. It is a project-specific term, not a Small Language Model. No LLM is used at runtime.

### 1.1 Why existing tools are a poor fit

| Tool | List price (USD) | Approx. INR per year | Why it is a poor fit |
|---|---|---|---|
| Alteryx Designer | About $5,195 per user per year [6] | ₹4.9 lakh | Per named user; Windows desktop; server for automation quoted separately |
| Alteryx One Starter | $250 per user per month ($3,000 a year) [7] | ₹2.9 lakh | Cloud only, flat files only, no automation runs |
| Talend Data Quality | About $10–12k per seat per year (user report) [8] | ₹9.5–11.4 lakh | Custom vendor quote; single user-reported figure |
| Informatica Data Quality | Custom; median about $290k per year (4 buyer reports) [9] | ₹2.8 crore | Enterprise contracts; no free plan |

A casual-dining restaurant with ₹5 lakh monthly revenue and an 8–12% net margin earns about ₹4.8–7.2 lakh a year [10], so one Designer licence could absorb roughly 70–100% of that profit. Prices are third-party estimates (vendors quote custom prices), converted at about ₹95 per US$ [11].

### 1.2 Sample data issues (synthetic `POS_MG_Road` sheet)

| OrderNo | OrderDate | Total_Sales | Status | Ext_Ref | Problem in this row |
|---|---|---|---|---|---|
| P1001 | 03/04/2026 | 450 | Delivered | SW-9001 | Same order also in the Swiggy file; date 03/04 is ambiguous |
| P1002 | 03/04/2026 | 1200 | delivrd | — | Misspelt status label |
| P1003 | 04/04/2026 | 300 | Delivered | — | No issue (clean row) |
| P1004 | 04/04/2026 | 450 | Delivered | — | Same amount as P1001 but a different order |
| P1005 | 05/04/2026 | 2000 | Delivered | — | Genuine festival spike: flag, never delete |
| P1006 | 05/04/2026 | INR 600 | Cancelled | — | Amount stored as text with a currency prefix |

A rule such as "same amount = duplicate" would wrongly merge P1001 and P1004, and "delete outliers" would remove the genuine order P1005. `03/04/2026` can mean 3 April or 4 March; without source metadata the cleaner asks instead of guessing.

Sample workbook: https://docs.google.com/spreadsheets/d/1lYaWCp3XOlNf11WUnAqRSAy2xnH8sEpAPqX-KEF6IPU/edit?usp=sharing

## 2. Objective and target users

**Detect and repair data errors:** build a CPU-based pipeline that detects and repairs errors across restaurant data sources. Evaluate on held-out data.

| Target | Value |
|---|---|
| Detection macro-F1 | ≥ 0.80 |
| Auto-repair precision | ≥ 0.95 |

Also measure repair recall, damage rate, coverage, runtime and improvement over a rules-only baseline. Aim for zero observed critical false merges in the held-out demo set. These are goals, not guarantees.

**Target users (TAM):** small and mid-sized restaurant owners who run 4–5 disconnected systems (POS, Swiggy/Zomato, websites, spreadsheets) and cannot justify enterprise cleaning tools or a dedicated data team.

**Basic idea:** a cost-effective cleaner that runs on an ordinary CPU, so owners can take business decisions from clean, verified data. IntentClean supplies that data; it does not produce business analytics itself.

## 3. Literature review and base paper

| Paper | Methodology | Findings and reported metric | Limitation | Proposed improvement |
|---|---|---|---|---|
| [1] DeMix (Deng et al., 2026) | Influence vectors and multi-label classification to identify error types | Diagnoses mixed errors; reported 22.61% improvement in debugging F1 across 11 tasks | Designed around training samples and validation predictions | Route restaurant issues to specialist workers using table-level evidence |
| [2] TabClean (Wang et al., 2026) | LLM synthesises guarded Python repairs, validated on labelled cells | Mean repair F1 0.91 across six benchmarks; best F1 on five | Sparse IDs and addresses can require external evidence | Add independent financial checks and outlet-identity constraints |
| [3] TR-Agent (Fan et al., 2026) | LLM iteratively repairs tables using downstream model feedback | Downstream F1: Titanic 0.7706, Breast Cancer 0.9650, Meat 0.9055 | Requires an LLM and a downstream evaluator during cleaning | Frozen CPU workers and bounded retry after independent verification |
| [4] AutoDCWorkflow (Li et al., 2025) | LLM generates OpenRefine workflows from a table and an analysis goal | Gemma 2–27B: answer F1 0.6256, workflow F1 0.6456 | Minimally cleaned table for one analysis goal | Reusable verified restaurant master tables |
| [5] DemandClean (Qian et al., 2025) | Reinforcement learning selects repair, deletion or no action | Comparable or better prediction than Repair All, with 80.0% fewer repairs and 80.7% fewer deletions | Optimises predictive utility and cleaning cost | Preserve uncertain transactions and reconcile financial totals |

### 3.1 Base paper (TR-Agent) vs IntentClean

| TR-Agent | IntentClean |
|---|---|
| Tabular knowledge extraction | Upload and ingest |
| LLM error detection | Hybrid detection and AI router |
| LLM + IPython error repair | 8 frozen CPU SLM workers |
| Downstream ML model F1 feedback loop | Integrator and independent IQA gates, rollback/retry (max 5) or human review |
| LLM report generation | Verified master and audit exports |
| Cloud LLM, prompt-sensitive, generic tables | No runtime LLM, CPU-first laptop, financial and outlet safety |
| Token budget | Deterministic DAG and human review |

### 3.2 Research questions and hypotheses

- RQ1: Does hybrid detection improve macro-F1 over rules alone? H1: it improves recall without excessive false positives.
- RQ2: Do fixed specialist winners with verification reduce wrong repairs compared with rules-only and generic candidate-ranker systems? H2: repair precision improves, possibly at lower coverage.
- RQ3: Does independent verification reduce financial-total errors and false outlet merges compared with cleaning without it?

The contribution is the domain-focused architecture, a reproducible model-selection protocol and empirical evaluation, not a new fundamental ML algorithm.

## 4. Scope

**Core (in scope)**

- CSV/XLSX ingestion, 10,000–30,000 rows, 25 MB upload cap.
- Public restaurant listings, internal POS exports and online-order exports.
- Hybrid profiling, AI router and 8 frozen workers.
- Independent verifier (IQA) and human review queue.
- Downloadable clean tables, validation report and audit CSV.

**Optional extensions**

- Richer geographic (Haversine) matching.
- Inventory and expense tables when available.
- REST API endpoints (`/jobs`, `/review`).

**Out of scope:** analytics, dashboards and KPI reporting; free-form intent or question parsing; forecasting; live Swiggy/Zomato APIs; scraping; runtime LLMs; training neural foundation models; real-time production deployment; full accounting integration.

Online-order data means uploaded order-level exports, not live access. A listing with `online_order=Yes` shows only an ordering capability, not order volume.

## 5. High-level design

A cleaner-only pipeline with five core stages.

```mermaid
flowchart LR
 S1[01 Ingest and Detect] --> S2[02 AI Orchestrator]
 S2 --> S3[03 SLM Workers]
 S3 --> S4[04 Integrate and Verify]
 S4 -->|pass| S5[05 Master and Exports]
 S4 -->|rollback or retry, max 5| S1
 S4 -->|uncertain| H[Human review]
 H --> S1
```

| Stage | Responsibility | Output to next stage |
|---|---|---|
| 01 Ingest and Detect | Validate, hash, identify grain, stage typed data, profile | Issues |
| 02 AI Orchestrator | Route issues and order tasks | Tasks |
| 03 SLM Workers | Frozen W1–W8 predict on read-only data | Patches |
| 04 Integrate and Verify | Single writer applies patches; verifier and loop controller judge them | Candidate that passes (Q ≥ 0.95, G = 1, no blockers) |
| 05 Master and Exports | Immutable master, review queue, report and downloads | Final outputs |

Failure returns to Stage 1 so that new errors are detected again.

## 6. Canonical data model and ingestion

| Table/grain | Core fields |
|---|---|
| brands / one brand | brand_id, brand_name |
| venues / physical site | venue_id, address, locality, city, pincode |
| outlets / brand at venue | outlet_id, brand_id, venue_id, outlet_name |
| orders / one order | outlet_id, channel, external_order_id, placed_at, status, currency, gross_amount, discounts, tax, refund_amount, net_sales (if defined), delivery_minutes |
| order_items / one line | order_key, line_id, item_name, category, quantity, unit_price, line_total |
| settlements / one payout or settlement line | channel, settlement_id, order_key (if available), commission, fee, payout, settlement_date |
| listings / outlet-source-date | outlet_id, source, observed_at, rating, rating_scale, rating_count, cuisine, price_basis, price, online_order_available |
| audit / one change | job_id, patch_id, row_id, field, old_value, new_value, worker_id, model_version, confidence, evidence, status |

Every record retains source_id, source_row, immutable row_id and original source file hash. Orders use namespace-aware IDs (source/merchant account as needed); order_items must not deduplicate solely on order_id. Same venue does not prove same outlet; same brand does not prove same venue. For sources without stable IDs, block candidates and seek evidence before merging. Repeated listing snapshots at different dates are not duplicates.

Read strings first, preserve raw columns and leading zeroes; use openpyxl for Excel, record formula cells without evaluating. Identify table grain by required field patterns and ask user when ambiguous. Map only compatible semantic fields, preserve unknown columns. Keep typed shadows; do not concatenate public listings into sales facts. Map schema before cross-source checks; batch W1 per source. Re-run profiler after mapping. Validate join cardinality (many orders to one outlet) and quarantine invalid rows with reason. Record row accounting: N_input = N_parsed + N_quarantined.

Null taxonomy: unknown, not applicable, not yet rated, redacted, conflict. Preserve unknown values and distinguish estimated values. Dates are timezone-aware where source metadata supports it. INR is a default only for confirmed Indian sources; no guessed exchange rates.

## 7. Profiling and detection

Compute column types, null-token count, uniqueness, pattern frequencies, numeric ranges, robust quantiles, candidate duplicate blocks, conflicting source values and foreign-key violations. Rule examples: rating outside declared scale; date not parseable; order status not in approved taxonomy; negative quantity without return semantics; amount reconciliation only using confirmed source definitions.

Learned detector: train a multi-label one-vs-rest logistic regression on rule indicators, character patterns, relative frequencies, missingness, robust deviation, column semantics and source metadata. A cell can have multiple issue codes. Fit preprocessing only on training data. Use a held-out threshold per issue. Rules can independently raise issues. Union and deduplicate detector findings; do not infer that an anomaly is an error.

Math: missing rate = missing applicable cells / applicable cells; parse rate = successfully parsed non-null values / non-null values; IQR = Q3-Q1; flag values outside [Q1-1.5 IQR,Q3+1.5 IQR] within comparable outlet/channel groups. Robust z = 0.6745(x-median)/MAD; if MAD=0 use IQR or flag insufficient variation. For a dependency X -> Y, violation = 1 - sum_x max_y count(x,y)/N. Dependencies are signals, not laws unless defined in the schema.

Issue contract: issue_id, snapshot_id, issue_type, table, row_ids, column, severity, rule_ids, feature_summary, candidate_refs, detector_score. Work with batches, not one call per cell.

## 8. AI orchestrator (not the SLM)

Train a lightweight multi-class routing classifier (TF-IDF issue description plus detector feature vector, logistic regression). Input includes issue type evidence, table grain, column role and prior failure reason. Output is a worker ID or REVIEW. Use known issue labels as trusted constraints; a clear schema issue cannot route to the anomaly worker. In multi-label cases create one task per relevant worker. A deterministic dependency scheduler enforces W1 -> W2 -> W4 -> W5/W6 -> W8 -> W3/W7, with additional dependencies as necessary. W7 can flag early but final verification follows repairs. Reprofile after each dependency stage if issue coordinates or schema changed.

The router is trained once offline using independently labelled issue descriptions and correct worker labels; compare to direct rule mapping and report routing accuracy, rejection coverage and misroutes. If exact issue type already uniquely specifies the worker, rule routing is a strong baseline and the learned component adds value mainly for ambiguity. No worker retraining during cleaning.

Routing mathematics: p(w|x) = exp(z_w)/sum_j exp(z_j), where z_w = beta_w dot x + b_w. Choose highest allowed probability if above calibrated threshold, else review. The dependency graph is a DAG; topological ordering guarantees predecessors execute first. Loop iteration is outside the DAG.

## 9. SLM worker definitions and algorithm candidates

Eight problem families are the core scope. This consolidates the earlier twelve workers: format/units/temporal combine into W2, text/category into W4, geographical/address features into W6. All candidates are laptop-feasible and perform comparable outputs within each worker. Classifiers select from evidenced candidates; a shared deterministic transformation layer applies selected repairs. No model invents a transaction or address.

| Worker | Problem and prediction target | Candidate A | Candidate B | Candidate C | Primary selection metric | Safety / domain rule |
|---|---|---|---|---|---|---|
| W1 | Schema mapping: candidate field or UNKNOWN | Logistic regression | Random forest | Gradient boosting | macro-F1 | Reject incompatible grain; payout ≠ gross_sales |
| W2 | Format/type/units/dates: parser or conversion label | Logistic regression | Random forest | Small MLP | exact conversion accuracy | Ambiguous dates abstain; linear rescaling only if authorised |
| W3 | Missing recoverable numeric fields: predicted value | KNN regression | Random forest regression | HistGradientBoosting regression | normalized MAE | Shadow `_estimated` only; never impute sales or IDs |
| W4 | Text/category: select canonical candidate or UNKNOWN | Logistic regression | Linear SVM | Random forest | correction F1 | Approved alias dictionary only; novel dishes go to review |
| W5 | Duplicate transaction pairs: duplicate/distinct | Logistic regression | Random forest | Gradient boosting | duplicate precision then F1 | Soft `duplicate_of` only; block by channel/outlet |
| W6 | Outlet pairs: same outlet/distinct | Logistic regression | Random forest | Gradient boosting | match precision then F1 | Hard cannot-link on distinct outlet IDs/brands |
| W7 | Anomaly: anomaly score/label | Isolation Forest | Local Outlier Factor (novelty mode) | One-Class SVM | PR-AUC / F1 at chosen threshold | Flag only; never delete genuine spikes |
| W8 | Conflicting fields: rank supplied candidate truths | Logistic regression | Random forest | Gradient boosting | top-1 accuracy and precision | Preserve history; escalate unverified conflicts |

For W5 and W6 the primary metric applies with precision ≥ .95.

All models share identical task-specific features, splits and candidate sets for fair comparison. A model family can win more than one worker. W1/W4/W8 can use binary candidate scoring with ranking by probability and NONE rejection. W7 fits normal training records; report anomalies as flags, not guessed corrections. W3 is limited to numeric estimation and separate derived columns; categorical missingness is preserved or resolved by evidence via W4/W8. W2 parser accuracy is evaluated end-to-end, not just class accuracy.

### W1 schema matching
Input: source header, sample value shape, null rate, declared unit, candidate canonical field description. Features: character n-gram TF-IDF/cosine, Jaro-Winkler or edit ratio, parse rate, metadata compatibility. Output: selected canonical field, confidence. Reject incompatible grain, unknown semantics, duplicate target collisions. Example `total_sales` -> gross_sales only with definition; `payout` is not gross_sales. Evaluate gold field mapping and unknown rejection.

### W2 format / type / unit / temporal
Input raw string, source locale, column role, candidate parser labels (currency, decimal, DMY, MDY, ISO, rating scale). Features: character bins, separators, digits, source metadata. Output parser ID/abstain; apply parser mathematically. Example INR 1,200 -> 1200; rating 8/10 -> 4/5 only if linear rescaling authorised. Never pick ambiguous dates without supporting metadata. Evaluate exact typed value, not merely parse success.

### W3 missing values
Train KNN, RF, HGB regression on comparable complete rows. Input non-target features available at inference (outlet/channel/day/category); do not leak target via totals. Evaluate masked known targets; estimate only permitted measures such as delivery duration in a separate derived column. Do not fill missing actual sales, tax, refunds, fees, IDs or ratings as observed facts. Keep `_estimated`, `is_imputed`, method and uncertainty; use held-out residual quantiles for empirical intervals, not a formal guarantee.

### W4 text and categorical normalisation
Build user-approved dictionary with aliases; generate top-k candidates by string similarity, then score using context and lexical features. Preserve unseen valid dish names; unknown candidate returns review. Examples `delivrd` -> delivered, `Non Veg` -> non_vegetarian, when approved taxonomy supports it. Candidate recall@k bounds final accuracy; report it separately.

### W5 transaction duplicates
Block by channel, merchant/outlet namespace, external order ID, or same outlet and time bucket where ID missing. Use timestamp delta, amount equality, item fingerprint, ID equality and source export overlap. Exact IDs still require compatible grain/status/version. Preserve status updates as versions; no hard deletion, use duplicate_of and exclusion only after verified confirmation. Train on hard negatives: two distinct orders with same amount/time; multiple items in same order.

### W6 outlet entity resolution
Block by city/locality or candidate brand; use name, address, phone and pin similarity, plus geographic distance if supplied. Gold labels distinguish same brand different outlet and different brand same venue. Pairwise match proposals form groups only after checking all relevant pair constraints; avoid unconstrained transitive merging. Outlet ID is separate from brand. Do not guess GPS/address values. Runtime links are reversible.

### W7 anomalies
Fit anomaly candidates on normal training records by compatible group (or use source/group features for small groups). Input numeric robust features, channel and day. Output anomaly score converted to thresholded flag. High festival sales, refunds and bulk orders can be genuine. Correct only when another worker has evidence; otherwise review. Assess PR-AUC, false positive rate, and robustness to legitimate rare events.

### W8 cross-source conflicts
For each field conflict, candidate values from actual source records, approved reference, or explicit owner choice. Features: source reliability estimated on training labels, timestamp relevance, agreement across independent sources, validation status and field type. Rank candidate values. Preserve temporal changes as history rather than conflict. Example POS payment and marketplace payout are different semantic fields, not conflicting truths. When no supporting evidence exists, retain conflict and ask user.

## 10. Mathematics of the candidate algorithms

**Logistic regression:** p(y=1|x)=1/(1+exp(-(w dot x+b))). Learn weights by minimising binary cross entropy, `-mean[y ln p + (1-y) ln(1-p)]`. A high score indicates a likely mapping/match, not certainty. Multi-class uses softmax.

**Decision tree and random forest:** For class proportions p_k, Gini impurity = 1-sum(p_k^2). Trees choose splits reducing weighted impurity. Forest trains many bootstrapped trees with random feature subsets; classification probability averages tree probabilities, regression averages predictions. Example 80 of 100 equal-weight hard votes support duplicate; score roughly 0.8 (actual sklearn probabilities average leaf probabilities).

**Gradient boosting / HistGradientBoosting:** F_m(x)=F_(m-1)(x)+eta*h_m(x). Each tree fits negative loss gradients (residuals for squared error). Example previous estimate 100, correction 20, learning rate .1 gives 102. Histogram binning speeds numeric split search.

**KNN regression:** d(x,z)=sqrt(sum_j((x_j-z_j)/s_j)^2), with fitted scales s_j and encoded categories. Prediction = sum_i w_i y_i/sum_i w_i, w_i=1/(d_i+epsilon). Neighbours with known 25, 30, 35 minutes equally weighted imply 30 minutes. Never treat this as an observed duration.

**Linear SVM:** learns a separating margin by minimising `0.5||w||^2 + C sum max(0,1-y_i(w dot x_i+b))`, labels ±1. Margin scores need calibration before confidence gating.

**MLP:** h = activation(Wx+b), output softmax for parser labels. Compare ReLU=max(0,x), tanh=(exp(x)-exp(-x))/(exp(x)+exp(-x)), logistic=1/(1+exp(-x)) using sklearn MLPClassifier; keep architecture and tuning budget comparable. Activation experiment is nested within W2 candidate C, not applied to trees or KNN. Use 32–64 hidden units, early stopping on training-only validation, small iterations. ReLU/tanh/logistic are proposed supported activations, not preselected winners.

**Isolation Forest:** unusual points tend to require fewer random splits. Score s(x,n)=2^(-E[h(x)]/c(n)), where c(n) approximates expected path length. High scores indicate suspicious records; sklearn score sign conventions differ.

**Local Outlier Factor:** reachability distance = max(k-distance(neighbour), distance(x,neighbour)); local reachability density is inverse mean reachability distance. LOF = mean neighbour density / point density. A point much less dense than neighbours scores high. Use novelty mode only on unseen rows.

**One-Class SVM:** learns a boundary containing typical data; kernel K(x,z)=exp(-gamma||x-z||^2); decision f(x)=sum_i alpha_i K(x_i,x)-rho. Negative decision indicates potential anomaly. Cap training subset to 2,000–5,000 rows for CPU time, equal subsampling protocol where appropriate.

**String similarity:** edit distance D is minimum insertion/deletion/substitution cost; similarity = 1-D/max(len(a),len(b)), with empty/empty defined separately. TF-IDF = term frequency times log-smoothed inverse document frequency; cosine = dot(a,b)/(norm(a)*norm(b)). Example `Cafe` vs `Cafee` has one edit, similarity 0.8. Use semantic context as well as spelling.

**Geographic distance (optional):** Haversine d=2R asin(sqrt(sin^2(delta_lat/2)+cos(lat1)cos(lat2)sin^2(delta_lon/2))); radians and R=6371 km. Nearness alone never proves outlet identity.

## 11. Offline training and permanent model selection

### 11.0 Model lifecycle (offline, separate from the runtime pipeline)

```mermaid
flowchart LR
 G[Trusted labelled data] --> S[Split by outlet and source]
 S --> C[Inject errors separately in each split]
 C --> A[Candidates A B C per worker]
 A --> V[Validation and threshold tuning]
 V --> F[Freeze one winner per worker]
 F --> T[Untouched test evaluation]
 F --> R[Versioned model registry]
 R --> P[Runtime SLM]
```

A worker never switches candidates at runtime. A new model version needs a separate offline experiment and release. If the winner is uncertain, it abstains.

### Data sources and labels

Use permissioned public restaurant listing data, an owner-provided anonymised export if available, and a synthetic POS/online order generator. Do not assume public listings include transactions. Generate synthetic outlet registry, item prices, orders, line items, discounts, cancelled/refunded records and settlements from explicit definitions. Target 10,000 clean orders, 1,000 listings, 20 outlets, 3 channels; scale by laptop capacity. These are design targets. Inspect public licensing, schema and provenance before use. Public messy data is not ground truth until manually reviewed.

Two members independently label a sample of ~200 real or realistic cases; third resolves disagreements. Store gold values/repair actions, known unknowns and legitimate outliers. Include distinct outlets, overlapping exports, adversarial ambiguities and missing fields with no recoverable truth. For schema labels, create source templates with known semantics. Avoid leaking synthetic corruption tags as features.

### Split and corruption protocol

Group clean base rows by outlet/source template and entity, split 60/20/20 train/validation/test before corrupting; ensure matched-pair entities do not cross partitions. Add source holdout and chronological holdout where enough records. Keep a small real labelled holdout separate. Train on 5%, 10%, 20% corruption scenarios (defined per eligible cells or per rows for duplicates); apply independent random seeds to splits. Include correlated errors: all rows in one file use thousands of rupees; one export repeats a day; one source swaps date convention; a platform abbreviates statuses. Keep clean cells as negatives. Save manifest with seed, original ID, changed field, error family, corrupted value, gold value. For multistage evaluation inject mixed errors on untouched base data.

### Experimental protocol

1. Fit feature extraction, imputation, scaling and candidate generation resources on training data only, except independent approved reference dictionaries frozen before split. Grouped cross-validation within training for a small hyperparameter grid (3–5 configurations per candidate).
2. Train each of 24 candidate models (8 workers x 3). W2 MLP compares three activations; count the extra variants explicitly. Use fixed seeds, CPU threads and time budgets; record training seconds and memory.
3. Tune confidence/abstention thresholds and calibrate classifier probabilities using disjoint training/calibration folds or a reserved portion of validation. Use Platt scaling where sample size permits. Do not use test labels.
4. Select winner on validation using worker-specific primary metric with safety constraint. W5/6 choose highest F1 among candidates meeting proposed precision >= .95; if none qualify, select best precision at meaningful coverage and deploy review-only. W3 minimises normalized MAE, excludes prohibited fields. Other classification workers maximise repair F1 or exact accuracy after rejecting unsuitable candidates. Tie-break within 0.01 metric points using lower runtime then memory. W7 uses PR-AUC and selects operating threshold using validation labels.
5. Freeze winner artifact, feature pipeline, threshold, supported scope, input schema and version. Evaluate frozen pipeline once on untouched test; if poor, report failure and design a new version with a new holdout, not silent test-set tuning.
6. Runtime loads registry only. Losing models retained in experimental folders, never invoked by router. If input is out-of-distribution, flag or request review.

Registry example (illustrative only; no actual winner chosen):

```yaml
release: v1.0
workers:
  W5:
    algorithm: PENDING_OFFLINE_SELECTION
    artifact: null
    threshold: null
    feature_version: pair-v1
    status: not_trained
```

Final registry must list W1–W8, model hash, preprocessing hash, training data hash and validation decision. Never present an example candidate as a measured winner. The registry file is `config/model_registry.yaml`.

### Evaluation mathematics

Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2PR/(P+R), macro-F1=mean per-class F1. Example TP=90 FP=5 FN=10: precision=.947, recall=.90, F1=.923. Repair TP requires correct action and value against gold; wrong repair of an erroneous cell can count as both FP and FN. False modification rate = changed originally clean applicable cells / originally clean applicable cells. Coverage = auto-applied eligible issues / eligible issues. Report review and unresolved counts; an abstaining system must not claim perfect effectiveness.

MAE=mean|y-yhat|; RMSE=sqrt(mean((y-yhat)^2)); normalized MAE=MAE/(training IQR or declared scale), with nonzero denominator. PR-AUC integrates precision-recall tradeoff, helpful for rare errors. Report per-family results; avoid averaging incompatible metrics into a claim of overall accuracy. Bootstrap by outlet or source if enough groups; otherwise report uncertainty qualitatively. Confidence threshold is empirically chosen, not statistically certified.

## 12. Low-level design and implementation contracts

| Stage | Modules | Components |
|---|---|---|
| 01 Ingest and Detect | `ingest.py`, `profile.py` | Validator and SHA-256; grain identification and typed staging; hybrid profiler (rules, IQR/MAD, ML) |
| 02 AI Orchestrator | `router.py`, `scheduler.py` | Constrained softmax router with allowlist; DAG scheduler (W1–W8 topological sort) |
| 03 SLM Workers | `workers/*.py`, `model_registry.yaml` | Read-only predict with frozen winners loaded from the versioned registry |
| 04 Integrate and Verify | `integrate.py`, `verify.py`, `loop.py` | Single-writer patch integrator; independent verifier (Q and G); loop controller (max 5) |
| 05 Master and Exports | `store.py`, `review.py`, `report.py`, `app.py` | Immutable master (Parquet and SQLite); cleaning UI, quality report, audit CSV |

```text
intentclean/
  app.py                     # Streamlit upload, review and report UI
  config/{schema.yaml, rules.yaml, aliases.yaml, model_registry.yaml}
  src/
    contracts.py              # Pydantic records
    ingest.py                 # readers, grain, provenance
    profile.py                # statistics and hybrid detector
    router.py                 # learned routing + allowlist
    scheduler.py              # DAG and dependency validation
    workers/{base.py,w1_schema.py,w2_format.py,w3_missing.py,
             w4_semantic.py,w5_duplicates.py,w6_outlet.py,
             w7_anomaly.py,w8_conflict.py}
    integrate.py              # single writer and patch conflicts
    verify.py                 # independent rules and preservation
    loop.py                   # bounded iteration state machine
    review.py                 # approve/reject and resume
    store.py                  # SQLite metadata and Parquet snapshots
    report.py                 # validation report from the audit log
  training/{generate.py,corrupt.py,split.py,features.py,benchmark.py,freeze.py}
  models/                     # immutable winning artifacts
  experiments/                # candidate results and logs
  tests/{unit,integration,gold,fixtures}/
  data/{raw,staging,master}/   # gitignored
  requirements.txt
  README.md
```

Contracts (Python-style pseudocode):

```python
class Issue:
    id: str; snapshot: str; code: str; table: str
    row_ids: list[str]; column: str; evidence: dict; score: float
class Task:
    issue_ids: list[str]; worker_id: str; snapshot: str
    depends_on: list[str]; task_id: str
class Patch:
    patch_id: str; snapshot: str; worker_id: str; model_version: str
    row_id: str; field: str; old: object; proposed: object
    confidence: float | None; evidence: dict; action: str
class QualityReport:
    snapshot: str; score: float; metrics: dict; hard_failures: list[str]
    gates_passed: bool  # G
    remaining_issues: list[str]; status: str
```

Worker interface `predict(task, readonly_snapshot) -> list[Patch]`. Workers cannot write tables. Router validates worker IDs; scheduler validates dependencies; integrator checks base snapshot and old-value preconditions, resolves collisions via review, commits only accepted patches. Schema migrations have column-level patch records; links and soft duplicate actions are special patch types. All changes log before/after and evidence. Model artifacts are trusted local files, never unpickle uploaded files.

Sequence: UI uploads -> storage saves immutable raw -> ingest assigns grain -> profiler creates issue batches -> router predicts specialist -> scheduler checks ordering -> worker loads frozen model -> integrator stages patches -> verifier computes independent metrics -> loop commits, rolls back or pauses -> store writes the master and report -> UI offers exports. A review approval requires fresh verification before commit.

Use Streamlit session state for job ID, persist actual state in SQLite; avoid duplicate execution on rerun with idempotency keys. Single process and sequential workers first; parallelism unnecessary. Optional API later: POST /jobs, GET /jobs/{id}, POST /review; not mandatory for demo.

## 13. Patch integration and provenance

Workers only propose patches. The single writer in Stage 4 applies them in DAG order to a candidate table.

**Preconditions (all must pass)**

1. The row and column exist.
2. The current value equals the patch's expected old value.
3. The base snapshot hash still matches.
4. The field is not protected.

If any check fails, the patch is rejected or sent to review. There is no last-write-wins.

**Audit record for every patch:** `patch_id`, `row_id`, field, old value, proposed value, worker and model version, confidence, evidence and status (applied, review or rejected).

**Patch accounting:** `N_proposed = N_applied + N_review + N_rejected`, for example 100 = 92 + 5 + 3. Duplicates become soft exclusions, never deletions.

## 14. Independent verification (IQA) and quality loop

The Independent Quality Analyser (IQA) computes five observable dimensions on fixed applicable denominators: completeness C (observed known fields / expected applicable fields), validity V (valid observed values / observed values), consistency S (passed predefined cross-field checks / applicable checks), uniqueness U (1 - confirmed extra duplicate records / fixed eligible input record count), preservation P (1 - unapproved/protected changes / protected cells). Unknown or uncomputable metrics are N/A and explicitly reported; do not count estimated values as observed. Track unresolved suspected duplicate count separately. For fixed comparable metric sets, Q=.20C+.20V+.20S+.15U+.25P. Example C=.96,V=.98,S=.94,U=.99,P=.98 => Q=.9695. This is a diagnostic quality index, not factual accuracy. Missing truth cannot be solved by score optimisation.

| Dimension | Weight | Score | Contribution |
|---|---|---|---|
| Preservation (P) | 0.25 | 0.98 | 0.2450 |
| Completeness (C) | 0.20 | 0.96 | 0.1920 |
| Validity (V) | 0.20 | 0.98 | 0.1960 |
| Consistency (S) | 0.20 | 0.94 | 0.1880 |
| Uniqueness (U) | 0.15 | 0.99 | 0.1485 |
| **Q** | **1.00** | | **0.9695** |

### Hard gates and commit rule

**Commit only if Q ≥ 0.95 AND G = 1 AND there are no blockers**, where `G = G1 × G2 × … × Gn` and each gate is pass (1) or fail (0). One failed gate rejects the candidate even if Q is 0.99.

| Gate | What is checked | Protects against |
|---|---|---|
| Raw data unchanged | SHA-256 of the upload still matches the Stage 1 hash | Altered source data |
| Row accounting | Every input row is kept, flagged, excluded or quarantined | Silent row loss |
| Protected fields | No unapproved edits to financial values or IDs | Wrong revenue, broken joins |
| Grain and outlet integrity | No cross-grain merges, no merge of distinct outlets, valid foreign keys | Inflated totals, merged outlets |
| Financial residual | (Candidate sum − baseline sum) − explained corrections ≈ 0 | Unexplained change in totals |

Also recompute amounts where their definitions are known, record every exclusion and estimator, and verify patches with separately implemented checks rather than worker confidence. Genuine duplicate removal may change totals if the ledger explains it.

If a gate fails, roll back to the best safe snapshot, log the failed patch signature and return to the Stage 1 profiler. Retry for at most 5 iterations, stopping early after 2 rounds with improvement below 0.001. The output is then labelled PARTIAL, never VERIFIED.

Policy: lossless deterministic operations can auto-apply with evidence; learned proposals require calibrated confidence and domain validity; sensitive or uncertain changes go to review regardless of score. Anomaly flags are not repairs. User approval never converts a guessed value into observed fact.

```python
best = raw_snapshot
seen = set()
for iteration in range(1, 6):
    issues = profile(best)
    tasks = route_and_schedule(issues)
    candidate = integrate(best, execute_frozen_workers(tasks))
    report = independent_verify(candidate, best, raw_snapshot)
    if report.hard_failures:
        rollback(candidate)
        record_failed_patches(report)
        # next iteration profiles best with failure diagnostics
    elif report.score >= .95 and report.gates_passed and not report.blocking_issues:
        return commit_verified(candidate)
    elif improves_without_damage(candidate, best, report):
        best = candidate
    if needs_human_review(report):
        return pause_and_resume_after_review(best)
    if repeated_state_or_no_progress(best, seen, report):
        break
return partial_output_with_limitations(best)
```

Use snapshot/content hashes and attempted-patch signatures to prevent repeating identical failed changes. Proposed minimum Q improvement .001 or reduction in blocking issues without regression; stop after two stagnant rounds or five total per job. Store iteration history, failures and remaining issues. A partial dataset must be labelled partial, never verified; its export must list the exclusions and unresolved issues. User review can pause the budget rather than infinite retry.

## 15. Validation report and exports

The report is built from the audit log, not generated by a language model, so every line traces to a logged change.

| # | Section | Contents |
|---|---|---|
| 1 | Verdict | VERIFIED, PARTIAL or REJECTED, with final Q and gate status |
| 2 | Quality scores | C, V, S, U and P, before and after |
| 3 | Issues found | Counts by issue type and severity |
| 4 | Patch accounting | Proposed, applied, review and rejected, reconciled |
| 5 | Hard-gate results | Pass or fail for each gate, with evidence |
| 6 | Financial reconciliation | Baseline sum, candidate sum, explained corrections, residual |
| 7 | Review queue | Approved, rejected, edited and still open |
| 8 | Audit trail and limits | Every change (old → new, worker, model version), unresolved issues and warnings |

Verdicts: **VERIFIED** meets the commit rule; **PARTIAL** has safe changes but open issues or an exhausted retry budget; **REJECTED** has no candidate that passes the hard gates.

**Exports:** quality report, repair log (audit CSV), verified tables (CSV/Parquet) and unresolved issues.

## 16. Tools and laptop constraints

| Stage | Tool | Version | Used for |
|---|---|---|---|
| Environment | Python | 3.13 | Pipeline language |
| 1 | openpyxl | 3.1.5 | Reading XLSX uploads |
| 1 | pandas + NumPy | 3.1.2 + 2.4.0 | Typed staging, profiling, patch application |
| 2, 3 | RapidFuzz | 3.14.3 | Fuzzy matching (W4, W5, W6) |
| 3 | scikit-learn + SciPy | 1.9.1 + 1.17.0 | 24 candidate models, 8 frozen winners, statistics |
| 4 | hashlib | Standard library | SHA-256 of raw files and snapshots |
| 4 | Pydantic | 2.12.5 | Typed task, patch and report records |
| 5 | PyArrow | 23.0.1 | Parquet master tables |
| 5 | SQLite | 3.51 | Job state, audit trail, hashes, review queue |
| 5 | Streamlit + Plotly | 1.68.0 + 6.5.2 | Upload, review and report UI; report charts |
| 5 (optional) | DuckDB | 2.0.1 | SQL summaries over Parquet for report figures |
| Testing | pytest | 9.0.2 | Unit and installation tests |

joblib (installed with scikit-learn) stores the frozen model artifacts. No GPU required. Prefer sklearn native libraries over transformers/XGBoost installs for MVP. Use sparse TF-IDF and constrained candidate blocking. For n rows exhaustive pairs n(n-1)/2, e.g. 10,000 -> 49,995,000; block by source/outlet/city to reduce comparisons; monitor candidate recall. Cap one-class SVM and nearest-neighbour training size; measure peak memory and runtime. Target laptop demo < 2 minutes per 10k rows after warm model load, not a guarantee.

Security: local-only data by default; redact customer identifiers, do not include phone/address in logs unnecessarily; no credentials, no raw files in Git; escape spreadsheet formulas on export; reject macros/executables, enforce size/type limits. Treat uploaded text as data not instructions. Do not infer customer identity across channels without consent and stable keys. Use authorised exports and check dataset licences. Delete job files on request according to stated local retention policy.

## 17. Evaluation plan and results templates

| Experiment | Compare | Record |
|---|---|---|
| E1 detection | rules vs hybrid | macro-F1, per-family PR, runtime |
| E2 worker selection | A/B/C for each W1–W8 | validation metric, test metric of winner, coverage, seconds, MB |
| E3 routing | fixed mapping vs AI constrained router | routing accuracy, rejection, wrong-worker rate |
| E4 system repair | dirty, rules-only, single generic candidate ranker (where meaningful), specialised SLM | repair precision/recall, damage, unresolved issues |
| E5 loop ablation | one pass vs verified iterations | quality index, repair F1, damage, retries |
| E6 confidence ablation | ungated proposals offline vs gated | precision/coverage/review count; never apply ungated to live data |
| E7 reconciliation | raw vs cleaned vs gold control totals | residual, absolute/relative total error, false merges |
| E8 robustness | unseen outlet/source, data-dependent errors, genuine outliers | per-family degradation and failure cases |

Generic ranker baseline applies only to candidate selection tasks; use rules baseline for numeric imputation/anomaly tasks. Compare all pipelines on same gold splits, eligible denominators and hardware. Publish actual results including negative outcomes, not invented values. For control-total absolute error = |computed-gold|; relative error = absolute error/|gold| when nonzero. Include variance across corruption seeds if time permits.

Fill one row per candidate: Worker | Algorithm | Feature version | Validation score | Threshold | Coverage | Runtime | Peak RAM | Selected?; held-out winner table separate. Include confusion matrices, repair examples, quality per iteration plots, elapsed runtime, and error analysis. No hard-coded metrics in UI.

## 18. Testing and acceptance checklist

Unit tests: ambiguous dates, rupee commas, blank IDs, rating NEW, scale conversion, null semantics, unknown category, price-for-two vs per-person. Entity tests: same brand distinct outlets, shared venue distinct brands, similar orders with different IDs, repeated export, status update, line-item grain. Online order tests: cancelled orders, partial refunds, duplicate payout, missing commissions, tax definitions, mixed channels. Integration tests: stale patch rejected, model registry immutable, invalid worker ID blocked, rollback on bad merge, no-progress stop, review resume, raw file hash unchanged. Report tests: patch counts reconcile, report lines trace to audit records, verdict matches gate results. Inject deliberate buggy patch and confirm independent verifier rejects it. End-to-end test on the sample sheet against a gold master table.

Acceptance: all eight workers have three experiment records or an explicitly documented incomplete experiment; frozen registry has one valid artifact per completed worker; no silent runtime candidate switching; verified/partial states clear; reference demo reproducible from fresh checkout; exports traceable to raw rows.

## 19. 3-day execution plan (six phases, three members)

Member A: data and profiling. Member B: model training. Member C: orchestration, verification and UI. Phase 1 fixes the contracts, so it must finish before parallel work starts.

| Phase | When | Work | Lead | Exit check |
|---|---|---|---|---|
| 1. Foundation and data | Day 1, first half | Repo, contracts, config, ingestion, synthetic data, error injection, splits | A (B and C review contracts) | Data reproduces from a seed; tests pass; contracts frozen |
| 2. Detection | Day 1, second half | Rules, IQR/MAD, logistic-regression detector; B starts feature builders; C starts integrator | A | Macro-F1 reported on validation data |
| 3. SLM workers | Day 2, first half | Train 3 candidates for each of W1–W8, tune thresholds, freeze winners, write registry | B (A helps) | Eight registry entries, each with a validation record |
| 4. Orchestration | Day 2, second half | Router, DAG scheduler, patch integrator, audit log | C (B connects workers) | Sample sheet produces patches and a reconciled ledger |
| 5. Verification | Day 3, first half | IQA score, hard gates, rollback loop, review queue, validation report | C (A writes gate tests) | A deliberately bad patch is rejected; raw hash unchanged |
| 6. UI, evaluation and demo | Day 3, second half | Streamlit app, end-to-end run, test-split results, README, demo | All | Fresh checkout runs the demo |

### 19.1 Limits for the 3-day build

These override larger targets elsewhere in this document.

- Keep all 8 workers and 3 candidates each, with at most 2 hyperparameter settings per candidate.
- Hand-check about 50 realistic cases instead of 200.
- Run E1–E4 and E7. Treat E5, E6 and E8 as optional.
- Skip the optional extensions (Haversine, inventory and expense tables, REST API) and DuckDB.
- Results rest mainly on synthetic data and must be labelled so. A worker that misses its safety target runs review-only.
- If a phase runs late, simplify the UI and charts first. Do not drop hard gates or invent results.

## 20. Worked end-to-end example

The six `POS_MG_Road` rows from section 1.2 run through W2, W4, W5 and W7, then the IQA gate.

| OrderNo | Sales after | Status after | Action recorded in the audit log |
|---|---|---|---|
| P1001 | 450 | Delivered | Date sent to review; soft `duplicate_of` SW-9001 (W5) |
| P1002 | 1200 | delivered | Status normalised through approved dictionary (W4) |
| P1003 | 300 | Delivered | Unchanged |
| P1004 | 450 | Delivered | Preserved as a distinct order (W5) |
| P1005 | 2000 | Delivered | Anomaly flag only; never deleted (W7) |
| P1006 | 600 | Cancelled | `INR 600` parsed to a number (W2) |

With more sources, W1 maps headers such as `OrderNo` and `order_id`, W6 links outlet aliases without merging distinct branches, and W8 ranks conflicting values or raises review. W3 estimates a permitted missing numeric value only in a separate `_estimated` column. While the P1001 date remains open, the job is not labelled VERIFIED if that issue is blocking.

## 21. Sustainable Development Goals

**SDG 8, Decent Work and Economic Growth**

- Detect duplicate orders and reconcile totals across POS and delivery exports.
- Flag uncertain financial changes for staff review to focus manual reconciliation.
- Give managers verified order and sales tables across outlets and channels.

**SDG 9, Industry, Innovation and Infrastructure**

- Standardise CSV and Excel exports into reusable master tables.
- Run specialist cleaning and validation on ordinary CPU laptops.
- Track repairs and source records so teams can audit reported figures.

## 22. Risks, limitations and viva

- Real data access is uncertain. Synthetic results do not prove generalisation; clearly label both kinds of evidence.
- Three days is very tight for 24 models. Reusable feature pipelines and classical models are essential; do not train a language model from scratch.
- Statistical validity cannot establish real-world truth. Unknown values remain unknown, score is diagnostic, review is necessary.
- AI routing can be redundant for unambiguous issue types; measure added value rather than forcing it.
- A frozen worker may fail on new source conventions; abstain and release retrained version offline only.
- Analytics is deliberately excluded to keep the project focused. Eight workers are a feasibility decision, not a claim that all restaurant errors are covered.

Viva: Why SLM? Project-defined Specialized Learning Module; not a language model. Why our own workers instead of an LLM? They run on a CPU, keep data local and behave reproducibly. Where is AI? Hybrid detector, learned worker assignment and specialist learned predictions. Why three algorithms? Empirical selection under identical splits. Why fixed winner? Reproducibility and CPU predictability. Why verification? A plausible prediction can violate independent rules or harm data. Why not always reach 100%? Missing facts and ambiguity are irrecoverable without evidence. What is novel? Domain-focused integration and measured tradeoffs, not an invented ML algorithm. What is the difference between detection and repair? Detection identifies suspected issues; repair needs recoverable evidence.

## 23. References

[1] J. Deng et al., "DeMix: Debugging Training Data with Mixed Data Error Types by Investigating Influence Vectors," ACM KDD, 2026. doi:10.1145/3770855.3817774

[2] Y. Wang et al., "TabClean: Reusable LLM-Synthesized Programs for Tabular Data Cleaning," arXiv preprint, 2026. arXiv:2606.25388

[3] S. Fan et al., "A Task-Driven Interpretable Data Cleaning Framework Based on LLM" (TR-Agent), 2026. doi:10.3233/FAIA251753

[4] L. Li et al., "AutoDCWorkflow: LLM-based Data Cleaning Workflow Auto-Generation and Benchmark," Findings of EMNLP, 2025. doi:10.18653/v1/2025.findings-emnlp.410

[5] Z. Qian et al., "DemandClean: A Multi-Objective Learning Framework for Balancing Model Tolerance to Data Authenticity and Diversity," PVLDB, 2025. doi:10.14778/3750601.3750666

[6] Vendr, "Alteryx pricing 2026," buyer guide, 2026. vendr.com/buyer-guides/alteryx-dd5fc

[7] Alteryx, "Alteryx One pricing: Starter edition," alteryx.com/platform/pricing, accessed Dec 2026

[8] PeerSpot, "Pricing and costs for Talend Data Quality," user review, accessed Dec 2026. peerspot.com

[9] CostBench, "Informatica Data Quality plans and pricing," 2026. costbench.com/software/data-observability/informatica-data-quality

[10] DineOpen, "Restaurant Profit Margins in India," Apr 2026. dineopen.com

[11] Wise, "US dollars to Indian rupees," accessed Dec 2026. wise.com
