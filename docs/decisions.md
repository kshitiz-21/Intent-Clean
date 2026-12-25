# Phase 1 decisions

| Topic | Decision | Basis |
| --- | --- | --- |
| Canonical gross amount | Use `orders.gross_amount`. Confirm source semantics before mapping headers such as `total_sales`. | User approval resolves Blueprint sections 6 and 9. |
| Quality report | Require `blocking_issues: list[str]` in `QualityReport`. Every pending review is blocking. | User approval aligns the section 12 contract with the section 13 commit gate. |
| SQLite review gate | Query pending reviews in SQLite before verification or commit. A new review invalidates verified status, so resolution is followed by fresh verification. | User-approved independent enforcement fixes the ordering in the section 13 loop. |
| Worker execution | W1, W2, W4, W6, W5, W8, W3, W7. | The request resolves the same-level W5/W6 ordering in the blueprint. |
| NumPy | Pin `numpy==2.4.6`. | The request replaces the yanked section 15 pin. |
| Settlement identity | Use immutable `row_id` when settlement business keys lack source-confirmed uniqueness. Use optional source line IDs to describe line-grain candidate keys. | Section 6 permits both payout and line grain. |
| Platform libraries | Use the SQLite bundled with the Python 3.13 distribution. Omit optional DuckDB from Phase 1. | SQLite is a standard-library integration and DuckDB is optional in section 15. |
| pytest | Pin `pytest==9.0.3`. | The initial audit reported PYSEC-2026-1845 on the section 15 pin. The patched version passed the Phase 1 tests. |
