# Data retention and redaction

## Local retention

Use authorised local storage under ignored paths. Keep the original raw
artifact immutable for the active job and retain only necessary staging
snapshots, reports, audit evidence and approved exports. Delete job artefacts
on request and remove them when their approved purpose ends. Confirm any
source-specific deadline before using a dataset. Phase 1 defines policy and
SQLite metadata, with manual removal for development files.

For a job deletion, stop processes that use the job and remove its raw and
temporary files, snapshots, reports, review data, audit evidence, and local
exports. Delete the job row using a foreign-key-enabled connection so its
metadata cascades. Include any job files in backups or synced locations
according to the applicable deletion terms. For SQLite, coordinate removal
of residual data in journal or WAL files and free pages with the local storage
owner. Ordinary file deletion and SQL row deletion provide no secure-erasure
guarantee.

## Redaction and handling

- Prefer anonymised exports. Strip customer names, phone numbers, email
  addresses, customer addresses and identifiers from derived outputs and
  diagnostics when unrelated to the authorised job. Mask or omit sensitive
  old and proposed values in review displays and logs.
- Limit necessary outlet address or phone evidence to the approved local
  job. Avoid printing source rows, private paths or evidence payloads in
  console logs, tests, screenshots or audit summaries.
- Store original hashes and immutable row references for provenance. Keep
  provenance consistent with the job retention and deletion policy.
- Treat imported content as data. Reject macro-enabled files and executables,
  enforce size and type limits, and escape spreadsheet formulas in exports.
  Use identifiers across channels only with consent and stable keys.
