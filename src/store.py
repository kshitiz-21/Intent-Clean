"""Publish immutable, verified-only Parquet and SQLite master versions."""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from src.integrate import CandidateSnapshot
from src.verify import Intake, Verification, check_raw


def table_rows(snapshot: CandidateSnapshot, verification: Verification) -> dict[str, list[dict]]:
    """Materialize retained records with immutable provenance and shadow fields."""

    tables = defaultdict(list)
    for key, row in sorted(snapshot.records.items()):
        if row.source_row is None or verification.row_dispositions.get(key) == "excluded":
            continue
        observed = dict(row.values)
        metadata = {}
        for field, value in snapshot.annotations.get(key, {}).items():
            name = field if field not in observed else f"intentclean_{field}"
            while name in observed or name in metadata:
                name = f"intentclean_{name}"
            metadata[name] = value
        tables[row.table].append({**observed, **metadata, "row_id": key, "source_id": row.source,
                                  "source_row": row.source_row, "source_file_hash": snapshot.source_hashes.get(row.source, "")})
    return dict(tables)


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def publish(root: Path, snapshot: CandidateSnapshot, verification: Verification, intake: Intake) -> Path:
    """Publish the exact verified snapshot or reject without updating the master."""

    quality = verification.quality
    if (quality.snapshot != snapshot.id or quality.status != "VERIFIED" or not quality.gates_passed
            or not verification.committable or not check_raw(intake.raw_hashes).passed):
        raise ValueError("Master publication requires the verified snapshot and unchanged source files")
    root.mkdir(parents=True, exist_ok=True)
    versions = root / "versions"
    versions.mkdir(exist_ok=True)
    destination = versions / snapshot.id
    with closing(sqlite3.connect(root / "master.sqlite")) as database, database:
        database.execute("PRAGMA foreign_keys = ON")
        database.executescript("""
            CREATE TABLE IF NOT EXISTS master_versions (
                snapshot TEXT PRIMARY KEY, verdict TEXT NOT NULL CHECK(verdict = 'VERIFIED'),
                score REAL NOT NULL CHECK(score >= 0.95 AND score <= 1),
                gates_passed INTEGER NOT NULL CHECK(gates_passed = 1),
                blockers INTEGER NOT NULL CHECK(blockers = 0), manifest TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS master_rows (
                snapshot TEXT NOT NULL REFERENCES master_versions(snapshot),
                table_name TEXT NOT NULL, row_id TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(snapshot, table_name, row_id)
            );
            CREATE TRIGGER IF NOT EXISTS immutable_version_update BEFORE UPDATE ON master_versions
            BEGIN SELECT RAISE(ABORT, 'Master versions are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_version_delete BEFORE DELETE ON master_versions
            BEGIN SELECT RAISE(ABORT, 'Master versions are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_row_update BEFORE UPDATE ON master_rows
            BEGIN SELECT RAISE(ABORT, 'Master rows are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_row_delete BEFORE DELETE ON master_rows
            BEGIN SELECT RAISE(ABORT, 'Master rows are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_row_insert BEFORE INSERT ON master_rows
            WHEN EXISTS (SELECT 1 FROM master_versions WHERE snapshot = NEW.snapshot)
            BEGIN SELECT RAISE(ABORT, 'Master rows are immutable'); END;
        """)
        database.execute("BEGIN IMMEDIATE")
        database.execute("PRAGMA defer_foreign_keys = ON")
        existing = database.execute("SELECT manifest FROM master_versions WHERE snapshot = ?", (snapshot.id,)).fetchone()
        if existing:
            if not _matches(destination, json.loads(existing[0])):
                raise ValueError("Stored master Parquet does not match its immutable manifest")
            return destination
        records = table_rows(snapshot, verification)
        with TemporaryDirectory(dir=versions, prefix=".stage-") as temporary:
            staged = Path(temporary) / snapshot.id
            staged.mkdir()
            manifest = {}
            for name, rows in sorted(records.items()):
                if name not in {"brands", "venues", "outlets", "orders", "order_items", "settlements", "listings", "audit"}:
                    raise ValueError(f"Unexpected master table {name}")
                columns = sorted(set().union(*(row.keys() for row in rows)))
                parquet = staged / f"{name}.parquet"
                pq.write_table(pa.Table.from_pydict({field: [row.get(field) for row in rows]
                                                    for field in columns}), parquet)
                manifest[parquet.name] = _file_hash(parquet)
            if not check_raw(intake.raw_hashes).passed:
                raise ValueError("Source changed during master preparation")
            if destination.exists():
                if not _matches(destination, manifest):
                    raise ValueError("Existing master path contains different data")
            else:
                staged.rename(destination)
            database.executemany("INSERT INTO master_rows VALUES (?, ?, ?, ?)", (
                (snapshot.id, name, row["row_id"], json.dumps(row, ensure_ascii=False, sort_keys=True))
                for name, rows in sorted(records.items()) for row in rows
            ))
            database.execute("INSERT INTO master_versions VALUES (?, ?, ?, 1, 0, ?)",
                             (snapshot.id, quality.status, quality.score, json.dumps(manifest, sort_keys=True)))
    return destination


def _matches(directory: Path, manifest: Mapping[str, str]) -> bool:
    return (directory.is_dir() and {path.name for path in directory.iterdir()} == set(manifest)
            and all((directory / name).is_file() and _file_hash(directory / name) == digest
                    for name, digest in manifest.items()))
