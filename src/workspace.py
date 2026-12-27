"""Persist local upload jobs and replay reviews against the same immutable inputs."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO

from src.ingest import MAX_FILE_BYTES
from src.loop import pipeline
from src.review import Decision
from src.workers import WORKERS, load_worker


class Workspace:
    """Index completed pipeline runs and their review revisions."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(exist_ok=True, parents=True)
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                title TEXT, verdict TEXT, rows INTEGER, seconds REAL, inputs TEXT,
                decisions TEXT, demo INTEGER, parent TEXT, rules INTEGER)""")

    def connect(self) -> sqlite3.Connection:
        """Open a short-lived local connection."""
        db = sqlite3.connect(self.root / "index.sqlite", timeout=60)
        db.row_factory = sqlite3.Row
        return db

    def history(self) -> list[sqlite3.Row]:
        """List latest revisions first."""
        with closing(self.connect()) as db:
            return db.execute("SELECT * FROM runs ORDER BY rowid DESC").fetchall()

    def start(self, files: list[tuple[str, bytes]], token: str, *, demo: bool = False,
              rules: bool = False) -> str:
        """Validate filenames and contents before retaining private copies."""
        seen = set()
        inputs = {}
        for name, payload in files:
            if (not name or name != Path(name).name or any(c in name for c in "/\\:\0")
                    or Path(name).suffix.lower() not in {".csv", ".xlsx"}):
                raise ValueError("Use a CSV or XLSX file with a simple filename.")
            if name.casefold() in seen:
                raise ValueError("Rename files with identical names before uploading.")
            if not 0 < len(payload) <= MAX_FILE_BYTES:
                raise ValueError("Each file must contain data and be at most 25 MB.")
            seen.add(name.casefold())
            inputs[name] = sha256(payload).hexdigest()
        if not files:
            raise ValueError("Select a file first.")
        key = sha256(json.dumps([token, inputs, demo, rules]).encode()).hexdigest()
        raw = self.root / key / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        for name, payload in files:
            try:
                with (raw / name).open("xb") as stream:
                    stream.write(payload)
            except FileExistsError:
                pass  # _run checks each digest before processing.
        return self._run(key, key, inputs, {}, demo, rules, None)

    def revise(self, job: sqlite3.Row, decisions: list[Decision]) -> str:
        """Keep prior reports immutable and replay cumulative decisions."""
        prior = json.loads(job["decisions"])
        prior.update({d.id: asdict(d) for d in decisions})
        raw_key, inputs = json.loads(job["inputs"])
        key = sha256(json.dumps([job["id"], prior], sort_keys=True).encode()).hexdigest()
        return self._run(key, raw_key, inputs, prior, job["demo"], job["rules"], job["id"])

    def _run(self, key: str, raw_key: str, inputs: dict, choices: dict, demo: bool,
             rules: bool, parent: str | None) -> str:
        """Serialize submissions and index only fully exported reports."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM runs WHERE id=?", (key,)).fetchone():
                return key
            raw = self.root / raw_key / "raw"
            for name, digest in inputs.items():
                if sha256((raw / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("A saved input has changed. Start a new run from the original file.")
            started = perf_counter()
            workers = {} if rules else {w: load_worker(w) for w in WORKERS}
            output = self.root / key / uuid4().hex
            result = pipeline([raw / name for name in inputs], output, workers=workers,
                              decisions={i: Decision(**d) for i, d in choices.items()})
            rows = result.after.gates["row_accounting"].evidence["input"]
            title = next(iter(inputs)) + (f" + {len(inputs)-1} more" if len(inputs) > 1 else "")
            coordinates = {}
            for item in result.queue:
                row = result.snapshot.records[item.row_id]
                coordinates[item.id] = {"source": Path(row.source).name, "row": row.source_row}
            (output / "coordinates.json").write_text(json.dumps(coordinates), encoding="utf-8")
            destination = self.root / key / "result"
            if destination.exists():
                # A crash between rename and database commit can leave an unindexed export.
                destination.rename(destination.with_name("unindexed-" + uuid4().hex))
            output.rename(destination)
            db.execute("""INSERT INTO runs (id,title,verdict,rows,seconds,inputs,decisions,demo,parent,rules)
                          VALUES (?,?,?,?,?,?,?,?,?,?)""",
                       (key, title, result.after.quality.status, rows, perf_counter() - started,
                        json.dumps([raw_key, inputs]), json.dumps(choices), demo, parent, rules))
        return key


def export_files(output: Path) -> Iterator[Path]:
    """List the same public artifacts for individual downloads and ZIP archives."""
    for pattern in ("report.json", "audit.csv", "unresolved.json", "cleaned-*/*.csv", "master/**/*.parquet"):
        yield from sorted(output.glob(pattern))


def bundle(output: Path) -> bytes:
    """Package public report files without the internal databases or originals."""
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in export_files(output):
            archive.write(path, path.relative_to(output))
    return buffer.getvalue()
