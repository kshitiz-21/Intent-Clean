"""Read local source files without changing or repairing their contents."""

import csv
import hashlib
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from io import BytesIO, StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from zipfile import BadZipFile, ZipFile

import yaml
from openpyxl import load_workbook
from openpyxl.cell.read_only import ReadOnlyCell
from openpyxl.worksheet.formula import ArrayFormula

CONFIG = Path(__file__).resolve().parents[1] / "config"
MAX_FILE_BYTES = 25_000_000
MAX_XLSX_UNCOMPRESSED_BYTES = 250_000_000
DATE_PATTERN = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:[ T]\d{2}:\d{2}.*)?")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DECIMAL_TEXT = re.compile(r"[+-]?\d+(?:\.\d+)?", re.ASCII)
SettlementGrain = Literal["payout", "line"]


@dataclass(frozen=True, slots=True)
class SourceRow:
    """Immutable source coordinates and original cell text."""

    source_id: str
    source_row: int
    row_id: str
    source_file_hash: str
    cells: tuple[str, ...]
    values: Mapping[str, str]
    formulas: tuple[str, ...]
    typed_shadows: Mapping[str, Decimal | date | datetime]


@dataclass(frozen=True, slots=True)
class QuarantinedRow:
    """Original row content and its blocking reason."""

    row: SourceRow
    reason: str


@dataclass(frozen=True, slots=True)
class DateWarning:
    """A date cell that needs source locale before interpretation."""

    row_id: str
    field: str
    raw_value: str
    code: str = "FORMAT_AMBIGUOUS_DATE"


@dataclass(frozen=True, slots=True)
class SheetResult:
    """Raw staging, grain decision, and row accounting for one sheet."""

    name: str
    source_id: str
    headers: tuple[str, ...]
    table: str | None
    grain: str | None
    candidates: tuple[str, ...]
    grain_problem: str | None
    n_input: int
    parsed: tuple[SourceRow, ...]
    quarantined: tuple[QuarantinedRow, ...]
    date_warnings: tuple[DateWarning, ...]

    def __post_init__(self) -> None:
        if self.n_input != self.n_parsed + self.n_quarantined:
            raise ValueError("Sheet row accounting does not reconcile")

    @property
    def n_parsed(self) -> int:
        return len(self.parsed)

    @property
    def n_quarantined(self) -> int:
        return len(self.quarantined)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Source file digest and staged worksheets."""

    source_file_hash: str
    sheets: tuple[SheetResult, ...]

    @property
    def n_input(self) -> int:
        return sum(sheet.n_input for sheet in self.sheets)

    @property
    def n_parsed(self) -> int:
        return sum(sheet.n_parsed for sheet in self.sheets)

    @property
    def n_quarantined(self) -> int:
        return sum(sheet.n_quarantined for sheet in self.sheets)


@dataclass(frozen=True, slots=True)
class ReadRow:
    """A CSV record or spreadsheet row before staging."""

    number: int
    cells: tuple[str, ...]
    formulas: tuple[int, ...] = ()
    error: str | None = None


def _csv_rows(raw: bytes) -> Iterator[ReadRow]:
    # Keep original physical lines available for malformed CSV records.
    lines = list(StringIO(raw.decode("utf-8-sig"), newline=""))
    reader = csv.reader(lines, strict=True)
    while True:
        offset = reader.line_num
        try:
            yield ReadRow(offset + 1, tuple(next(reader)))
        except StopIteration:
            return
        except csv.Error as exc:
            yield ReadRow(offset + 1, tuple(lines[offset:reader.line_num]), error=f"malformed_csv: {exc}")


def _excel_text(cell: ReadOnlyCell) -> str:
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, ArrayFormula):
        return value.text or ""
    if cell.data_type == "f" and not isinstance(value, str):
        return ""  # Some Excel formula types have no exposed expression.
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if type(value) is int and re.fullmatch(r"0+", cell.number_format):
        sign = "-" if value < 0 else ""
        return sign + str(abs(value)).zfill(len(cell.number_format))
    return str(value)


def _xlsx_rows(sheet: Any) -> Iterator[ReadRow]:
    # A producer can write a stale dimension range. Read the actual cells.
    sheet.reset_dimensions()
    width = 0
    for number, cells in enumerate(sheet.iter_rows(), start=1):
        last = max((i for i, cell in enumerate(cells, start=1) if cell.value is not None), default=0)
        if number == 1:
            width = last
        # Fill sparse cells through the header width, preserving data beyond it.
        columns = cells[:max(width, last)]
        padding = ("",) * (width - len(columns))
        yield ReadRow(
            number,
            tuple(_excel_text(cell) for cell in columns) + padding,
            tuple(i for i, cell in enumerate(columns) if cell.data_type == "f"),
        )


def _header_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def match_headers(
    headers: tuple[str, ...], fields: list[str], aliases: Mapping[str, list[str]],
    hints: Mapping[str, str],
) -> dict[str, str]:
    """Recognize table-scoped headers without rewriting the source."""

    names = {
        _header_key(name): field
        for field in fields
        for name in (field, *aliases.get(field, []))
    }
    names.update({_header_key(header): field for header, field in hints.items()})
    return {header: names[_header_key(header)] for header in headers if _header_key(header) in names}


def _resolve_grain(
    headers: tuple[str, ...], schema: dict[str, Any], aliases: dict[str, Any], declared_table: str | None,
    header_hints: Mapping[str, str],
) -> tuple[str | None, tuple[str, ...], dict[str, str], str | None]:
    candidates: dict[str, dict[str, str]] = {}
    for table, definition in schema["tables"].items():
        mapping = match_headers(headers, definition["fields"], aliases["headers"].get(table, {}),
                                header_hints if table == declared_table else {})
        if any(set(pattern).issubset(mapping.values()) for pattern in schema["grain_signatures"][table]):
            candidates[table] = mapping
    eligible = tuple(candidates) if declared_table is None else tuple(
        table for table in candidates if table == declared_table
    )
    if len(eligible) != 1:
        problem = "ambiguous_grain" if len(eligible) > 1 else "unrecognized_grain"
        return None, tuple(candidates), {}, problem
    table = eligible[0]
    mapping = candidates[table]
    if len(set(mapping.values())) != len(mapping):
        return None, tuple(candidates), {}, "ambiguous_header_mapping"
    return table, tuple(candidates), mapping, None


def _ambiguous_date(raw: str) -> bool:
    match = DATE_PATTERN.fullmatch(raw.strip())
    if match is None:
        return False
    left, right, year = map(int, match.groups())
    return year > 0 and 1 <= left <= 12 and 1 <= right <= 12 and left != right


def _typed_shadows(
    values: Mapping[str, str], formulas: tuple[str, ...], types: Mapping[str, str]
) -> Mapping[str, Decimal | date | datetime]:
    """Shadow only canonical headers and unambiguous lexical formats."""

    shadows: dict[str, Decimal | date | datetime] = {}
    for field, kind in types.items():
        text = values.get(field, "").strip()
        if field in formulas or not text:
            continue
        try:
            if kind == "decimal" and DECIMAL_TEXT.fullmatch(text):
                shadows[field] = Decimal(text)
            elif kind == "iso_temporal":
                if ISO_DATE.fullmatch(text):
                    shadows[field] = date.fromisoformat(text)
                elif len(text) > 11 and ISO_DATE.fullmatch(text[:10]) and text[10] in {"T", " "}:
                    shadows[field] = datetime.fromisoformat(text)
        except ValueError:
            continue
    return MappingProxyType(shadows)


def _stage_sheet(
    name: str,
    source_id: str,
    digest: str,
    rows: Iterator[ReadRow],
    schema: dict[str, Any],
    aliases: dict[str, Any],
    declared_table: str | None,
    settlement_grain: SettlementGrain | None,
    header_hints: Mapping[str, str],
) -> SheetResult:
    header = next(rows, ReadRow(1, ()))
    headers = header.cells
    table, candidates, mapping, problem = _resolve_grain(headers, schema, aliases, declared_table, header_hints)
    counts = Counter(_header_key(value) for value in headers)
    if header.error or header.formulas or not counts or "" in counts or max(counts.values()) > 1:
        table, problem = None, "invalid_header"
    grain = schema["tables"][table]["grain"] if table else None
    raw_keys = {field: raw for raw, field in mapping.items()}
    if table == "settlements":
        if settlement_grain == "payout" and "settlement_line_id" in raw_keys:
            grain, problem = None, "conflicting_settlement_grain"
        elif settlement_grain == "line" or "settlement_line_id" in raw_keys:
            grain = "one settlement line"
        elif settlement_grain == "payout":
            grain = "one payout"
        else:
            grain, problem = None, "ambiguous_settlement_grain"
    parsed: list[SourceRow] = []
    quarantined: list[QuarantinedRow] = []
    warnings: list[DateWarning] = []
    n_input = 0
    for incoming in rows:
        n_input += 1
        row_id = hashlib.sha256(f"{digest}:{len(source_id)}:{source_id}:{incoming.number}".encode()).hexdigest()
        values = dict(zip(headers, incoming.cells)) if problem != "invalid_header" else {}
        formulas = tuple(
            headers[index] if index < len(headers) else f"column_{index + 1}"
            for index in incoming.formulas
        )
        reason = incoming.error or problem
        if reason is None and not any(value.strip() for value in incoming.cells) and not formulas:
            reason = "blank_row"
        if reason is None and len(incoming.cells) != len(headers):
            reason = f"wrong_column_count: expected {len(headers)}, found {len(incoming.cells)}"
        if reason is None and table is not None:
            for key in schema["required_values"][table]:
                raw_key = raw_keys.get(key)
                if raw_key is None or not values.get(raw_key, "").strip() or raw_key in formulas:
                    reason = f"missing_or_unreadable_key: {key}"
                    break
        types = schema["shadow_types"].get(table, {}) if reason is None else {}
        row = SourceRow(
            source_id, incoming.number, row_id, digest, incoming.cells, MappingProxyType(values),
            formulas, _typed_shadows(values, formulas, types),
        )
        if reason is not None:
            quarantined.append(QuarantinedRow(row, reason))
            continue
        parsed.append(row)
        warnings.extend(
            DateWarning(row.row_id, raw, values[raw])
            for raw, field in mapping.items()
            if field in {"placed_at", "observed_at", "settlement_date"} and _ambiguous_date(values[raw])
        )
    return SheetResult(
        name, source_id, headers, table, grain, candidates, problem, n_input,
        tuple(parsed), tuple(quarantined), tuple(warnings),
    )


def ingest(
    path: Path, *, source_id: str | None = None, declared_table: str | None = None,
    settlement_grain: SettlementGrain | None = None,
    header_hints: Mapping[str, str] | None = None,
) -> IngestResult:
    """Stage a UTF-8 CSV or each XLSX sheet, with optional grain confirmation."""

    extension = path.suffix.casefold()
    if extension not in {".csv", ".xlsx"}:
        raise ValueError("Expected a .csv or .xlsx file")
    with path.open("rb") as handle:
        raw = handle.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 25 MB intake limit")
    schema = yaml.safe_load((CONFIG / "schema.yaml").read_text(encoding="utf-8"))
    aliases = yaml.safe_load((CONFIG / "aliases.yaml").read_text(encoding="utf-8"))
    if declared_table is not None and declared_table not in schema["tables"]:
        raise ValueError(f"Unknown declared table: {declared_table}")
    hints = dict(header_hints or {})
    if hints and (
        declared_table is None
        or not set(hints.values()).issubset(schema["tables"][declared_table]["fields"])
        or any(not _header_key(header) for header in hints)
    ):
        raise ValueError("Header hints require a declared table and valid field names")
    if settlement_grain not in {None, "payout", "line"}:
        raise ValueError("Expected payout or line for settlement_grain")
    digest = hashlib.sha256(raw).hexdigest()
    identity = source_id if source_id is not None else f"{path.name}:{digest}"
    if extension == ".csv":
        sheet = _stage_sheet(
            path.name, identity, digest, _csv_rows(raw), schema, aliases, declared_table, settlement_grain, hints
        )
        return IngestResult(digest, (sheet,))
    try:
        with ZipFile(BytesIO(raw)) as archive:
            files = archive.infolist()
            if sum(file.file_size for file in files) > MAX_XLSX_UNCOMPRESSED_BYTES:
                raise ValueError("Expanded XLSX exceeds the 250 MB intake limit")
            if any(file.filename.casefold().endswith("vbaproject.bin") for file in files):
                raise ValueError("Macro-enabled workbooks are unsupported")
        workbook = load_workbook(BytesIO(raw), read_only=True, data_only=False, keep_links=False)
    except BadZipFile as exc:
        raise ValueError("Invalid XLSX container") from exc
    try:
        sheets = tuple(
            _stage_sheet(
                sheet.title, f"{identity}:{sheet.title}", digest, _xlsx_rows(sheet), schema, aliases,
                declared_table, settlement_grain, hints,
            )
            for sheet in workbook.worksheets
        )
    finally:
        workbook.close()
    return IngestResult(digest, sheets)
